//! Attack tables.
//!
//! Knight, king and pawn attacks are `const` tables computed at compile time.
//! Slider (bishop / rook / queen) attacks use "fancy" magic bitboards: the
//! magic multipliers are searched once, deterministically, on first use and
//! stored in a process-wide [`OnceLock`]. Hot loops should call
//! [`sliders()`] once and reuse the returned reference.

use std::sync::OnceLock;

use crate::bitboard::bb;
use crate::rng::SplitMix64;
use crate::types::{Bitboard, Color, Square};

const fn leaper_table(deltas: &[(i8, i8)]) -> [Bitboard; 64] {
    let mut table = [0u64; 64];
    let mut sq = 0;
    while sq < 64 {
        let f = (sq % 8) as i8;
        let r = (sq / 8) as i8;
        let mut i = 0;
        while i < deltas.len() {
            let (df, dr) = deltas[i];
            let (nf, nr) = (f + df, r + dr);
            if nf >= 0 && nf < 8 && nr >= 0 && nr < 8 {
                table[sq] |= 1u64 << (nr * 8 + nf);
            }
            i += 1;
        }
        sq += 1;
    }
    table
}

/// Knight attack sets by square.
pub static KNIGHT_ATTACKS: [Bitboard; 64] = leaper_table(&[
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
]);

/// King attack sets by square.
pub static KING_ATTACKS: [Bitboard; 64] = leaper_table(&[
    (0, 1),
    (1, 1),
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
]);

/// Pawn capture sets, `PAWN_ATTACKS[color][square]`.
pub static PAWN_ATTACKS: [[Bitboard; 64]; 2] = [
    leaper_table(&[(-1, 1), (1, 1)]),
    leaper_table(&[(-1, -1), (1, -1)]),
];

/// Knight attacks from `sq`.
#[inline(always)]
pub fn knight_attacks(sq: Square) -> Bitboard {
    KNIGHT_ATTACKS[sq as usize]
}

/// King attacks from `sq`.
#[inline(always)]
pub fn king_attacks(sq: Square) -> Bitboard {
    KING_ATTACKS[sq as usize]
}

/// Squares a pawn of colour `c` on `sq` attacks (captures towards).
#[inline(always)]
pub fn pawn_attacks(c: Color, sq: Square) -> Bitboard {
    PAWN_ATTACKS[c.index()][sq as usize]
}

/// Union of the capture squares of all pawns in `pawns` of colour `c`.
#[inline(always)]
pub const fn pawn_attacks_set(c: Color, pawns: Bitboard) -> Bitboard {
    use crate::bitboard::{FILE_A, FILE_H};
    match c {
        Color::White => ((pawns & !FILE_A) << 7) | ((pawns & !FILE_H) << 9),
        Color::Black => ((pawns & !FILE_A) >> 9) | ((pawns & !FILE_H) >> 7),
    }
}

const ROOK_DIRS: [(i8, i8); 4] = [(0, 1), (1, 0), (0, -1), (-1, 0)];
const BISHOP_DIRS: [(i8, i8); 4] = [(1, 1), (1, -1), (-1, -1), (-1, 1)];

/// Slow reference ray attack generation (used to build the magic tables and
/// in tests).
pub fn slider_attacks_slow(sq: Square, occ: Bitboard, dirs: &[(i8, i8)]) -> Bitboard {
    let mut att = 0;
    let (f0, r0) = ((sq % 8) as i8, (sq / 8) as i8);
    for &(df, dr) in dirs {
        let (mut f, mut r) = (f0 + df, r0 + dr);
        while (0..8).contains(&f) && (0..8).contains(&r) {
            let s = (r * 8 + f) as Square;
            att |= bb(s);
            if occ & bb(s) != 0 {
                break;
            }
            f += df;
            r += dr;
        }
    }
    att
}

/// Relevant-occupancy mask: the rays without their final (edge) square.
fn relevant_mask(sq: Square, dirs: &[(i8, i8)]) -> Bitboard {
    let mut mask = 0;
    let (f0, r0) = ((sq % 8) as i8, (sq / 8) as i8);
    for &(df, dr) in dirs {
        let (mut f, mut r) = (f0 + df, r0 + dr);
        while (0..8).contains(&(f + df)) && (0..8).contains(&(r + dr)) {
            mask |= bb((r * 8 + f) as Square);
            f += df;
            r += dr;
        }
    }
    mask
}

#[derive(Copy, Clone, Debug, Default)]
struct Magic {
    mask: Bitboard,
    magic: u64,
    shift: u32,
    offset: u32,
}

impl Magic {
    #[inline(always)]
    fn index(&self, occ: Bitboard) -> usize {
        self.offset as usize + ((occ & self.mask).wrapping_mul(self.magic) >> self.shift) as usize
    }
}

/// Magic-bitboard slider attack tables.
#[derive(Debug)]
pub struct SliderTables {
    rook: [Magic; 64],
    bishop: [Magic; 64],
    table: Box<[Bitboard]>,
}

impl SliderTables {
    /// Rook attacks from `sq` given occupancy `occ` (first blocker included).
    #[inline(always)]
    pub fn rook(&self, sq: Square, occ: Bitboard) -> Bitboard {
        let m = &self.rook[sq as usize];
        let i = m.index(occ);
        debug_assert!(i < self.table.len());
        // SAFETY: `index` is `offset + (x >> shift)` with `x >> shift <
        // 2^bits`, and `build` reserved exactly `2^bits` entries at `offset`.
        unsafe { *self.table.get_unchecked(i) }
    }

    /// Bishop attacks from `sq` given occupancy `occ` (first blocker included).
    #[inline(always)]
    pub fn bishop(&self, sq: Square, occ: Bitboard) -> Bitboard {
        let m = &self.bishop[sq as usize];
        let i = m.index(occ);
        debug_assert!(i < self.table.len());
        // SAFETY: `index` is `offset + (x >> shift)` with `x >> shift <
        // 2^bits`, and `build` reserved exactly `2^bits` entries at `offset`.
        unsafe { *self.table.get_unchecked(i) }
    }

    /// Queen attacks from `sq` given occupancy `occ`.
    #[inline(always)]
    pub fn queen(&self, sq: Square, occ: Bitboard) -> Bitboard {
        self.rook(sq, occ) | self.bishop(sq, occ)
    }

    fn build() -> SliderTables {
        let mut rng = SplitMix64::new(0x00F0_6C4E_55AA_1234);
        let mut table: Vec<Bitboard> = Vec::with_capacity(102_400 + 5_248);
        let mut rook = [Magic::default(); 64];
        let mut bishop = [Magic::default(); 64];
        for sq in 0..64u8 {
            let i = sq as usize;
            rook[i] = find_magic(sq, &ROOK_DIRS, ROOK_MAGICS[i], &mut rng, &mut table);
            bishop[i] = find_magic(sq, &BISHOP_DIRS, BISHOP_MAGICS[i], &mut rng, &mut table);
        }
        SliderTables {
            rook,
            bishop,
            table: table.into_boxed_slice(),
        }
    }

    /// The magic multipliers in use, `(rook, bishop)` (used to regenerate
    /// the embedded constants).
    pub fn magics(&self) -> ([u64; 64], [u64; 64]) {
        (self.rook.map(|m| m.magic), self.bishop.map(|m| m.magic))
    }
}

/// Builds the attack table for one square and appends it to `table`. Tries
/// the embedded magic `hint` first and falls back to a deterministic random
/// search if it is zero or does not work.
fn find_magic(
    sq: Square,
    dirs: &[(i8, i8)],
    hint: u64,
    rng: &mut SplitMix64,
    table: &mut Vec<Bitboard>,
) -> Magic {
    let mask = relevant_mask(sq, dirs);
    let bits = mask.count_ones();
    let size = 1usize << bits;
    // Enumerate all subsets of the mask (Carry-Rippler).
    let mut occs = Vec::with_capacity(size);
    let mut refs = Vec::with_capacity(size);
    let mut sub: Bitboard = 0;
    loop {
        occs.push(sub);
        refs.push(slider_attacks_slow(sq, sub, dirs));
        sub = sub.wrapping_sub(mask) & mask;
        if sub == 0 {
            break;
        }
    }
    let shift = 64 - bits;
    let mut slots = vec![0u64; size];
    let mut epoch = vec![0u32; size];
    let mut attempt = 0u32;
    let mut candidate = hint;
    loop {
        let magic = if candidate != 0 {
            std::mem::take(&mut candidate)
        } else {
            let m = rng.next_u64() & rng.next_u64() & rng.next_u64();
            if (mask.wrapping_mul(m) >> 56).count_ones() < 6 {
                continue;
            }
            m
        };
        attempt += 1;
        let mut ok = true;
        for (&occ, &att) in occs.iter().zip(refs.iter()) {
            let idx = (occ.wrapping_mul(magic) >> shift) as usize;
            if epoch[idx] != attempt {
                epoch[idx] = attempt;
                slots[idx] = att;
            } else if slots[idx] != att {
                ok = false;
                break;
            }
        }
        if ok {
            let offset = table.len() as u32;
            table.extend_from_slice(&slots);
            return Magic {
                mask,
                magic,
                shift,
                offset,
            };
        }
    }
}

/// Embedded magic multipliers (found by the search in [`find_magic`] with
/// its fixed seed). Each is verified while the tables are built and
/// re-searched if invalid, so a wrong constant can only cost start-up time.
const ROOK_MAGICS: [u64; 64] = [
    0x0080049660400080,
    0x8040004020001000,
    0x8200102008420080,
    0x4200120008042040,
    0x0600200C28100200,
    0x0100040002010008,
    0x29000089006A0004,
    0x4300008040220100,
    0x0002802080044009,
    0x0042400020100242,
    0x8004801004802006,
    0x2A81000810010020,
    0x0002802800240080,
    0x0902800400020180,
    0x0802800A00010080,
    0x0040800100204080,
    0x048004C000402000,
    0x280482804000200C,
    0x0440820020420011,
    0x5008048010008008,
    0x0214010100080010,
    0x0044008004020080,
    0x24088C0098102102,
    0xC2020200108B2044,
    0x0040002080008040,
    0x0090400040201000,
    0x0000200080801000,
    0x0010008280280030,
    0x0040080080040080,
    0x8800040080800200,
    0x0040C21400188910,
    0x0846440200004081,
    0x8018400822800090,
    0x0200201002400040,
    0x0000801000802000,
    0x4000100009002300,
    0xA001000801000410,
    0x0801810200800400,
    0x8010100144000822,
    0x2000008046000429,
    0x0880004020014004,
    0x2080804001010029,
    0x8090002804012000,
    0x8000090010010021,
    0x0000080004008080,
    0x3008040002008080,
    0x0105001200110004,
    0x0032004100820004,
    0x31A0400080102080,
    0x0240004020008080,
    0x88A0100080A00180,
    0x8091820801100080,
    0x0000800800040080,
    0x0004800400020180,
    0x0004800200010080,
    0x00E1000092014700,
    0x4012004080102102,
    0x0408110140006281,
    0x1900400820010011,
    0x2080100004082101,
    0x00020004A0889002,
    0x004100020864000B,
    0x9000011000A80204,
    0x0300008104002042,
];
const BISHOP_MAGICS: [u64; 64] = [
    0x0010200800504840,
    0x04202A022A610000,
    0x4934082191080100,
    0x9004043080000000,
    0x0084042010925004,
    0x00C1042004991200,
    0x80104C0460886209,
    0x0006A20802291000,
    0x0200E80810140070,
    0x200B040802005200,
    0x2360410409004004,
    0x2220110400820100,
    0x81002450C001000C,
    0x1000008804410002,
    0x00080C2A081C0400,
    0x0006020041445011,
    0x00C0052045240088,
    0x2320000842040841,
    0x0042000102040100,
    0x0008200104010089,
    0x2041000820080101,
    0x01C8404201100100,
    0x2004108080888840,
    0x2480440022280424,
    0x0110885012200102,
    0x00C4441010014806,
    0x2008010842040303,
    0x1038080018820003,
    0x0C12001006005000,
    0x9048081120804400,
    0x11112A2001080100,
    0x1004084022390400,
    0x410A201042201284,
    0x0102022081102102,
    0x022E030400C04040,
    0x1C00400808608200,
    0x0021080200202200,
    0x00060802C002024A,
    0x0018260648840128,
    0x0800C40280030882,
    0x0028011011010800,
    0x0031080D0D101043,
    0x0080804048004040,
    0x6084004010420200,
    0x2012C00408202100,
    0x000C210245000201,
    0x02080801040A0040,
    0x0202083200225880,
    0x002080882010A410,
    0xA420824B10100008,
    0x0010608048080400,
    0x4201004020880040,
    0x9008C03082120028,
    0x040010044848200A,
    0x914088B800C08001,
    0x0208420082020008,
    0x0000802818040402,
    0x20A0120042021120,
    0x0000408044040400,
    0x0801820080840400,
    0x8010500050021200,
    0x1808100410022200,
    0x04122003B0010100,
    0x1020320688088E82,
];

static SLIDERS: OnceLock<SliderTables> = OnceLock::new();

/// The process-wide slider tables (built on first call).
#[inline(always)]
pub fn sliders() -> &'static SliderTables {
    SLIDERS.get_or_init(SliderTables::build)
}

/// Forces construction of the slider tables (optional; they are built lazily).
pub fn init() {
    let _ = sliders();
}

/// Rook attacks from `sq` given occupancy `occ`.
#[inline(always)]
pub fn rook_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    sliders().rook(sq, occ)
}

/// Bishop attacks from `sq` given occupancy `occ`.
#[inline(always)]
pub fn bishop_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    sliders().bishop(sq, occ)
}

/// Queen attacks from `sq` given occupancy `occ`.
#[inline(always)]
pub fn queen_attacks(sq: Square, occ: Bitboard) -> Bitboard {
    sliders().queen(sq, occ)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;
    use crate::types::squares::*;

    #[test]
    fn leaper_tables() {
        assert_eq!(knight_attacks(A1), bb(B3) | bb(C2));
        assert_eq!(king_attacks(A1), bb(A2) | bb(B1) | bb(B2));
        assert_eq!(knight_attacks(D4).count_ones(), 8);
        assert_eq!(pawn_attacks(Color::White, E4), bb(D5) | bb(F5));
        assert_eq!(pawn_attacks(Color::Black, E4), bb(D3) | bb(F3));
        assert_eq!(pawn_attacks(Color::White, A2), bb(B3));
        assert_eq!(pawn_attacks(Color::White, H8), 0);
        for c in Color::ALL {
            for sq in 0..64u8 {
                assert_eq!(pawn_attacks_set(c, bb(sq)), pawn_attacks(c, sq));
            }
        }
    }

    #[test]
    fn magics_match_slow_generation() {
        let t = sliders();
        let mut rng = Rng::new(7);
        for _ in 0..20_000 {
            let occ = rng.next_u64() & rng.next_u64();
            let sq = rng.below(64) as Square;
            assert_eq!(t.rook(sq, occ), slider_attacks_slow(sq, occ, &ROOK_DIRS));
            assert_eq!(
                t.bishop(sq, occ),
                slider_attacks_slow(sq, occ, &BISHOP_DIRS)
            );
        }
        assert_eq!(rook_attacks(A1, 0).count_ones(), 14);
        assert_eq!(bishop_attacks(D4, 0).count_ones(), 13);
        assert_eq!(queen_attacks(D4, 0).count_ones(), 27);
    }

    #[test]
    fn invalid_hint_falls_back_to_search() {
        let mut rng = SplitMix64::new(3);
        for (sq, dirs) in [(A1, &ROOK_DIRS), (D4, &BISHOP_DIRS), (H8, &ROOK_DIRS)] {
            let mut table = Vec::new();
            // A hint of 1 maps every occupancy to the same few slots: invalid.
            let m = find_magic(sq, dirs, 1, &mut rng, &mut table);
            assert_ne!(m.magic, 1);
            let mut r = Rng::new(sq as u64);
            for _ in 0..2_000 {
                let occ = r.next_u64() & r.next_u64();
                assert_eq!(table[m.index(occ)], slider_attacks_slow(sq, occ, dirs));
            }
        }
    }

    /// `cargo test -p fow-core --release -- --ignored --nocapture print_magics`
    /// prints the constants to embed.
    #[test]
    #[ignore]
    fn print_magics() {
        let (r, b) = sliders().magics();
        for (name, m) in [("ROOK_MAGICS", r), ("BISHOP_MAGICS", b)] {
            println!("const {name}: [u64; 64] = [");
            for chunk in m.chunks(4) {
                let items: Vec<String> = chunk.iter().map(|x| format!("0x{x:016X}")).collect();
                println!("    {},", items.join(", "));
            }
            println!("];");
        }
    }
}
