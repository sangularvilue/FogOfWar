//! State identity and transposition merging.
//!
//! Two positions are the *same belief state* when they agree on piece
//! placement, side to move, castling rights and the **raw** en-passant
//! square. The halfmove clock and fullmove number are ignored; when states
//! are merged the representative is the **first** one in generation order
//! (parent order, then move-generation order), so its clocks are kept.
//!
//! Expansion does not store children as full positions: a child is a
//! 32-byte [`Entry`] (128-bit state key, source = parent index + move,
//! weight) and is re-derived from its parent when needed. Merging sorts
//! entries by `(key, source)` — a unique key, so the result does not depend
//! on the sort algorithm or thread count — and sums runs of equal keys.
//!
//! Two kinds of keys:
//! * [`enemy_key`] — **exact**: within one update all states share the
//!   observer's pieces, the side to move and the observer's castling rights
//!   (they all reproduce the same observation), so the enemy occupancy, the
//!   kinds of the (≤ 16) enemy pieces, the enemy castling rights and the raw
//!   e.p. square identify the state completely. Equal keys ⇔ same state.
//! * [`state_hash`] (fallback for more than 16 enemy pieces, and for
//!   general sets) — a 64-bit hash; runs of equal hashes are split by exact
//!   comparison of the re-derived positions, so collisions never merge
//!   different states.

use fow_core::rng::SplitMix64;
use fow_core::{Color, Move, PieceKind, Position};
use rayon::prelude::*;

/// Keys for the raw e.p. square (XOR-ed into [`Position::zobrist`]).
static EP_KEYS: [u64; 64] = ep_keys();

const fn ep_keys() -> [u64; 64] {
    let mut keys = [0u64; 64];
    let mut sm = SplitMix64::new(0x00be_11ef_5eed_0e9e);
    let mut i = 0;
    while i < 64 {
        let (v, next) = sm.step();
        keys[i] = v;
        sm = next;
        i += 1;
    }
    keys
}

/// 64-bit hash of the state key (placement, side to move, castling rights,
/// raw e.p. square). Equal states always have equal hashes.
#[inline]
pub fn state_hash(p: &Position) -> u64 {
    let ep = match p.ep_square() {
        Some(e) => EP_KEYS[e as usize],
        None => 0,
    };
    p.zobrist() ^ ep
}

/// Exact state-key equality (ignores halfmove clock and fullmove number).
#[inline]
pub fn same_state(a: &Position, b: &Position) -> bool {
    a.side_to_move() == b.side_to_move()
        && a.occupancy(Color::White) == b.occupancy(Color::White)
        && a.occupancy(Color::Black) == b.occupancy(Color::Black)
        && PieceKind::ALL
            .iter()
            .all(|&k| a.pieces_of_kind(k) == b.pieces_of_kind(k))
        && a.castling_rights() == b.castling_rights()
        && a.ep_square() == b.ep_square()
}

/// Exact 128-bit key of `p` *relative to an update* (see the module docs):
/// `(enemy occupancy, enemy kinds (3 bits per piece in square order) |
/// enemy castling rights << 48 | raw e.p. << 50)`. `None` if `enemy` has
/// more than 16 pieces.
#[inline]
pub fn enemy_key(p: &Position, enemy: Color) -> Option<(u64, u64)> {
    let occ = p.occupancy(enemy);
    if occ.count_ones() > 16 {
        return None;
    }
    let mut kinds = 0u64;
    let mut shift = 0;
    let mut b = occ;
    while b != 0 {
        let sq = b.trailing_zeros() as u8;
        b &= b - 1;
        // piece_at cannot fail: sq is occupied by `enemy`.
        let k = p.piece_at(sq).map_or(7, |pc| pc.kind.index() as u64);
        kinds |= k << shift;
        shift += 3;
    }
    let rights = p.castling_rights().of(enemy);
    let meta = rights[0] as u64
        | (rights[1] as u64) << 1
        | (p.ep_square().map_or(0, |e| e as u64 + 1)) << 2;
    Some((occ, kinds | meta << 48))
}

/// Below this many elements the parallel helpers run sequentially (results
/// are identical either way; this only avoids rayon overhead).
pub(crate) const PAR_MIN: usize = 4096;

/// Entries per part of the parallel grouping pass (fixed, so results never
/// depend on the thread count).
const GROUP_PART: usize = 1 << 15;

/// A compact weighted state: either a child `parents[i].after(m)` or an
/// already materialised state `pool[i]`.
///
/// `(a, b)` is the state key (exact [`enemy_key`], or `(state_hash, 0)`).
/// Layout of `k` (also the tie-break sort key, i.e. "generation order";
/// pool entries sort before children):
/// `[63] child flag | [62:31] source index | [30:22] move index | [14:0] packed move`.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Entry {
    pub a: u64,
    pub b: u64,
    pub k: u64,
    pub w: f64,
}

/// Which key the entries of a merge carry.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum KeyKind {
    /// [`enemy_key`]: equal keys are the same state.
    Exact,
    /// [`state_hash`]: equal keys are verified by exact comparison.
    Hash,
}

impl KeyKind {
    /// Key of `p` (with `enemy` the observer's opponent).
    #[inline]
    pub fn key(self, p: &Position, enemy: Color) -> (u64, u64) {
        match self {
            KeyKind::Exact => {
                enemy_key(p, enemy).expect("more than 16 enemy pieces with exact keys")
            }
            KeyKind::Hash => (state_hash(p), 0),
        }
    }
}

const CHILD_FLAG: u64 = 1 << 63;

impl Entry {
    /// Child `parents[parent].after(m)`, `m` being move number `gen` of the
    /// parent's move list.
    #[inline]
    pub fn child(key: (u64, u64), parent: u32, gen: usize, m: Move, w: f64) -> Entry {
        debug_assert!(gen < 512);
        let promo = m.promo.map_or(0, |p| p.index() as u64);
        let mv = m.from as u64 | (m.to as u64) << 6 | promo << 12;
        Entry {
            a: key.0,
            b: key.1,
            k: CHILD_FLAG | (parent as u64) << 31 | (gen as u64) << 22 | mv,
            w,
        }
    }

    /// Materialised state `pool[idx]`.
    #[inline]
    pub fn pooled(key: (u64, u64), idx: u32, w: f64) -> Entry {
        Entry {
            a: key.0,
            b: key.1,
            k: (idx as u64) << 31,
            w,
        }
    }

    #[inline]
    fn same_key(&self, o: &Entry) -> bool {
        self.a == o.a && self.b == o.b
    }

    #[inline]
    fn source(&self) -> usize {
        ((self.k >> 31) & 0xFFFF_FFFF) as usize
    }

    #[inline]
    fn is_child(&self) -> bool {
        self.k & CHILD_FLAG != 0
    }

    #[inline]
    fn mv(&self) -> Move {
        let from = (self.k & 63) as u8;
        let to = ((self.k >> 6) & 63) as u8;
        let promo = ((self.k >> 12) & 7) as usize;
        Move {
            from,
            to,
            promo: (promo != 0).then(|| PieceKind::from_index(promo)),
        }
    }
}

/// Where entries point to.
#[derive(Copy, Clone)]
pub struct Sources<'a> {
    pub parents: &'a [Position],
    pub pool: &'a [Position],
}

impl Sources<'_> {
    /// The position an entry stands for.
    #[inline]
    pub fn materialize(&self, e: &Entry) -> Position {
        if e.is_child() {
            self.parents[e.source()].after(e.mv())
        } else {
            self.pool[e.source()].clone()
        }
    }
}

/// Sorts `entries` by `(key, generation order)` and merges equal states:
/// returns one entry per distinct state (the first in generation order)
/// carrying the **sum** of the group's weights (summed in generation
/// order), ordered by `(key, generation order)`.
pub fn group_entries(mut entries: Vec<Entry>, src: Sources<'_>, kind: KeyKind) -> Vec<Entry> {
    let n = entries.len();
    if n >= PAR_MIN {
        entries.par_sort_unstable_by_key(|e| (e.a, e.b, e.k));
    } else {
        entries.sort_unstable_by_key(|e| (e.a, e.b, e.k));
    }
    if n < 2 * GROUP_PART {
        return group_sorted(&entries, src, kind);
    }
    // Part boundaries at fixed offsets, moved forward to run starts.
    let mut bounds = vec![0usize];
    let mut b = GROUP_PART;
    while b < n {
        while b < n && entries[b].same_key(&entries[b - 1]) {
            b += 1;
        }
        if b < n && b > *bounds.last().unwrap() {
            bounds.push(b);
        }
        b += GROUP_PART;
    }
    bounds.push(n);
    let parts: Vec<Vec<Entry>> = bounds
        .par_windows(2)
        .map(|w| group_sorted(&entries[w[0]..w[1]], src, kind))
        .collect();
    let total = parts.iter().map(|p| p.len()).sum();
    let mut out = Vec::with_capacity(total);
    for p in parts {
        out.extend_from_slice(&p);
    }
    out
}

/// Number of hash buckets of [`group_parts`].
const NBUCKETS: usize = 256;
/// Below this many entries [`group_parts`] uses a single sort.
const BUCKET_MIN: usize = 1 << 16;

#[inline(always)]
fn bucket_of(e: &Entry) -> usize {
    let x = (e.a ^ e.b.rotate_left(29)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    (x >> 56) as usize
}

/// Like [`group_entries`] for entries spread over several vectors (e.g.
/// one per expansion chunk), using a cache-friendly bucketed sort: every
/// part is counting-sorted into 256 hash buckets, then each bucket is
/// sorted by `(key, k)` and grouped independently (in parallel). Equal keys
/// share a bucket, and inside a bucket the order is the unique `(key, k)`
/// order, so the result does not depend on how entries were split into
/// parts, on the order of the parts, or on the thread count. Output order:
/// bucket, then `(key, k)`.
pub fn group_parts(parts: Vec<Vec<Entry>>, src: Sources<'_>, kind: KeyKind) -> Vec<Entry> {
    let total: usize = parts.iter().map(|p| p.len()).sum();
    if total < BUCKET_MIN {
        let mut all = Vec::with_capacity(total);
        for p in parts {
            all.extend_from_slice(&p);
        }
        all.sort_unstable_by_key(|e| (bucket_of(e), e.a, e.b, e.k));
        let mut out = Vec::with_capacity(all.len());
        let mut i = 0;
        while i < all.len() {
            let b = bucket_of(&all[i]);
            let mut j = i + 1;
            while j < all.len() && bucket_of(&all[j]) == b {
                j += 1;
            }
            out.extend_from_slice(&group_sorted(&all[i..j], src, kind));
            i = j;
        }
        return out;
    }
    // 1. counting sort of every part by bucket.
    let bucketed: Vec<(Vec<Entry>, Box<[u32; NBUCKETS + 1]>)> = parts
        .into_par_iter()
        .map(|p| {
            let mut off = Box::new([0u32; NBUCKETS + 1]);
            let ids: Vec<u8> = p.iter().map(|e| bucket_of(e) as u8).collect();
            for &b in &ids {
                off[b as usize + 1] += 1;
            }
            for b in 0..NBUCKETS {
                off[b + 1] += off[b];
            }
            let mut pos = *off;
            let mut out = vec![Entry::default(); p.len()];
            for (e, &b) in p.iter().zip(&ids) {
                out[pos[b as usize] as usize] = *e;
                pos[b as usize] += 1;
            }
            (out, off)
        })
        .collect();
    // 2. per bucket: gather, sort, group.
    let outs: Vec<Vec<Entry>> = (0..NBUCKETS)
        .into_par_iter()
        .map(|b| {
            let n: usize = bucketed
                .iter()
                .map(|(_, o)| (o[b + 1] - o[b]) as usize)
                .sum();
            let mut v = Vec::with_capacity(n);
            for (e, o) in &bucketed {
                v.extend_from_slice(&e[o[b] as usize..o[b + 1] as usize]);
            }
            v.sort_unstable_by_key(|e| (e.a, e.b, e.k));
            group_sorted(&v, src, kind)
        })
        .collect();
    drop(bucketed);
    let n: usize = outs.iter().map(|o| o.len()).sum();
    let mut out = Vec::with_capacity(n);
    for o in outs {
        out.extend_from_slice(&o);
    }
    out
}

/// Grouping pass over entries sorted by `(key, k)` (runs never cross the
/// slice boundary).
fn group_sorted(entries: &[Entry], src: Sources<'_>, kind: KeyKind) -> Vec<Entry> {
    let n = entries.len();
    let mut out: Vec<Entry> = Vec::with_capacity(n / 2 + 1);
    let mut reps: Vec<(Position, usize)> = Vec::new();
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && entries[j].same_key(&entries[i]) {
            j += 1;
        }
        if j == i + 1 {
            out.push(entries[i]);
        } else if kind == KeyKind::Exact {
            let mut g = entries[i];
            for e in &entries[i + 1..j] {
                g.w += e.w;
            }
            out.push(g);
        } else {
            // Same hash: verify exact equality.
            reps.clear();
            for e in &entries[i..j] {
                let p = src.materialize(e);
                match reps.iter().find(|(r, _)| same_state(r, &p)) {
                    Some(&(_, gi)) => out[gi].w += e.w,
                    None => {
                        reps.push((p, out.len()));
                        out.push(*e);
                    }
                }
            }
        }
        i = j;
    }
    out
}

/// Materialises grouped entries (order preserved).
pub fn materialize_entries(groups: &[Entry], src: Sources<'_>) -> (Vec<Position>, Vec<f64>) {
    let states: Vec<Position> = if groups.len() >= PAR_MIN {
        groups.par_iter().map(|e| src.materialize(e)).collect()
    } else {
        groups.iter().map(|e| src.materialize(e)).collect()
    };
    (states, groups.iter().map(|e| e.w).collect())
}

/// Entries for a materialised weighted set (`pool[i]`).
pub fn pool_entries(
    states: &[Position],
    weights: &[f64],
    kind: KeyKind,
    enemy: Color,
) -> Vec<Entry> {
    if states.len() >= PAR_MIN {
        states
            .par_iter()
            .zip(weights.par_iter())
            .enumerate()
            .map(|(i, (s, &w))| Entry::pooled(kind.key(s, enemy), i as u32, w))
            .collect()
    } else {
        states
            .iter()
            .zip(weights)
            .enumerate()
            .map(|(i, (s, &w))| Entry::pooled(kind.key(s, enemy), i as u32, w))
            .collect()
    }
}

/// Merges transpositions in a materialised weighted set: states with the
/// same key collapse into the first occurrence with the **sum** of the
/// weights. If there is nothing to merge the input is returned unchanged
/// (same order); otherwise the output is ordered by state hash.
pub fn merge_transpositions(states: Vec<Position>, weights: Vec<f64>) -> (Vec<Position>, Vec<f64>) {
    let n = states.len();
    debug_assert_eq!(n, weights.len());
    if n <= 1 {
        return (states, weights);
    }
    assert!(n < u32::MAX as usize, "too many states to merge");
    let entries = pool_entries(&states, &weights, KeyKind::Hash, Color::White);
    let mut hashes: Vec<u64> = entries.iter().map(|e| e.a).collect();
    if n >= PAR_MIN {
        hashes.par_sort_unstable();
    } else {
        hashes.sort_unstable();
    }
    if hashes.windows(2).all(|w| w[0] != w[1]) {
        return (states, weights);
    }
    drop(hashes);
    let src = Sources {
        parents: &[],
        pool: &states,
    };
    let groups = group_entries(entries, src, KeyKind::Hash);
    materialize_entries(&groups, src)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_sums_transpositions() {
        let start = Position::startpos();
        let mv = |s: &str| Move::from_uci(s).unwrap();
        // 1.Nf3 Nf6 2.Nc3 and 1.Nc3 Nf6 2.Nf3 transpose.
        let mut a = start.clone();
        for m in ["g1f3", "g8f6", "b1c3"] {
            a.make_move(mv(m));
        }
        let mut b = start.clone();
        for m in ["b1c3", "g8f6", "g1f3"] {
            b.make_move(mv(m));
        }
        let mut c = start.clone();
        c.make_move(mv("e2e4"));
        assert!(same_state(&a, &b));
        assert_eq!(state_hash(&a), state_hash(&b));
        assert!(!same_state(&a, &c));
        let (s, w) = merge_transpositions(vec![a.clone(), c.clone(), b], vec![0.25, 0.5, 0.25]);
        assert_eq!(s.len(), 2);
        let ia = s.iter().position(|p| same_state(p, &a)).unwrap();
        assert_eq!(w[ia], 0.5);
    }

    #[test]
    fn entries_roundtrip_moves() {
        let p = Position::from_fen("4k3/1P6/8/8/8/8/8/4K3 w - - 0 1").unwrap();
        let parents = [p.clone()];
        let src = Sources {
            parents: &parents,
            pool: &[],
        };
        for (i, &m) in p.legal_moves().iter().enumerate() {
            let e = Entry::child((1, 2), 0, i, m, 0.5);
            assert_eq!(e.mv(), m);
            assert_eq!(src.materialize(&e), p.after(m));
        }
    }

    #[test]
    fn hash_collisions_do_not_merge() {
        // Force equal hashes for different states: grouping must keep them apart.
        let a = Position::startpos();
        let b = a.after(Move::from_uci("e2e4").unwrap());
        let pool = [a.clone(), b.clone(), a.clone()];
        let entries = vec![
            Entry::pooled((7, 0), 0, 0.25),
            Entry::pooled((7, 0), 1, 0.5),
            Entry::pooled((7, 0), 2, 0.25),
        ];
        let src = Sources {
            parents: &[],
            pool: &pool,
        };
        let g = group_entries(entries, src, KeyKind::Hash);
        assert_eq!(g.len(), 2);
        assert_eq!(g[0].w, 0.5);
        assert_eq!(g[1].w, 0.5);
        let (s, _) = materialize_entries(&g, src);
        assert_eq!(s[0], a);
        assert_eq!(s[1], b);
    }

    #[test]
    fn enemy_key_is_exact_within_an_update() {
        // Random sibling states that reproduce the same observation: equal
        // enemy keys <=> same state.
        let mut rng = fow_core::rng::Rng::new(5);
        for _ in 0..50 {
            let mut p = Position::startpos();
            for _ in 0..rng.below(40) {
                let ms = p.legal_moves();
                if ms.is_empty() || p.king_square(p.side_to_move()).is_none() {
                    break;
                }
                p.make_move(ms[rng.below(ms.len())]);
            }
            let me = !p.side_to_move();
            let moves = p.legal_moves();
            let kids: Vec<Position> = moves.iter().map(|&m| p.after(m)).collect();
            for a in &kids {
                for b in &kids {
                    if a.occupancy(me) != b.occupancy(me)
                        || a.castling_rights().of(me) != b.castling_rights().of(me)
                    {
                        continue;
                    }
                    let ka = enemy_key(a, !me).unwrap();
                    let kb = enemy_key(b, !me).unwrap();
                    assert_eq!(ka == kb, same_state(a, b), "{a:?} {b:?}");
                }
            }
        }
    }

    #[test]
    fn bucketed_grouping_matches_single_sort() {
        // 80k pooled entries over ~3k distinct states, split into uneven parts.
        let mut rng = fow_core::rng::Rng::new(11);
        let mut distinct = Vec::new();
        for _ in 0..3000 {
            let mut p = Position::startpos();
            for _ in 0..rng.below(6) + 1 {
                let ms = p.legal_moves();
                p.make_move(ms[rng.below(ms.len())]);
            }
            distinct.push(p);
        }
        let pool: Vec<Position> = (0..80_000)
            .map(|_| distinct[rng.below(distinct.len())].clone())
            .collect();
        let weights: Vec<f64> = (0..pool.len()).map(|_| rng.next_f64() + 0.01).collect();
        let src = Sources {
            parents: &[],
            pool: &pool,
        };
        for kind in [KeyKind::Hash, KeyKind::Exact] {
            // Exact keys need a common "observer": use a key that includes
            // everything by hashing both colours' views.
            let entries: Vec<Entry> = pool
                .iter()
                .zip(&weights)
                .enumerate()
                .map(|(i, (p, &w))| {
                    let key = match kind {
                        KeyKind::Hash => (state_hash(p), 0),
                        KeyKind::Exact => (state_hash(p), p.occupancy(Color::White)),
                    };
                    Entry::pooled(key, i as u32, w)
                })
                .collect();
            let single = group_entries(entries.clone(), src, KeyKind::Hash);
            let mut parts = Vec::new();
            let mut i = 0;
            while i < entries.len() {
                let n = (rng.below(5000) + 1).min(entries.len() - i);
                parts.push(entries[i..i + n].to_vec());
                i += n;
            }
            parts.reverse();
            let bucketed = group_parts(parts, src, KeyKind::Hash);
            let canon = |g: &[Entry]| {
                let mut v: Vec<(u64, u64)> = g.iter().map(|e| (e.k, e.w.to_bits())).collect();
                v.sort();
                v
            };
            assert_eq!(single.len(), bucketed.len());
            assert_eq!(canon(&single), canon(&bucketed));
            assert!(single.len() <= 3000);
        }
    }

    #[test]
    fn raw_ep_is_part_of_the_key() {
        // Same placement, one with a raw e.p. square that nobody can use.
        let a = Position::from_fen("4k3/8/8/8/4P3/8/8/4K3 b - e3 0 1").unwrap();
        let b = Position::from_fen("4k3/8/8/8/4P3/8/8/4K3 b - - 0 1").unwrap();
        assert_eq!(a.zobrist(), b.zobrist());
        assert!(!same_state(&a, &b));
        assert_ne!(state_hash(&a), state_hash(&b));
    }
}
