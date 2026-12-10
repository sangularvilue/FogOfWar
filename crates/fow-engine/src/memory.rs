//! [`ObsMemory`]: what a player can remember from its own observation
//! stream. Reusable by every agent (and by NN feature encoders).
//!
//! Tracked:
//!
//! * **Last-seen enemy pieces** (square, kind, ply). Updated from
//!   `enemy_visible` after every observation; a remembered piece is dropped
//!   when its square is later seen empty / occupied by something else, or
//!   when keeping it would exceed the enemy's material upper bound for that
//!   kind (then the entry nearest to a new sighting of that kind is dropped,
//!   ties: oldest first, then lowest square).
//!   When the game starts from the standard initial position (our own pieces
//!   are on their initial squares at ply 0) the enemy's initial setup is
//!   remembered as seen at ply 0 — that is rules knowledge, not peeking.
//! * **Enemy pieces we captured** (a capture destination is always visible,
//!   so we saw what we took; en passant included).
//! * **Own pieces we lost**, with the square, and the ply of the last
//!   opponent capture.
//! * **Upper bounds** on the enemy material that may still exist.
//! * **Revealed / hidden squares** of the last ply.

use fow_core::bitboard::{bb, squares_of};
use fow_core::{file_of, rank_of, Bitboard, Color, Observation, PieceKind, Position, Square};

/// A remembered enemy piece.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SeenPiece {
    pub kind: PieceKind,
    /// Ply of the observation in which it was last seen there.
    pub ply: u32,
}

/// A captured piece (ours or theirs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Capture {
    pub kind: PieceKind,
    /// Square the piece stood on when captured.
    pub square: Square,
    /// Ply of the observation that followed the capture.
    pub ply: u32,
}

const INITIAL_COUNT: [u32; 6] = [8, 2, 2, 2, 1, 1];

/// Observation-history tracker for one player. Feed it every observation in
/// order with [`ObsMemory::update`].
#[derive(Clone, Debug)]
pub struct ObsMemory {
    color: Color,
    current: Option<Observation>,
    previous: Option<Observation>,
    last_seen: [Option<SeenPiece>; 64],
    captured: Vec<Capture>,
    lost: Vec<Capture>,
    captured_count: [u32; 6],
    lost_count: [u32; 6],
    last_enemy_capture: Option<u32>,
    revealed: Bitboard,
    hidden: Bitboard,
    /// The game started from the standard initial position.
    standard_start: bool,
}

impl ObsMemory {
    pub fn new(color: Color) -> ObsMemory {
        ObsMemory {
            color,
            current: None,
            previous: None,
            last_seen: [None; 64],
            captured: Vec::new(),
            lost: Vec::new(),
            captured_count: [0; 6],
            lost_count: [0; 6],
            last_enemy_capture: None,
            revealed: 0,
            hidden: 0,
            standard_start: false,
        }
    }

    /// Forgets everything (new game as `color`).
    pub fn reset(&mut self, color: Color) {
        *self = ObsMemory::new(color);
    }

    pub fn color(&self) -> Color {
        self.color
    }

    /// The latest observation.
    pub fn current(&self) -> Option<&Observation> {
        self.current.as_ref()
    }

    /// The observation before the latest one.
    pub fn previous(&self) -> Option<&Observation> {
        self.previous.as_ref()
    }

    /// Ply of the latest observation (0 before any).
    pub fn ply(&self) -> u32 {
        self.current.as_ref().map_or(0, |o| o.ply)
    }

    /// Processes the next observation.
    pub fn update(&mut self, obs: &Observation) {
        debug_assert_eq!(obs.observer, self.color, "ObsMemory fed a foreign observation");
        let prev = self.current.take();
        let ply = obs.ply;

        match &prev {
            None => {
                if obs.ply == 0 && is_initial_setup(obs) {
                    self.standard_start = true;
                    let start = Position::startpos();
                    for k in PieceKind::ALL {
                        for sq in squares_of(start.pieces(!self.color, k)) {
                            self.last_seen[sq as usize] = Some(SeenPiece { kind: k, ply: 0 });
                        }
                    }
                }
            }
            Some(p) => {
                if let Some(m) = obs.last_own_move {
                    // Our move: did it capture? The destination was visible.
                    let cap = p
                        .known_piece_at(m.to)
                        .filter(|pc| pc.color != self.color)
                        .map(|pc| (pc.kind, m.to))
                        .or_else(|| {
                            let pawn_move = p.own[PieceKind::Pawn.index()] & bb(m.from) != 0;
                            (pawn_move
                                && p.ep_square == Some(m.to)
                                && file_of(m.from) != file_of(m.to))
                            .then(|| {
                                let victim = match self.color {
                                    Color::White => m.to - 8,
                                    Color::Black => m.to + 8,
                                };
                                (PieceKind::Pawn, victim)
                            })
                        });
                    if let Some((kind, square)) = cap {
                        self.captured.push(Capture { kind, square, ply });
                        self.captured_count[kind.index()] += 1;
                        self.last_seen[square as usize] = None;
                    }
                } else if ply > p.ply {
                    // Opponent's ply: own pieces can only disappear.
                    let gone = p.own_occupancy() & !obs.own_occupancy();
                    for sq in squares_of(gone) {
                        if let Some(pc) = p.known_piece_at(sq) {
                            self.lost.push(Capture {
                                kind: pc.kind,
                                square: sq,
                                ply,
                            });
                            self.lost_count[pc.kind.index()] += 1;
                            self.last_enemy_capture = Some(ply);
                        }
                    }
                }
                self.revealed = obs.visible & !p.visible;
                self.hidden = p.visible & !obs.visible;
            }
        }

        // Fresh sightings (kind k on a square not already remembered as k).
        let mut fresh = [0 as Bitboard; 6];
        for k in PieceKind::ALL {
            for sq in squares_of(obs.enemy_visible[k.index()]) {
                if self.last_seen[sq as usize].map(|s| s.kind) != Some(k) {
                    fresh[k.index()] |= bb(sq);
                }
            }
        }
        // Visible squares overwrite memory.
        for sq in squares_of(obs.visible) {
            self.last_seen[sq as usize] = obs
                .known_piece_at(sq)
                .filter(|pc| pc.color != self.color)
                .map(|pc| SeenPiece { kind: pc.kind, ply });
        }
        self.current = Some(obs.clone());
        self.previous = prev;
        self.enforce_bounds(&fresh);
    }

    /// Drops remembered (fogged) entries that would exceed material bounds.
    fn enforce_bounds(&mut self, fresh: &[Bitboard; 6]) {
        let Some(obs) = self.current.as_ref() else {
            return;
        };
        let fog = !obs.visible;
        let visible_total: u32 = obs.enemy_visible.iter().map(|b| b.count_ones()).sum();
        let mut drops: Vec<Square> = Vec::new();
        for k in PieceKind::ALL {
            let allowed = self.enemy_max_of_kind(k);
            let visible = obs.enemy_visible[k.index()].count_ones();
            let mut entries: Vec<(u32, u32, Square)> = squares_of(fog)
                .filter_map(|sq| {
                    let s = self.last_seen[sq as usize]?;
                    (s.kind == k).then(|| {
                        let d = squares_of(fresh[k.index()])
                            .map(|f| manhattan(f, sq))
                            .min()
                            .unwrap_or(u32::MAX);
                        (d, s.ply, sq)
                    })
                })
                .collect();
            let excess = (visible + entries.len() as u32).saturating_sub(allowed) as usize;
            if excess > 0 {
                entries.sort_unstable();
                drops.extend(entries.iter().take(excess).map(|e| e.2));
            }
        }
        for sq in drops.drain(..) {
            self.last_seen[sq as usize] = None;
        }
        // Total bound: drop the oldest entries.
        let mut entries: Vec<(u32, Square)> = squares_of(fog)
            .filter_map(|sq| self.last_seen[sq as usize].map(|s| (s.ply, sq)))
            .collect();
        let excess =
            (visible_total + entries.len() as u32).saturating_sub(self.enemy_max_total()) as usize;
        if excess > 0 {
            entries.sort_unstable();
            for &(_, sq) in entries.iter().take(excess) {
                self.last_seen[sq as usize] = None;
            }
        }
    }

    // ----- queries -----

    /// Last-seen enemy piece on `sq` (currently visible pieces have
    /// `ply == self.ply()`).
    pub fn last_seen(&self, sq: Square) -> Option<SeenPiece> {
        self.last_seen[sq as usize]
    }

    /// All remembered enemy pieces (visible ones included).
    pub fn remembered(&self) -> impl Iterator<Item = (Square, SeenPiece)> + '_ {
        (0..64u8).filter_map(move |sq| self.last_seen[sq as usize].map(|s| (sq, s)))
    }

    /// Remembered enemy pieces on currently fogged squares.
    pub fn remembered_hidden(&self) -> impl Iterator<Item = (Square, SeenPiece)> + '_ {
        let fog = self.current.as_ref().map_or(!0, |o| !o.visible);
        squares_of(fog).filter_map(move |sq| self.last_seen[sq as usize].map(|s| (sq, s)))
    }

    /// Squares of remembered (fogged) enemy pieces.
    pub fn remembered_hidden_bb(&self) -> Bitboard {
        self.remembered_hidden().fold(0, |a, (sq, _)| a | bb(sq))
    }

    /// Plies since `s` was seen.
    pub fn age(&self, s: SeenPiece) -> u32 {
        self.ply().saturating_sub(s.ply)
    }

    /// Where the enemy king is believed to be: visible, else the remembered
    /// square. Returns `(square, age)`.
    pub fn enemy_king_hint(&self) -> Option<(Square, u32)> {
        self.remembered()
            .find(|(_, s)| s.kind == PieceKind::King)
            .map(|(sq, s)| (sq, self.age(s)))
    }

    /// Enemy pieces we captured, in order.
    pub fn captured(&self) -> &[Capture] {
        &self.captured
    }

    /// How many enemy pieces of `kind` we captured.
    pub fn captured_count(&self, kind: PieceKind) -> u32 {
        self.captured_count[kind.index()]
    }

    /// Own pieces we lost, in order.
    pub fn lost(&self) -> &[Capture] {
        &self.lost
    }

    pub fn lost_count(&self, kind: PieceKind) -> u32 {
        self.lost_count[kind.index()]
    }

    /// Ply of the last observation in which we found a piece of ours
    /// captured.
    pub fn last_enemy_capture_ply(&self) -> Option<u32> {
        self.last_enemy_capture
    }

    /// Upper bound on the number of enemy pieces (king included).
    pub fn enemy_max_total(&self) -> u32 {
        16u32.saturating_sub(self.captured_count.iter().sum())
    }

    /// Upper bound on the number of enemy pawns.
    pub fn enemy_max_pawns(&self) -> u32 {
        self.enemy_max_of_kind(PieceKind::Pawn)
    }

    /// Whether the game started from the standard initial position (as far
    /// as our own pieces tell).
    pub fn standard_start(&self) -> bool {
        self.standard_start
    }

    /// Number of moves the opponent has made (plies are counted from the
    /// start of the game).
    pub fn enemy_moves_made(&self) -> u32 {
        let n = self.ply();
        match self.color {
            Color::White => n / 2,
            Color::Black => n.div_ceil(2),
        }
    }

    /// Upper bound on the number of enemy pawns that may have promoted:
    /// pawns neither captured nor visible now, and — from the standard
    /// start — at most one per 5 enemy moves (a pawn needs at least 5 moves
    /// to promote).
    pub fn enemy_max_promoted(&self) -> u32 {
        let visible_pawns = self
            .current
            .as_ref()
            .map_or(0, |o| o.enemy_visible[PieceKind::Pawn.index()].count_ones());
        let b = 8u32.saturating_sub(self.captured_count(PieceKind::Pawn) + visible_pawns);
        if self.standard_start {
            b.min(self.enemy_moves_made() / 5)
        } else {
            b
        }
    }

    /// Upper bound on the number of enemy pieces of `kind` (assuming the
    /// standard initial material).
    pub fn enemy_max_of_kind(&self, kind: PieceKind) -> u32 {
        let base = INITIAL_COUNT[kind.index()];
        let extra = match kind {
            PieceKind::Pawn | PieceKind::King => 0,
            _ => self.enemy_max_promoted(),
        };
        (base + extra).saturating_sub(self.captured_count(kind))
    }

    /// Bounds for every kind, indexed by `PieceKind::index()`.
    pub fn enemy_max(&self) -> [u32; 6] {
        PieceKind::ALL.map(|k| self.enemy_max_of_kind(k))
    }

    /// Squares that became visible with the latest observation.
    pub fn revealed(&self) -> Bitboard {
        self.revealed
    }

    /// Squares that became fogged with the latest observation.
    pub fn hidden(&self) -> Bitboard {
        self.hidden
    }
}

fn manhattan(a: Square, b: Square) -> u32 {
    (file_of(a).abs_diff(file_of(b)) + rank_of(a).abs_diff(rank_of(b))) as u32
}

/// Our pieces are exactly on their initial squares.
fn is_initial_setup(obs: &Observation) -> bool {
    let start = Position::startpos();
    PieceKind::ALL
        .into_iter()
        .all(|k| obs.own[k.index()] == start.pieces(obs.observer, k))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fow_core::types::squares::*;
    use fow_core::{Game, Move};

    /// Plays UCI moves and returns a memory for `who` fed with every
    /// observation.
    fn play(fen: Option<&str>, moves: &[&str], who: Color) -> (Game, ObsMemory) {
        let mut g = match fen {
            Some(f) => Game::from_fen(f).unwrap(),
            None => Game::new(),
        };
        let mut mem = ObsMemory::new(who);
        mem.update(&g.observation(who));
        for m in moves {
            g.push(Move::from_uci(m).unwrap()).unwrap();
            mem.update(&g.observation(who));
        }
        (g, mem)
    }

    #[test]
    fn initial_setup_is_remembered() {
        let (_, mem) = play(None, &[], Color::White);
        assert_eq!(mem.remembered().count(), 16);
        assert_eq!(
            mem.last_seen(E8),
            Some(SeenPiece {
                kind: PieceKind::King,
                ply: 0
            })
        );
        assert_eq!(mem.enemy_king_hint(), Some((E8, 0)));
        assert_eq!(mem.enemy_max_total(), 16);
        assert_eq!(mem.enemy_max_of_kind(PieceKind::Queen), 1);
        // A game from a custom FEN starts with an empty memory.
        let (_, mem) = play(Some("4k3/8/8/8/8/8/8/4K3 w - - 0 1"), &[], Color::White);
        assert_eq!(mem.remembered().count(), 0);
    }

    #[test]
    fn sightings_captures_and_losses() {
        // 1.e4 d5: White's e4 pawn now sees the d5 pawn.
        let (_, mem) = play(None, &["e2e4", "d7d5"], Color::White);
        assert_eq!(
            mem.last_seen(D5),
            Some(SeenPiece {
                kind: PieceKind::Pawn,
                ply: 2
            })
        );
        // The d7 entry was dropped: 8 pawns at most, d5 is the fresh
        // sighting and d7 the nearest remembered pawn.
        assert_eq!(mem.last_seen(D7), None);
        assert_eq!(mem.last_seen(E7).map(|s| s.kind), Some(PieceKind::Pawn));
        assert_eq!(mem.revealed() & bb(D5), bb(D5));

        // 2.exd5 Qxd5: we took a pawn, then lost one on d5.
        let (_, mem) = play(None, &["e2e4", "d7d5", "e4d5", "d8d5"], Color::White);
        assert_eq!(
            mem.captured(),
            &[Capture {
                kind: PieceKind::Pawn,
                square: D5,
                ply: 3
            }]
        );
        assert_eq!(
            mem.lost(),
            &[Capture {
                kind: PieceKind::Pawn,
                square: D5,
                ply: 4
            }]
        );
        assert_eq!(mem.last_enemy_capture_ply(), Some(4));
        assert_eq!(mem.enemy_max_pawns(), 7);
        assert_eq!(mem.enemy_max_total(), 15);
        // Black's view of the same game.
        let (_, bm) = play(None, &["e2e4", "d7d5", "e4d5", "d8d5"], Color::Black);
        assert_eq!(bm.lost().len(), 1);
        assert_eq!(bm.captured().len(), 1);
        assert_eq!(bm.captured()[0].kind, PieceKind::Pawn);
    }

    #[test]
    fn remembered_piece_dropped_when_seen_elsewhere_or_empty() {
        // White rook on a1 sees the a-file up to the black rook on a8.
        let fen = "r3k3/8/8/8/8/8/8/R3K3 w - - 0 1";
        let (_, mem) = play(Some(fen), &[], Color::White);
        assert_eq!(mem.last_seen(A8).map(|s| s.kind), Some(PieceKind::Rook));
        // White moves the rook off the file: a8 becomes fogged, memory stays.
        let (_, mem) = play(Some(fen), &["a1b1"], Color::White);
        assert_eq!(mem.last_seen(A8).map(|s| s.kind), Some(PieceKind::Rook));
        assert!(mem.hidden() & bb(A8) != 0);
        assert_eq!(mem.remembered_hidden().count(), 1);
        // Black's rook slips to a2 unseen; White's rook goes to b8 and sees
        // a8 empty: the stale entry is dropped.
        let (_, mem) = play(Some(fen), &["a1b1", "a8a2", "b1b8"], Color::White);
        assert_eq!(mem.last_seen(A8), None);
        assert_eq!(mem.last_seen(A2), None); // never seen
        // King bound (1): 1.Ra8 sees the king on e8; 1...Kd8 is seen on d8
        // and hides e8 behind it, so the stale e8 entry must go.
        let fen = "4k3/8/8/8/8/8/8/R3K3 w - - 0 1";
        let (g, mem) = play(Some(fen), &["a1a8", "e8d8"], Color::White);
        assert_eq!(g.observation(Color::White).visible & bb(E8), 0);
        assert_eq!(mem.last_seen(D8).map(|s| s.kind), Some(PieceKind::King));
        assert_eq!(mem.last_seen(E8), None);
        assert_eq!(mem.enemy_king_hint(), Some((D8, 0)));
    }

    #[test]
    fn en_passant_capture_is_recorded() {
        let fen = "4k3/3p4/8/4P3/8/8/8/4K3 b - - 0 1";
        let (_, mem) = play(Some(fen), &["d7d5", "e5d6"], Color::White);
        assert_eq!(
            mem.captured(),
            &[Capture {
                kind: PieceKind::Pawn,
                square: D5,
                ply: 2
            }]
        );
        let (_, bm) = play(Some(fen), &["d7d5", "e5d6"], Color::Black);
        assert_eq!(bm.lost()[0].square, D5);
    }

    #[test]
    fn revealed_and_hidden_squares() {
        let (g, mem) = play(None, &["g1f3"], Color::White);
        let obs = g.observation(Color::White);
        let prev = Position::startpos().observation(Color::White);
        assert_eq!(mem.revealed(), obs.visible & !prev.visible);
        assert_eq!(mem.hidden(), prev.visible & !obs.visible);
        assert!(mem.revealed() & bb(G5) != 0); // knight on f3 sees g5
        assert!(mem.revealed() & bb(E5) != 0);
    }
}
