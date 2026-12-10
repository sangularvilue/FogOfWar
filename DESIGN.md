# fogchess — design contract

A strong, **non-cheating** Fog of War (FoW) chess engine in Rust, with Python
bindings for training neural networks against it.

"Non-cheating" is enforced architecturally: a playing agent only ever receives
`Observation`s produced by the referee (`Game`). It never receives a
`Position` of the true game. Everything an agent believes about hidden pieces
it must infer from its own observation history.

## Workspace layout

| Path | Purpose |
|---|---|
| `crates/fow-core` | Rules, move generation, visibility, `Observation`, `Game` referee, FEN/UCI, Zobrist, NN encodings. No dependencies. |
| `crates/fow-engine` | Belief tracking (particle filter over hidden states), perfect-information alpha-beta searcher, FoW agents (PIMC etc.), `Agent` trait. |
| `crates/fow-arena` | Binary for engine-vs-engine matches, Elo estimates, logs. |
| `crates/fow-py` | PyO3 bindings, built with maturin into the `fogchess` Python package (`python/fogchess`). |
| `tools/reference` | Independent Python reference implementation of the rules (on top of python-chess) used to cross-check `fow-core`. |

Conventions: square index `a1=0, b1=1, …, h1=7, a2=8, …, h8=63` (little-endian
rank-file). `Bitboard = u64`, bit `i` = square `i`. `Color::White=0, Black=1`.
`PieceKind`: `Pawn=0, Knight=1, Bishop=2, Rook=3, Queen=4, King=5`.

## 1. Rules (chess.com "Fog of War" variant)

* Standard initial position, standard piece movement, promotion to Q/R/B/N,
  en passant.
* **No check, no checkmate.** A move that leaves or puts one's own king en
  prise is legal. Castling is allowed out of, through and into attacked
  squares. Castling requires: the king and that rook have never moved (castling
  right still held), and every square strictly between king and rook is empty.
  Castling is written in UCI as the king's two-square move (`e1g1`, `e1c1`,
  `e8g8`, `e8c8`).
* "Legal moves" in this document always means these FoW-legal (i.e.
  pseudo-legal) moves.
* A castling right is lost when the king moves, when that rook moves, or when
  that rook is captured on its home square.
* **The game ends when a king is captured**; the capturing side wins.
* Draws (all automatic, adjudicated by the referee):
  * 50-move rule: halfmove clock reaches 100 (no capture and no pawn move for 100 plies).
  * Threefold repetition of the full position (piece placement, side to move,
    castling rights, and the en-passant square *only if the side to move has a
    pawn that can capture en passant*).
  * Side to move has no legal moves (practically unreachable).
  * Optional `max_plies` cap (configurable on `Game`, default: none) — reported
    as its own draw reason so training code can treat it as truncation.

## 2. Visibility

For a color `c`, in a position `p`, **`visible(p, c)`** is:

* every square occupied by a piece of color `c`, plus
* the destination square of every legal move `c` would have **if `c` were to
  move** in `p`.

Consequences (all follow from the definition; implementations must not add
special cases beyond it):

* Sliders see every empty square along each ray up to and including the first
  enemy piece; the ray stops at an own piece.
* Knights and kings see every target square not occupied by an own piece.
* Pawns see the square in front only if it is empty, the double-push square
  only if both squares are empty and the pawn is on its start rank, and a
  diagonal square only if it holds an enemy piece (or is the en-passant target
  of a currently available en-passant capture). A pawn blocked by an enemy
  piece therefore does *not* see that piece.
* The en-passant destination counts only when `c` is actually to move in `p`
  (an en-passant right never exists for the side that just moved).
* **Extra rule (the only addition to the definition):** when `c` is to move
  and has an en-passant capture available, the square of the enemy pawn that
  can be captured en passant is also visible. (Source: Obscuro paper, arXiv
  2506.01242, Appendix A: "If a pawn can capture en passant, the pawn that can
  be captured en passant is visible." Chess.com's help page says the same.)
  The same appendix confirms the rest of §1–§2: observation = all squares onto
  which one's pieces can legally move; a pawn blocked by an enemy piece does not
  see it; no check; castling into/out of/through check is legal; threefold and
  50-move draws are automatic; no insufficient-material draw; both players
  always know their exact legal-move set.
* A castling destination (`g1`/`c1`/`g8`/`c8`) is visible when that castling move is legal.

## 3. Observation

The referee produces, for each player, an `Observation` after **every** ply (and
one at the start of the game). It is everything that player knows *at that
moment* beyond its own memory:

```rust
pub struct Observation {
    pub observer: Color,
    pub side_to_move: Color,
    pub ply: u32,                      // plies played so far (0 at start)
    pub visible: Bitboard,             // visible(p, observer)
    pub own: [Bitboard; 6],            // observer's pieces by kind (always fully known)
    pub enemy_visible: [Bitboard; 6],  // enemy pieces on visible squares, by kind
    pub own_castling: [bool; 2],       // observer still holds [kingside, queenside] right
    pub castle_legal: [bool; 2],       // castling would be legal now if observer were to move
    pub ep_square: Option<Square>,     // en-passant destination, only if observer is to move and can capture e.p.
    pub last_own_move: Option<Move>,   // Some(m) iff this observation immediately follows observer's own move m
    pub outcome: Option<Outcome>,      // set once the game is over
}
```

Required invariant: **the observer's legal moves are a function of the
observation alone.** `Observation::legal_moves()` must return exactly
`Position::legal_moves()` of the true position whenever `side_to_move ==
observer` (sliders/knights/kings never need to look into fog; pawn pushes use
"visible and empty"; captures use `enemy_visible`; castling uses
`castle_legal`; en passant uses `ep_square`).

Belief consistency uses `Observation::same_info(&other)`: equality of every
field except `ply`, `last_own_move` and `outcome`.

## 4. fow-core API (contract for downstream crates)

```rust
// types
pub type Square = u8; pub type Bitboard = u64;
pub enum Color { White, Black }                 // Copy, Eq, Hash, Debug; fn opposite(); fn index()
pub enum PieceKind { Pawn, Knight, Bishop, Rook, Queen, King }
pub struct Piece { pub color: Color, pub kind: PieceKind }
pub struct Move { pub from: Square, pub to: Square, pub promo: Option<PieceKind> }  // Copy, Eq, Hash, Ord
impl Move { fn to_uci(&self) -> String; fn from_uci(s: &str) -> Result<Move, ParseError>; }
pub fn square_name(sq) -> String; pub fn parse_square(&str) -> Option<Square>;

// position (copy-make; Clone + cheap; no unmake required)
pub struct Position { .. }
impl Position {
    pub fn startpos() -> Self;
    pub fn from_fen(fen: &str) -> Result<Self, FenError>;
    pub fn to_fen(&self) -> String;              // ep field written after every double push (python-chess `en_passant="fen"` style)
    pub fn side_to_move(&self) -> Color;
    pub fn piece_at(&self, sq: Square) -> Option<Piece>;
    pub fn pieces(&self, c: Color, k: PieceKind) -> Bitboard;
    pub fn occupancy(&self, c: Color) -> Bitboard;
    pub fn castling_rights(&self) -> CastlingRights;
    pub fn ep_square(&self) -> Option<Square>;   // raw: set after every double push
    pub fn halfmove_clock(&self) -> u32;
    pub fn legal_moves(&self) -> MoveList;       // side to move; MoveList = fixed-capacity array, iterable, len()
    pub fn moves_for(&self, c: Color) -> MoveList; // as if c were to move (e.p. only if c is side to move)
    pub fn make_move(&mut self, m: Move) -> MoveUndoInfo; // returns captured piece etc.; assumes m legal
    pub fn is_legal(&self, m: Move) -> bool;
    pub fn visible(&self, c: Color) -> Bitboard;
    pub fn observation(&self, c: Color) -> Observation; // last_own_move = None, outcome = None
    pub fn zobrist(&self) -> u64;                // repetition key (e.p. only if capturable)
    pub fn king_square(&self, c: Color) -> Option<Square>;
    pub fn attacks_square(&self, by: Color, sq: Square) -> bool;  // can `by` capture on sq if it were to move
}

// referee
pub enum DrawReason { FiftyMove, Repetition, NoLegalMoves, MaxPlies }
pub enum Outcome { Win { winner: Color }, Draw(DrawReason) }   // Win = king captured
pub struct Game { .. }
impl Game {
    pub fn new() -> Self; pub fn from_fen(fen: &str) -> Result<Self, FenError>;
    pub fn with_max_plies(self, n: u32) -> Self;
    pub fn position(&self) -> &Position;          // REFEREE ONLY — never hand to an agent
    pub fn legal_moves(&self) -> MoveList;
    pub fn push(&mut self, m: Move) -> Result<(), IllegalMove>;
    pub fn outcome(&self) -> Option<Outcome>;
    pub fn ply(&self) -> u32; pub fn moves(&self) -> &[Move];
    pub fn observation(&self, c: Color) -> Observation; // full observation incl. last_own_move & outcome
}

// NN encodings (module `encode`), always from the observer's point of view:
// boards are flipped vertically for Black so the observer always plays "up".
pub const NUM_PLANES: usize = 16;  // planes(obs): 0-5 own P,N,B,R,Q,K; 6-11 visible enemy P..K;
                                   // 12 visible mask; 13 own kingside right; 14 own queenside right; 15 all ones
pub fn observation_planes(obs: &Observation, out: &mut [f32]); // len NUM_PLANES*64, plane-major, index = plane*64 + sq'
pub const NUM_ACTIONS: usize = 4672; // AlphaZero 8x8x73 policy encoding, from the mover's perspective
pub fn move_to_action(m: Move, mover: Color) -> usize;
pub fn action_to_move(a: usize, obs: &Observation) -> Option<Move>; // queen promotion implied for pawn moves to last rank via queen-move planes
pub fn legal_action_mask(obs: &Observation, out: &mut [bool]);  // len NUM_ACTIONS
```

AlphaZero action layout: `action = from_sq' * 73 + plane`, `sq'` = square
after flipping for Black. Planes 0–55: queen-like moves, `direction*7 +
(distance-1)`, directions in order N, NE, E, SE, S, SW, W, NW (from the mover's
view). Planes 56–63: knight moves in order (+1,+2), (+2,+1), (+2,−1), (+1,−2),
(−1,−2), (−2,−1), (−2,+1), (−1,+2) as (file delta, rank delta). Planes 64–72:
underpromotions, `64 + 3*piece + dir` with piece order N, B, R and dir order
capture-left (file −1), straight, capture-right (file +1). Queen promotions use
the queen-move planes.

## 5. Agents (fow-engine)

```rust
pub trait Agent {
    fn name(&self) -> String;
    fn new_game(&mut self, color: Color, seed: u64);
    fn observe(&mut self, obs: &Observation);                    // after every ply (and at start)
    /// Probability distribution over the legal moves (sums to 1). Must be a
    /// pure function of (config, seed, observation history, limits).
    fn policy(&mut self, limits: &SearchLimits) -> Vec<(Move, f32)>;
    /// Default: sample from `policy` with the agent's own seeded RNG.
    fn choose_move(&mut self, limits: &SearchLimits) -> Move;
    fn last_info(&self) -> Option<AgentInfo> { None }           // value estimate, belief size, ... (for logging/training)
}
```

The arena, data generators and Python bindings drive agents only through this
trait. The "oracle" (a full-information alpha-beta player) exists only as an
upper-bound reference: it is a separately named type, never implements
`Agent`, and is labelled as cheating in every report.

**Anti-cheat test (must pass for every agent):** build pairs of referee games
whose observation streams are identical for one player but whose hidden states
differ; with the same seed and node/depth limits, that player's `policy` output
must be bit-identical in both games.

**Optimal FoW play can require mixed strategies** (a deterministic policy lets
an opponent reconstruct hidden moves). So agents return distributions; the
temperature/mixing is part of each agent's config. Strategic mixing (from
search, later CFR) is distinct from exploration noise for training.

## 6. Roadmap

Phase I — simulator (this crate set): rules, visibility, referee, encodings,
independent cross-check, anti-cheat harness.

Phase II — family of classical engines, all tunable (many styles from parameters):

| Id | Name | Idea |
|---|---|---|
| E0 | Random | uniform over legal moves |
| E1 | Greedy | king capture > best visible capture (MVV-LVA) > development; softmax |
| E2 | Scout | greedy + maximise useful newly visible squares |
| E3 | Guardian | greedy + king safety: minimise fogged lines/squares from which the king can be captured |
| E4 | Bayesian | belief tracker + one-ply expected objective: E[value] − w·P(king captured) + w·information gain + … |
| E5 | Search | belief tracker + PIMC: alpha-beta in sampled worlds, averaged in win-probability space |
| —  | Oracle | full-information alpha-beta. CHEATS. Reference ceiling only. |

Belief tracker: exact enumeration of the information set while it fits under a
cap (Obscuro reports ~17k positions on average), weighted particles beyond the
cap, opponent-model weights, recovery when the set empties. Exposes
per-square marginals (for NN inputs), entropy, size.

Phase III — supervised imitation: Rust generates engine-vs-engine games in
parallel; each decision records observation features, legal actions, the
teacher's policy, the final outcome, and the true hidden board (label for a
belief head — never an input). PyTorch network with policy / value (W/D/L) /
belief heads, trainable on Apple-silicon MPS or CPU.

Phase IV/V — PPO against the engine family, then an AlphaStar-style league
(frozen snapshots, exploiters, opponent sampling from the payoff matrix / a
Nash mixture). Needs a batched Rust environment for throughput.

Phase VI — information-set search: ISMCTS, then CFR-family subgame solving
(Obscuro-style KLUSS), with the network as leaf evaluator / prior.

## 7. Evaluation suite

* Score/Elo vs fixed engines (colour-balanced, confidence intervals, SPRT for promotions).
* Full round-robin payoff matrix (strength is not transitive in FoW).
* Avoidable king losses (king capturable after our move in the true state while
  some alternative was safe in every world we considered possible).
* Belief quality: true-state survival rate, hidden-piece prediction accuracy,
  calibration (evaluation harness only — the referee checks the agent's belief
  against the truth after the fact; the agent never sees it).
* Win rate by colour, strength per second of compute.
* Information-isolation (anti-cheat) tests in CI.

## 8. Lessons from prior work (Obscuro paper; opowell/obscuro-chess JS engine)

Belief
* Obscuro keeps the *entire* set P of positions consistent with its
  observations (usually |P| ≤ 10⁶; paper reports ~17k on average) and samples a
  few hundred for search. obscuro-chess measured typical |P| in the hundreds,
  capped at 10⁶ with unbiased resampling to half beyond the cap.
* Filter P after our *own* move too (the observation right after our move
  carries information), then expand by every opponent move. Opponent moves that
  would capture our king are pruned automatically (the game would have ended).
* Merge transpositions by Zobrist, **summing** weights. Do not prune the tail of
  P by weight — keep it exact while it fits.
* A move prior (softmax of cheap per-move features, mixed with a uniform
  floor ≈ 0.04, fitted by max-likelihood on human games) improved true-state
  log-loss from 6.20 (uniform) to 4.88. Judge belief quality by log-loss of the
  true state, not by rank.
* Test: the true state is always in P whenever no cap was hit.

Search / evaluation
* Leaf value scale matters a lot. A logistic "fog value" fitted on engine
  score + material beat raw win/draw/loss conversions; win/draw/loss-scaled leaves
  left the king capturable in >50% of probes vs ~15% for centipawn-like leaves.
  → Measure "moves leaving the king capturable" as a first-class metric.
* Leaf depth helped more than a bigger tree; "information-state" features fit
  better but played worse — always confirm with games, not fit quality.
* Worlds sampled in proportion to the posterior.
* Pure argmax over sampled worlds should be checked for hedging: obscuro-chess
  found its "purification" step discarded mixing almost always until fixed.

Harness pitfalls (they voided their own early results)
* State leaking between searches (e.g. a transposition table carried over)
  made identical configurations disagree on 39% of moves → searches must be
  deterministic given (seed, observation history, limits): clear or key the TT.
* Wall-clock timeouts silently falling back to a weaker evaluator → evaluation
  matches use node/depth limits, never silent fallbacks.
* Self-play white wins 10–11 of 12 in their engine while humans are ~50/50 →
  always colour-balance and report results by colour.
* Regression fixtures to port: blocked (incl. double-push-blocked-on-middle)
  pawn pushes; king stepping onto a square covered by an unseen pawn;
  1.c4 d5 2.Qa4 d4?? 3.Qxe8 (king capture through fog).

## 9. Network input: the raw observation stream (decision)

The networks we train from now on read **only their own raw observation
stream**: what the player sees each ply, from its own point of view. No
engine-derived input: no belief planes, no remembered-piece memory, no
material counts, no staleness. Each ply contributes only what is new
(zero redundancy), and attention (a transformer) learns which pieces
relate and does the inference itself. The engines (E4/E5) keep their
belief tracker; this decision concerns the networks only. The engineered
ResNet features (`docs/FEATURES.md`, v1/v2) stay available for comparison
and for the shipped networks.

* **Token format** (`fow-data::tokens`, version `TOKEN_FORMAT_VERSION` = 1;
  Python `fogchess.Tokenizer`): per observation, one `(square, content)`
  token per square whose content changed (fog / visible-empty / own P..K /
  enemy P..K; squares oriented as in §4, so moves line up with the 4672
  actions), then one step token (kind, ply, to-move, our move when we moved,
  castling flags, e.p. square, outcome). The start observation is a full
  snapshot. The tokens invert exactly to the observations and are a pure
  function of them (anti-cheat harness test).
* **Training data** is stored as move lists plus the teacher's sparse policy
  and value; tokens, legal moves, outcomes and the hidden-board label (a
  training target of an optional belief head, never an input) are replayed
  in Rust on load.
* **Model** (`python/fogchess/seq`): causal transformer over one player's
  tokens, decisions read at the step tokens where the player is to move;
  policy over the 4672 actions from 64 square slots; W/D/L value; a KV-cache
  path for play. See `python/fogchess/seq/README.md`. The model's
  structural priors are pure indices over the player's own stream (the
  latest token per square, the previous token about the same square, a
  move's from/to squares), not derived inputs.
* **First measurement** (Round 2 data: 4,200 E5/E4 games, one CPU thread,
  3,000 steps): the transformer trails the engineered-plane ResNets —
  top-1 0.50 vs 0.53 (v1) / 0.57 (v2), 0.66 vs 0.77 / 0.91 against
  guardian, 0.19 head-to-head against v2. With engineered inputs the board,
  the remembered pieces and the belief are given; the transformer must
  learn them. At this budget it is compute-limited (still improving; half
  the games give the same result), so the next step is longer training,
  then more games or RL.
