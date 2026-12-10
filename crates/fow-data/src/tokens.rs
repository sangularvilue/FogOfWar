//! Raw observation-stream tokens for sequence models (token format
//! [`TOKEN_FORMAT_VERSION`] = 1).
//!
//! A sequence network sees **only its own observation stream**: no belief,
//! no remembered pieces, no material counts, no staleness. [`Tokenizer`] is
//! fed one player's [`Observation`]s in order — the start observation, then
//! the observation after every ply (own plies included) — and emits, per
//! observation, only what changed since that player's previous one:
//!
//! * one **square token** `(square, new content)` for every square whose
//!   content changed, in ascending (oriented) square order. Content is one
//!   of [`NUM_CONTENTS`] = 14 classes ([`content`]): fogged, visible-empty,
//!   own P..K, visible enemy P..K. Before the first observation every
//!   square counts as fogged, so the start observation is a full snapshot
//!   (every non-fogged square: 32 tokens from the initial position);
//! * then exactly one **step token** ([`Step`]): the kind (start / after
//!   our own move / after the opponent's move), the ply, whether we are to
//!   move, our move when we just moved (from / to / promotion), our
//!   castling rights, which castlings are legal now, the en-passant square
//!   (only when we may capture e.p.), and the outcome once the game is over.
//!   The start token also says whether we are Black.
//!
//! Nothing else is encoded: what we captured is the content of the target
//! square before our move, what we lost is an own piece turning into
//! something else; both follow from earlier tokens, so they are left to
//! the network. The step token restates the observation's few non-board
//! fields because it is emitted every ply anyway (it marks time and is the
//! decision read-out), so delta-coding them would save no tokens.
//!
//! **Orientation.** Squares are oriented for the observer exactly as in
//! [`fow_core::encode`]: `sq' = sq` for White, `sq ^ 56` for Black (ranks
//! flipped, files kept), so a policy over the 4672 AlphaZero actions
//! (`from_sq' * 73 + plane`) lines up with the token squares. In that frame
//! both colours start from the same picture (king on e1, queen on d1).
//!
//! **Invertibility.** [`Detokenizer`] rebuilds every observation exactly
//! (`==`, which implies [`Observation::same_info`]) from the tokens alone.
//!
//! **Information isolation.** The tokens are a pure function of the
//! player's own observation stream: the tokenizer holds nothing but the
//! previous square contents (tested with the anti-cheat harness in
//! `tests/anticheat.rs`).
//!
//! **Rows.** For NumPy / PyTorch a token is a row of [`TOKEN_FIELDS`] = 8
//! integers ([`Token::to_row`], [`Token::from_row`]; columns in [`field`]):
//!
//! | col | name | square token | step token |
//! |---|---|---|---|
//! | 0 | `type` | 0 | 1 start, 2 after own move, 3 after opponent move |
//! | 1 | `ply` | ply of its observation | ply |
//! | 2 | `square` | oriented square 0..63 | own move: from' (else 64) |
//! | 3 | `content` | 0..13 ([`content`]) | own move: to' (else 64) |
//! | 4 | `promo` | 0 | own move promotion: 0 none, 1 N, 2 B, 3 R, 4 Q |
//! | 5 | `flags` | 0 | bits ([`flag`]): own kingside / queenside right, kingside / queenside castling legal, we are to move, we are Black (start only) |
//! | 6 | `ep` | 0 | 0 none, else 1 + oriented e.p. square |
//! | 7 | `outcome` | 0 | 0 running, 1 we won, 2 we lost, 3 fifty-move, 4 repetition, 5 no legal moves, 6 max plies |
//!
//! [`replay_game`] replays a game from its move list (as 4672 actions in
//! the mover's orientation) and returns both players' token streams plus
//! the per-decision data the training loader needs (legal actions from the
//! mover's observation; the true board as a belief **label** only).

use fow_core::bitboard::{bb, squares_of};
use fow_core::encode::{action_to_move, legal_actions, orient};
use fow_core::{Color, DrawReason, Game, Move, Observation, Outcome, PieceKind, Square};

/// Version of the token format. Bump on any change (checkpoints record it).
pub const TOKEN_FORMAT_VERSION: u32 = 1;
/// Integers per token row ([`Token::to_row`]).
pub const TOKEN_FIELDS: usize = 8;
/// Square content classes ([`content`]).
pub const NUM_CONTENTS: usize = 14;
/// `square` / `content` column of a step token without a move.
pub const NO_SQUARE: u8 = 64;

/// Square content classes.
pub mod content {
    /// Not visible.
    pub const FOG: u8 = 0;
    /// Visible and empty.
    pub const EMPTY: u8 = 1;
    /// Own piece: `OWN + kind` (P..K = 2..7).
    pub const OWN: u8 = 2;
    /// Visible enemy piece: `ENEMY + kind` (P..K = 8..13).
    pub const ENEMY: u8 = 8;
    /// Short names, index = class.
    pub const NAMES: [&str; super::NUM_CONTENTS] = [
        "fog",
        "empty",
        "own_pawn",
        "own_knight",
        "own_bishop",
        "own_rook",
        "own_queen",
        "own_king",
        "enemy_pawn",
        "enemy_knight",
        "enemy_bishop",
        "enemy_rook",
        "enemy_queen",
        "enemy_king",
    ];
}

/// Columns of a token row.
pub mod field {
    pub const TYPE: usize = 0;
    pub const PLY: usize = 1;
    pub const SQUARE: usize = 2;
    pub const CONTENT: usize = 3;
    pub const PROMO: usize = 4;
    pub const FLAGS: usize = 5;
    pub const EP: usize = 6;
    pub const OUTCOME: usize = 7;
    /// Column names, index = column.
    pub const NAMES: [&str; super::TOKEN_FIELDS] = [
        "type", "ply", "square", "content", "promo", "flags", "ep", "outcome",
    ];
}

/// Values of the `type` column.
pub mod token_type {
    pub const SQUARE: i32 = 0;
    pub const START: i32 = 1;
    pub const OWN_MOVE: i32 = 2;
    pub const OPPONENT_MOVE: i32 = 3;
}

/// Bits of the `flags` column of a step token.
pub mod flag {
    pub const OWN_KINGSIDE: i32 = 1;
    pub const OWN_QUEENSIDE: i32 = 2;
    pub const CASTLE_KINGSIDE: i32 = 4;
    pub const CASTLE_QUEENSIDE: i32 = 8;
    pub const TO_MOVE: i32 = 16;
    pub const BLACK: i32 = 32;
    /// Every defined bit.
    pub const ALL: i32 = 63;
}

/// What happened before a step token's observation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StepKind {
    /// The first observation of the stream (a full snapshot).
    Start,
    /// Right after our own move.
    OwnMove,
    /// Right after the opponent's move.
    OpponentMove,
}

/// The outcome from the observer's point of view.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RelOutcome {
    Won,
    Lost,
    Draw(DrawReason),
}

impl RelOutcome {
    pub fn of(o: Outcome, observer: Color) -> RelOutcome {
        match o {
            Outcome::Win { winner } if winner == observer => RelOutcome::Won,
            Outcome::Win { .. } => RelOutcome::Lost,
            Outcome::Draw(r) => RelOutcome::Draw(r),
        }
    }

    pub fn absolute(self, observer: Color) -> Outcome {
        match self {
            RelOutcome::Won => Outcome::Win { winner: observer },
            RelOutcome::Lost => Outcome::Win { winner: !observer },
            RelOutcome::Draw(r) => Outcome::Draw(r),
        }
    }

    /// `outcome` column value (1..=6).
    pub fn code(self) -> i32 {
        match self {
            RelOutcome::Won => 1,
            RelOutcome::Lost => 2,
            RelOutcome::Draw(DrawReason::FiftyMove) => 3,
            RelOutcome::Draw(DrawReason::Repetition) => 4,
            RelOutcome::Draw(DrawReason::NoLegalMoves) => 5,
            RelOutcome::Draw(DrawReason::MaxPlies) => 6,
        }
    }

    pub fn from_code(c: i32) -> Option<RelOutcome> {
        Some(match c {
            1 => RelOutcome::Won,
            2 => RelOutcome::Lost,
            3 => RelOutcome::Draw(DrawReason::FiftyMove),
            4 => RelOutcome::Draw(DrawReason::Repetition),
            5 => RelOutcome::Draw(DrawReason::NoLegalMoves),
            6 => RelOutcome::Draw(DrawReason::MaxPlies),
            _ => return None,
        })
    }
}

/// The per-observation token (see the module docs). Squares are oriented.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Step {
    pub kind: StepKind,
    pub ply: u32,
    /// The observer is to move.
    pub to_move: bool,
    /// The observer is Black (set on the start token only).
    pub black: bool,
    /// Our move, oriented (`Some` iff `kind == OwnMove`).
    pub last_move: Option<Move>,
    pub own_castling: [bool; 2],
    pub castle_legal: [bool; 2],
    /// Oriented e.p. destination (only when we may capture e.p.).
    pub ep: Option<Square>,
    pub outcome: Option<RelOutcome>,
}

/// One token.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Token {
    /// Square `sq` (oriented) now holds `content` ([`content`]); `ply` is
    /// the ply of the observation it belongs to.
    Square {
        ply: u32,
        sq: Square,
        content: u8,
    },
    Step(Step),
}

fn promo_code(p: Option<PieceKind>) -> i32 {
    match p {
        None => 0,
        Some(PieceKind::Knight) => 1,
        Some(PieceKind::Bishop) => 2,
        Some(PieceKind::Rook) => 3,
        Some(PieceKind::Queen) => 4,
        Some(k) => panic!("promotion to {k:?}"),
    }
}

fn promo_of(c: i32) -> Result<Option<PieceKind>, String> {
    Ok(match c {
        0 => None,
        1 => Some(PieceKind::Knight),
        2 => Some(PieceKind::Bishop),
        3 => Some(PieceKind::Rook),
        4 => Some(PieceKind::Queen),
        _ => return Err(format!("bad promotion code {c}")),
    })
}

fn square_of(v: i32, what: &str) -> Result<Square, String> {
    if (0..64).contains(&v) {
        Ok(v as Square)
    } else {
        Err(format!("bad {what} square {v}"))
    }
}

impl Token {
    /// Whether this is a step token.
    pub fn is_step(&self) -> bool {
        matches!(self, Token::Step(_))
    }

    /// The ply of the observation this token belongs to.
    pub fn ply(&self) -> u32 {
        match self {
            Token::Square { ply, .. } => *ply,
            Token::Step(s) => s.ply,
        }
    }

    /// The row form (module docs).
    pub fn to_row(&self) -> [i32; TOKEN_FIELDS] {
        match *self {
            Token::Square { ply, sq, content } => [
                token_type::SQUARE,
                ply as i32,
                sq as i32,
                content as i32,
                0,
                0,
                0,
                0,
            ],
            Token::Step(s) => {
                let t = match s.kind {
                    StepKind::Start => token_type::START,
                    StepKind::OwnMove => token_type::OWN_MOVE,
                    StepKind::OpponentMove => token_type::OPPONENT_MOVE,
                };
                let (from, to, promo) = match s.last_move {
                    Some(m) => (m.from as i32, m.to as i32, promo_code(m.promo)),
                    None => (NO_SQUARE as i32, NO_SQUARE as i32, 0),
                };
                let mut flags = 0;
                for (on, bit) in [
                    (s.own_castling[0], flag::OWN_KINGSIDE),
                    (s.own_castling[1], flag::OWN_QUEENSIDE),
                    (s.castle_legal[0], flag::CASTLE_KINGSIDE),
                    (s.castle_legal[1], flag::CASTLE_QUEENSIDE),
                    (s.to_move, flag::TO_MOVE),
                    (s.black, flag::BLACK),
                ] {
                    if on {
                        flags |= bit;
                    }
                }
                [
                    t,
                    s.ply as i32,
                    from,
                    to,
                    promo,
                    flags,
                    s.ep.map_or(0, |e| 1 + e as i32),
                    s.outcome.map_or(0, RelOutcome::code),
                ]
            }
        }
    }

    /// Parses a row (validates every column).
    pub fn from_row(r: &[i32]) -> Result<Token, String> {
        if r.len() != TOKEN_FIELDS {
            return Err(format!(
                "token rows have {TOKEN_FIELDS} fields, got {}",
                r.len()
            ));
        }
        if r[field::PLY] < 0 {
            return Err(format!("negative ply {}", r[field::PLY]));
        }
        let ply = r[field::PLY] as u32;
        let kind = match r[field::TYPE] {
            token_type::SQUARE => {
                let sq = square_of(r[field::SQUARE], "token")?;
                let c = r[field::CONTENT];
                if !(0..NUM_CONTENTS as i32).contains(&c) {
                    return Err(format!("bad square content {c}"));
                }
                if r[4..].iter().any(|&x| x != 0) {
                    return Err("square token with step fields set".into());
                }
                return Ok(Token::Square {
                    ply,
                    sq,
                    content: c as u8,
                });
            }
            token_type::START => StepKind::Start,
            token_type::OWN_MOVE => StepKind::OwnMove,
            token_type::OPPONENT_MOVE => StepKind::OpponentMove,
            t => return Err(format!("bad token type {t}")),
        };
        let last_move = if kind == StepKind::OwnMove {
            Some(Move {
                from: square_of(r[field::SQUARE], "move origin")?,
                to: square_of(r[field::CONTENT], "move destination")?,
                promo: promo_of(r[field::PROMO])?,
            })
        } else {
            if r[field::SQUARE] != NO_SQUARE as i32
                || r[field::CONTENT] != NO_SQUARE as i32
                || r[field::PROMO] != 0
            {
                return Err("move fields set on a step token without our move".into());
            }
            None
        };
        let f = r[field::FLAGS];
        if f & !flag::ALL != 0 || (f & flag::BLACK != 0 && kind != StepKind::Start) {
            return Err(format!("bad flags {f}"));
        }
        let ep = match r[field::EP] {
            0 => None,
            e => Some(square_of(e - 1, "e.p.")?),
        };
        let outcome = match r[field::OUTCOME] {
            0 => None,
            c => Some(RelOutcome::from_code(c).ok_or_else(|| format!("bad outcome code {c}"))?),
        };
        Ok(Token::Step(Step {
            kind,
            ply,
            to_move: f & flag::TO_MOVE != 0,
            black: f & flag::BLACK != 0,
            last_move,
            own_castling: [f & flag::OWN_KINGSIDE != 0, f & flag::OWN_QUEENSIDE != 0],
            castle_legal: [
                f & flag::CASTLE_KINGSIDE != 0,
                f & flag::CASTLE_QUEENSIDE != 0,
            ],
            ep,
            outcome,
        }))
    }
}

/// Oriented square contents of an observation.
pub fn square_contents(obs: &Observation) -> [u8; 64] {
    let c = obs.observer;
    let mut out = [content::FOG; 64];
    for sq in squares_of(obs.visible) {
        out[orient(sq, c) as usize] = content::EMPTY;
    }
    for k in 0..6 {
        for sq in squares_of(obs.own[k]) {
            out[orient(sq, c) as usize] = content::OWN + k as u8;
        }
        for sq in squares_of(obs.enemy_visible[k]) {
            out[orient(sq, c) as usize] = content::ENEMY + k as u8;
        }
    }
    out
}

fn orient_move(m: Move, c: Color) -> Move {
    Move {
        from: orient(m.from, c),
        to: orient(m.to, c),
        promo: m.promo,
    }
}

/// Stateful per-player tokenizer (module docs). Holds only the square
/// contents of the previous observation.
#[derive(Clone, Debug)]
pub struct Tokenizer {
    color: Color,
    board: [u8; 64],
    started: bool,
    observations: usize,
}

impl Tokenizer {
    pub fn new(color: Color) -> Tokenizer {
        Tokenizer {
            color,
            board: [content::FOG; 64],
            started: false,
            observations: 0,
        }
    }

    /// Forgets everything; a new stream for `color`.
    pub fn reset(&mut self, color: Color) {
        *self = Tokenizer::new(color);
    }

    pub fn color(&self) -> Color {
        self.color
    }

    /// Observations processed since the last reset.
    pub fn observations(&self) -> usize {
        self.observations
    }

    /// Oriented square contents after the latest observation (all fogged
    /// before the first).
    pub fn board(&self) -> &[u8; 64] {
        &self.board
    }

    /// Appends the tokens of the next observation (this player's own) to
    /// `out` and returns how many were appended. Panics on another
    /// player's observation.
    pub fn observe(&mut self, obs: &Observation, out: &mut Vec<Token>) -> usize {
        assert_eq!(
            obs.observer, self.color,
            "Tokenizer for {:?} given {:?}'s observation",
            self.color, obs.observer
        );
        let c = self.color;
        let n0 = out.len();
        let now = square_contents(obs);
        for (sq, (&new, &old)) in now.iter().zip(self.board.iter()).enumerate() {
            if new != old {
                out.push(Token::Square {
                    ply: obs.ply,
                    sq: sq as Square,
                    content: new,
                });
            }
        }
        self.board = now;
        let kind = if !self.started {
            StepKind::Start
        } else if obs.last_own_move.is_some() {
            StepKind::OwnMove
        } else {
            StepKind::OpponentMove
        };
        out.push(Token::Step(Step {
            kind,
            ply: obs.ply,
            to_move: obs.side_to_move == c,
            black: kind == StepKind::Start && c == Color::Black,
            last_move: if kind == StepKind::OwnMove {
                obs.last_own_move.map(|m| orient_move(m, c))
            } else {
                None
            },
            own_castling: obs.own_castling,
            castle_legal: obs.castle_legal,
            ep: obs.ep_square.map(|s| orient(s, c)),
            outcome: obs.outcome.map(|o| RelOutcome::of(o, c)),
        }));
        self.started = true;
        self.observations += 1;
        out.len() - n0
    }

    /// The tokens of the next observation as a new vector.
    pub fn tokens(&mut self, obs: &Observation) -> Vec<Token> {
        let mut v = Vec::new();
        self.observe(obs, &mut v);
        v
    }
}

/// Rebuilds observations from a token stream (the inverse of
/// [`Tokenizer`]).
#[derive(Clone, Debug)]
pub struct Detokenizer {
    color: Option<Color>,
    board: [u8; 64],
    started: bool,
}

impl Detokenizer {
    /// `color`: the observer, if known; otherwise the start token says.
    pub fn new(color: Option<Color>) -> Detokenizer {
        Detokenizer {
            color,
            board: [content::FOG; 64],
            started: false,
        }
    }

    pub fn color(&self) -> Option<Color> {
        self.color
    }

    /// Feeds one token; returns the observation completed by a step token.
    pub fn push(&mut self, t: &Token) -> Result<Option<Observation>, String> {
        match *t {
            Token::Square { sq, content, .. } => {
                if sq >= 64 || content as usize >= NUM_CONTENTS {
                    return Err(format!("bad square token {t:?}"));
                }
                self.board[sq as usize] = content;
                Ok(None)
            }
            Token::Step(s) => {
                match (s.kind, self.started) {
                    (StepKind::Start, false) => {
                        let c = if s.black { Color::Black } else { Color::White };
                        if self.color.is_some_and(|k| k != c) {
                            return Err("start token of the other colour".into());
                        }
                        self.color = Some(c);
                    }
                    (StepKind::Start, true) => return Err("second start token".into()),
                    (_, false) => return Err("stream does not begin with a start token".into()),
                    _ => {}
                }
                self.started = true;
                let c = self.color.expect("set by the start token");
                let mut obs = Observation {
                    observer: c,
                    side_to_move: if s.to_move { c } else { !c },
                    ply: s.ply,
                    visible: 0,
                    own: [0; 6],
                    enemy_visible: [0; 6],
                    own_castling: s.own_castling,
                    castle_legal: s.castle_legal,
                    ep_square: s.ep.map(|e| orient(e, c)),
                    last_own_move: s.last_move.map(|m| orient_move(m, c)),
                    outcome: s.outcome.map(|o| o.absolute(c)),
                };
                for (osq, &k) in self.board.iter().enumerate() {
                    let b = bb(orient(osq as Square, c));
                    if k != content::FOG {
                        obs.visible |= b;
                    }
                    if (content::OWN..content::ENEMY).contains(&k) {
                        obs.own[(k - content::OWN) as usize] |= b;
                    } else if k >= content::ENEMY {
                        obs.enemy_visible[(k - content::ENEMY) as usize] |= b;
                    }
                }
                Ok(Some(obs))
            }
        }
    }
}

/// Every observation of a token stream (one per step token).
pub fn decode(tokens: &[Token], color: Option<Color>) -> Result<Vec<Observation>, String> {
    let mut d = Detokenizer::new(color);
    let mut out = Vec::new();
    for t in tokens {
        if let Some(o) = d.push(t)? {
            out.push(o);
        }
    }
    Ok(out)
}

/// Rows ([`Token::to_row`]) of a token slice, flattened.
pub fn to_rows(tokens: &[Token], out: &mut Vec<i32>) {
    for t in tokens {
        out.extend_from_slice(&t.to_row());
    }
}

/// Tokens of flattened rows.
pub fn from_rows(rows: &[i32]) -> Result<Vec<Token>, String> {
    if !rows.len().is_multiple_of(TOKEN_FIELDS) {
        return Err(format!(
            "row data length {} is not a multiple of {TOKEN_FIELDS}",
            rows.len()
        ));
    }
    rows.chunks_exact(TOKEN_FIELDS)
        .map(Token::from_row)
        .collect()
}

/// One game replayed from its move list ([`replay_game`]).
#[derive(Clone, Debug, Default)]
pub struct ReplayedGame {
    /// Token stream of each colour (`[White, Black]`).
    pub tokens: [Vec<Token>; 2],
    /// `steps[c][i]`: index in `tokens[c]` of the step token of `c`'s
    /// observation after `i` plies (`plies + 1` entries).
    pub steps: [Vec<u32>; 2],
    /// The moves (absolute squares).
    pub moves: Vec<Move>,
    pub outcome: Option<Outcome>,
    // ---- per ply `i`: the decision of the side to move after `i` plies ----
    /// The mover.
    pub mover: Vec<Color>,
    /// Sorted legal actions of the mover (from its observation alone).
    pub legal_offsets: Vec<u32>,
    pub legal_actions: Vec<u16>,
    /// TRUE board in the mover's orientation, 64 per ply: 0 empty or own,
    /// 1..6 enemy P..K. A training LABEL, never an input.
    pub hidden_label: Vec<u8>,
    /// Bit `sq'` set iff square `sq'` (mover orientation) is not visible.
    pub hidden_mask: Vec<u64>,
}

/// Replays a game from the standard initial position (`max_plies` as in
/// [`Game::with_max_plies`]); `actions[i]` is ply `i`'s move as an action
/// in the mover's orientation. Fails on an illegal action, or on actions
/// left over after the game ended.
pub fn replay_game(actions: &[u16], max_plies: Option<u32>) -> Result<ReplayedGame, String> {
    let mut game = Game::new();
    if let Some(n) = max_plies {
        game = game.with_max_plies(n);
    }
    let mut r = ReplayedGame {
        legal_offsets: vec![0],
        ..ReplayedGame::default()
    };
    let mut tok = [Tokenizer::new(Color::White), Tokenizer::new(Color::Black)];
    let feed = |game: &Game, tok: &mut [Tokenizer; 2], r: &mut ReplayedGame| {
        for c in Color::ALL {
            let o = game.observation(c);
            tok[c.index()].observe(&o, &mut r.tokens[c.index()]);
            r.steps[c.index()].push(r.tokens[c.index()].len() as u32 - 1);
        }
    };
    feed(&game, &mut tok, &mut r);
    for (i, &a) in actions.iter().enumerate() {
        if game.is_over() {
            return Err(format!(
                "{} actions after the game ended at ply {i}",
                actions.len() - i
            ));
        }
        let mover = game.side_to_move();
        let o = game.observation(mover);
        let legal = legal_actions(&o);
        if legal.binary_search(&(a as usize)).is_err() {
            return Err(format!("ply {i}: action {a} is not legal"));
        }
        let m = action_to_move(a as usize, &o).ok_or_else(|| format!("ply {i}: bad action {a}"))?;
        r.mover.push(mover);
        r.legal_actions.extend(legal.iter().map(|&x| x as u16));
        r.legal_offsets.push(r.legal_actions.len() as u32);
        let mut label = [0u8; 64];
        for sq in 0..64u8 {
            if let Some(p) = game.position().piece_at(sq) {
                if p.color != mover {
                    label[orient(sq, mover) as usize] = 1 + p.kind.index() as u8;
                }
            }
        }
        r.hidden_label.extend_from_slice(&label);
        r.hidden_mask
            .push(squares_of(!o.visible).fold(0u64, |acc, sq| acc | (1u64 << orient(sq, mover))));
        game.push(m).map_err(|e| format!("ply {i}: {e}"))?;
        r.moves.push(m);
        feed(&game, &mut tok, &mut r);
    }
    r.outcome = game.outcome();
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fow_core::encode::move_to_action;
    use fow_core::rng::Rng;
    use fow_engine::{make_agent, Limits};

    /// Both colours' observation streams of a game played by `pick`.
    fn streams(mut game: Game, rng: &mut Rng, max: u32) -> [Vec<Observation>; 2] {
        let mut s = [
            vec![game.observation(Color::White)],
            vec![game.observation(Color::Black)],
        ];
        while !game.is_over() && game.ply() < max {
            let moves = game.legal_moves();
            let m = moves[rng.below(moves.len())];
            game.push(m).unwrap();
            for c in Color::ALL {
                s[c.index()].push(game.observation(c));
            }
        }
        s
    }

    fn roundtrip(stream: &[Observation]) -> Vec<Token> {
        let c = stream[0].observer;
        let mut t = Tokenizer::new(c);
        let mut toks = Vec::new();
        for o in stream {
            let n = t.observe(o, &mut toks);
            assert!(n >= 1);
            assert!(toks.last().unwrap().is_step());
        }
        // Exact reconstruction, with and without the colour given.
        for col in [Some(c), None] {
            let dec = decode(&toks, col).unwrap();
            assert_eq!(dec.len(), stream.len());
            for (a, b) in dec.iter().zip(stream) {
                assert_eq!(a, b);
                assert!(a.same_info(b));
            }
        }
        // Rows round-trip.
        let mut rows = Vec::new();
        to_rows(&toks, &mut rows);
        assert_eq!(from_rows(&rows).unwrap(), toks);
        toks
    }

    const FENS: [&str; 4] = [
        fow_core::START_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/PPP4k/8/8/8/8/4Kppp/8 w - - 0 1",
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    ];

    #[test]
    fn decoding_reconstructs_every_observation() {
        let mut rng = Rng::new(7);
        let mut seen_ep = false;
        let mut seen_promo = false;
        let mut seen_castle = false;
        for i in 0..200 {
            let g = Game::from_fen(FENS[i % FENS.len()])
                .unwrap()
                .with_max_plies(160);
            for s in streams(g, &mut rng, 400) {
                let toks = roundtrip(&s);
                for t in &toks {
                    if let Token::Step(st) = t {
                        seen_ep |= st.ep.is_some();
                        seen_castle |= st.castle_legal.iter().any(|&x| x);
                        seen_promo |= st.last_move.is_some_and(|m| m.promo.is_some());
                    }
                }
            }
        }
        assert!(seen_ep && seen_promo && seen_castle);
    }

    #[test]
    fn engine_games_roundtrip_and_start_snapshot() {
        for (k, spec) in ["guardian", "greedy:temp=1", "scout"].iter().enumerate() {
            let mut a = make_agent(spec).unwrap();
            let mut b = make_agent("greedy:temp=1").unwrap();
            a.new_game(Color::White, k as u64);
            b.new_game(Color::Black, k as u64 + 9);
            let mut game = Game::new().with_max_plies(200);
            let mut s = [
                vec![game.observation(Color::White)],
                vec![game.observation(Color::Black)],
            ];
            a.observe(&s[0][0]);
            b.observe(&s[1][0]);
            while !game.is_over() {
                let m = if game.side_to_move() == Color::White {
                    a.choose_move(&Limits::NONE)
                } else {
                    b.choose_move(&Limits::NONE)
                };
                game.push(m).unwrap();
                for c in Color::ALL {
                    let o = game.observation(c);
                    if c == Color::White {
                        a.observe(&o)
                    } else {
                        b.observe(&o)
                    }
                    s[c.index()].push(o);
                }
            }
            for st in &s {
                let toks = roundtrip(st);
                // Start: the 16 own pieces + 16 visible empty squares, then the step.
                let first_step = toks.iter().position(Token::is_step).unwrap();
                assert_eq!(first_step, 32);
                // The last observation carries the outcome.
                let Token::Step(last) = toks.last().unwrap() else {
                    panic!()
                };
                assert!(last.outcome.is_some());
            }
        }
    }

    #[test]
    fn both_colours_share_the_oriented_start() {
        let g = Game::new();
        let tw = Tokenizer::new(Color::White).tokens(&g.observation(Color::White));
        let tb = Tokenizer::new(Color::Black).tokens(&g.observation(Color::Black));
        assert_eq!(tw.len(), 33);
        assert_eq!(tw[..32], tb[..32]);
        let (Token::Step(sw), Token::Step(sb)) = (tw[32], tb[32]) else {
            panic!()
        };
        assert!(sw.to_move && !sw.black && !sb.to_move && sb.black);
        assert_eq!(sw.kind, StepKind::Start);
        // King on e1 (sq 4) for both.
        assert!(tw.contains(&Token::Square {
            ply: 0,
            sq: 4,
            content: content::OWN + 5
        }));
    }

    #[test]
    fn own_move_token_is_oriented_like_the_action_encoding() {
        let mut g = Game::new();
        let mut t = [Tokenizer::new(Color::White), Tokenizer::new(Color::Black)];
        for c in Color::ALL {
            t[c.index()].tokens(&g.observation(c));
        }
        for uci in ["e2e4", "e7e5"] {
            let m = Move::from_uci(uci).unwrap();
            let mover = g.side_to_move();
            g.push(m).unwrap();
            let toks = t[mover.index()].tokens(&g.observation(mover));
            let Token::Step(s) = toks.last().unwrap() else {
                panic!()
            };
            assert_eq!(s.kind, StepKind::OwnMove);
            let om = s.last_move.unwrap();
            // Both moves are e2e4 in the mover's frame.
            assert_eq!((om.from, om.to), (12, 28));
            assert_eq!(move_to_action(m, mover), om.from as usize * 73 + 1);
            let other = t[(!mover).index()].tokens(&g.observation(!mover));
            let Token::Step(o) = other.last().unwrap() else {
                panic!()
            };
            assert_eq!(o.kind, StepKind::OpponentMove);
            assert!(o.last_move.is_none() && o.to_move);
        }
    }

    #[test]
    fn bad_rows_are_rejected() {
        let good = Token::Square {
            ply: 3,
            sq: 5,
            content: 2,
        }
        .to_row();
        assert!(Token::from_row(&good).is_ok());
        for (col, v) in [(0, 9), (2, 64), (3, 14), (4, 1), (1, -1)] {
            let mut r = good;
            r[col] = v;
            assert!(Token::from_row(&r).is_err(), "{r:?}");
        }
        let g = Game::new();
        let mut t = Tokenizer::new(Color::White);
        let toks = t.tokens(&g.observation(Color::White));
        let step = toks.last().unwrap().to_row();
        for (col, v) in [(5, 64), (6, 65), (7, 7), (2, 3)] {
            let mut r = step;
            r[col] = v;
            assert!(Token::from_row(&r).is_err(), "{r:?}");
        }
        // A stream must start with a start token.
        assert!(decode(&toks[..32], None).unwrap().is_empty());
        let opp = Token::from_row(&[3, 1, 64, 64, 0, 0, 0, 0]).unwrap();
        assert!(decode(&[opp], Some(Color::White)).is_err());
        assert!(decode(&[toks[32], toks[32]], None).is_err());
    }

    #[test]
    fn replay_reproduces_the_game() {
        let mut rng = Rng::new(3);
        for _ in 0..30 {
            let mut g = Game::new().with_max_plies(120);
            let mut actions = Vec::new();
            while !g.is_over() {
                let moves = g.legal_moves();
                let m = moves[rng.below(moves.len())];
                actions.push(move_to_action(m, g.side_to_move()) as u16);
                g.push(m).unwrap();
            }
            let r = replay_game(&actions, Some(120)).unwrap();
            assert_eq!(r.moves, g.moves());
            assert_eq!(r.outcome, g.outcome());
            assert_eq!(r.mover.len(), actions.len());
            assert_eq!(r.hidden_label.len(), 64 * actions.len());
            for c in 0..2 {
                assert_eq!(r.steps[c].len(), actions.len() + 1);
                for &s in &r.steps[c] {
                    assert!(r.tokens[c][s as usize].is_step());
                }
                let obs = decode(&r.tokens[c], None).unwrap();
                assert_eq!(obs.len(), actions.len() + 1);
            }
            for (i, &a) in actions.iter().enumerate() {
                let legal =
                    &r.legal_actions[r.legal_offsets[i] as usize..r.legal_offsets[i + 1] as usize];
                assert!(legal.windows(2).all(|w| w[0] < w[1]));
                assert!(legal.contains(&a));
            }
            assert!(replay_game(&[actions.as_slice(), &[0]].concat(), Some(120)).is_err());
        }
        assert!(replay_game(&[0], None).is_err());
    }
}
