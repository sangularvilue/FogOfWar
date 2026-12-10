//! Dumps random FoW games as JSON lines for cross-checking against the
//! independent Python reference implementation (`tools/reference`).
//!
//! ```text
//! cargo run --release -p fow-core --example dump_games -- --games N --seed S --out PATH
//! ```
//!
//! One line per ply:
//!
//! ```text
//! {"game":0,"ply":0,"fen":"<FEN before the move>","stm":"w","legal":["a2a3",...],
//!  "obs":{"w":{"visible":["a1",...],"pieces":{"e2":"P",...},"own_castling":[true,true],
//!              "castle_legal":[false,false],"ep":null},"b":{...}},
//!  "move":"e2e4","outcome":null}
//! ```
//!
//! Lists are sorted lexicographically; `outcome` is the outcome right after
//! the move (`null`, `{"winner":"w"}`, `{"draw":"FiftyMove"}`, …).
//!
//! Each game gets a random move-selection *style* so that captures,
//! castling, en passant, promotions, king captures and every kind of draw
//! occur often: "aggressive" prefers special moves, "uniform" is plain
//! random, "shuffle" undoes its own last move (repetitions) and "quiet"
//! avoids captures and pawn moves (50-move draws). Half of the games start
//! from hand-picked FENs. Games are capped at 400 plies (`max_plies`).

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{self, BufWriter, Write};

use fow_core::bitboard::squares_of;
use fow_core::rng::Rng;
use fow_core::{
    square_name, Color, DrawReason, Game, Move, Observation, Outcome, Piece, PieceKind, Position,
};

const MAX_PLIES: u32 = 400;

/// Hand-picked start positions (castling, en passant, promotion, draws).
const START_FENS: &[&str] = &[
    // Castling.
    "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
    "r3k2r/1b4bq/8/8/8/8/7B/R3K2R w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "rn2k2r/pppq1ppp/3pbn2/2b1p3/2B1P3/2NP1N2/PPPBQPPP/R3K2R w KQkq - 0 1",
    // En passant.
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "4k3/8/8/8/1p1p1p2/8/P1P1P1P1/4K3 w - - 0 1",
    "4k3/p1p1p1p1/8/1P1P1P2/8/8/8/4K3 b - - 0 1",
    "rnbqkbnr/pp1ppppp/8/8/2pPP3/8/PPP2PPP/RNBQKBNR b KQkq d3 0 3",
    // Promotion.
    "8/PPP4k/8/8/8/8/4Kppp/8 w - - 0 1",
    "1r2k3/P1P5/8/8/8/8/1p4p1/R3K2R w KQ - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    // Endgames / draws.
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "4k3/8/8/3r4/8/8/8/R3K3 w - - 88 80",
    "kb6/prp5/PpP5/1P6/8/8/8/7K w - - 0 1",
];

#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Style {
    Aggressive,
    Uniform,
    Shuffle,
    Quiet,
}

fn pick(rng: &mut Rng, moves: &[Move]) -> Option<Move> {
    rng.choose(moves).copied()
}

fn is_castle(p: &Position, m: Move) -> bool {
    p.piece_at(m.from)
        .is_some_and(|pc| pc.kind == PieceKind::King)
        && m.from.abs_diff(m.to) == 2
}

fn is_ep(p: &Position, m: Move) -> bool {
    p.piece_at(m.from)
        .is_some_and(|pc| pc.kind == PieceKind::Pawn)
        && Some(m.to) == p.ep_square()
        && p.piece_at(m.to).is_none()
        && m.from % 8 != m.to % 8
}

/// A double push landing beside an enemy pawn (creates an e.p. chance).
fn offers_ep(p: &Position, m: Move) -> bool {
    if !p
        .piece_at(m.from)
        .is_some_and(|pc| pc.kind == PieceKind::Pawn)
        || m.from.abs_diff(m.to) != 16
    {
        return false;
    }
    let enemy_pawns = p.pieces(!p.side_to_move(), PieceKind::Pawn);
    let f = m.to % 8;
    (f > 0 && enemy_pawns & (1u64 << (m.to - 1)) != 0)
        || (f < 7 && enemy_pawns & (1u64 << (m.to + 1)) != 0)
}

fn choose_move(
    p: &Position,
    legal: &[Move],
    style: Style,
    last_own: Option<Move>,
    rng: &mut Rng,
) -> Move {
    let filter = |f: &dyn Fn(Move) -> bool| -> Vec<Move> {
        legal.iter().copied().filter(|&m| f(m)).collect()
    };
    match style {
        Style::Aggressive => {
            let tiers: [(Vec<Move>, f64); 6] = [
                (filter(&|m| p.captures_king(m)), 0.7),
                (filter(&|m| is_ep(p, m)), 0.9),
                (filter(&|m| m.promo.is_some()), 0.6),
                (filter(&|m| is_castle(p, m)), 0.6),
                (filter(&|m| offers_ep(p, m)), 0.5),
                (filter(&|m| p.is_capture(m)), 0.4),
            ];
            for (moves, prob) in tiers {
                if !moves.is_empty() && rng.chance(prob) {
                    return pick(rng, &moves).unwrap();
                }
            }
        }
        Style::Uniform => {}
        Style::Shuffle => {
            if let Some(last) = last_own {
                let back = Move::new(last.to, last.from);
                if legal.contains(&back) && rng.chance(0.9) {
                    return back;
                }
            }
            let quiet = filter(&|m| !p.is_capture(m));
            if rng.chance(0.8) {
                if let Some(m) = pick(rng, &quiet) {
                    return m;
                }
            }
        }
        Style::Quiet => {
            let quiet = filter(&|m| {
                !p.is_capture(m)
                    && p.piece_at(m.from)
                        .is_some_and(|pc| pc.kind != PieceKind::Pawn)
            });
            if rng.chance(0.97) {
                if let Some(m) = pick(rng, &quiet) {
                    return m;
                }
            }
        }
    }
    pick(rng, legal).expect("game not over, so there is a legal move")
}

fn json_bool(b: bool) -> &'static str {
    if b {
        "true"
    } else {
        "false"
    }
}

fn write_obs(out: &mut String, obs: &Observation) {
    let mut visible: Vec<String> = squares_of(obs.visible).map(square_name).collect();
    visible.sort();
    let mut pieces: BTreeMap<String, char> = BTreeMap::new();
    for k in PieceKind::ALL {
        for s in squares_of(obs.own[k.index()]) {
            pieces.insert(square_name(s), Piece::new(obs.observer, k).to_fen_char());
        }
        for s in squares_of(obs.enemy_visible[k.index()]) {
            pieces.insert(square_name(s), Piece::new(!obs.observer, k).to_fen_char());
        }
    }
    out.push_str("{\"visible\":[");
    for (i, s) in visible.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "\"{s}\"");
    }
    out.push_str("],\"pieces\":{");
    for (i, (s, c)) in pieces.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "\"{s}\":\"{c}\"");
    }
    let _ = write!(
        out,
        "}},\"own_castling\":[{},{}],\"castle_legal\":[{},{}],\"ep\":",
        json_bool(obs.own_castling[0]),
        json_bool(obs.own_castling[1]),
        json_bool(obs.castle_legal[0]),
        json_bool(obs.castle_legal[1]),
    );
    match obs.ep_square {
        Some(s) => {
            let _ = write!(out, "\"{}\"", square_name(s));
        }
        None => out.push_str("null"),
    }
    out.push('}');
}

fn outcome_json(o: Option<Outcome>) -> String {
    match o {
        None => "null".to_string(),
        Some(Outcome::Win { winner }) => format!("{{\"winner\":\"{}\"}}", winner.to_char()),
        Some(Outcome::Draw(r)) => format!("{{\"draw\":\"{r:?}\"}}"),
    }
}

struct Args {
    games: usize,
    seed: u64,
    out: Option<String>,
}

fn parse_args() -> Args {
    let mut args = Args {
        games: 100,
        seed: 0,
        out: None,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    let usage = || -> ! {
        eprintln!("usage: dump_games --games N --seed S --out PATH   (PATH '-' = stdout)");
        std::process::exit(2)
    };
    while i < argv.len() {
        let val = argv.get(i + 1);
        match argv[i].as_str() {
            "--games" => args.games = val.and_then(|v| v.parse().ok()).unwrap_or_else(|| usage()),
            "--seed" => args.seed = val.and_then(|v| v.parse().ok()).unwrap_or_else(|| usage()),
            "--out" => args.out = Some(val.cloned().unwrap_or_else(|| usage())),
            "-h" | "--help" => usage(),
            _ => usage(),
        }
        i += 2;
    }
    args
}

#[derive(Default)]
struct Stats {
    plies: u64,
    castles: u64,
    en_passant: u64,
    promotions: u64,
    captures: u64,
    outcomes: BTreeMap<String, u64>,
    styles: BTreeMap<String, u64>,
}

fn main() -> io::Result<()> {
    let args = parse_args();
    let sink: Box<dyn Write> = match args.out.as_deref() {
        None | Some("-") => Box::new(io::stdout().lock()),
        Some(path) => Box::new(File::create(path)?),
    };
    let mut w = BufWriter::new(sink);
    let mut rng = Rng::new(args.seed);
    let mut stats = Stats::default();
    let mut line = String::with_capacity(8192);

    for game_idx in 0..args.games {
        let fen = if rng.chance(0.5) {
            fow_core::START_FEN
        } else {
            START_FENS[rng.below(START_FENS.len())]
        };
        let style = match rng.below(20) {
            0..=8 => Style::Aggressive,
            9..=12 => Style::Uniform,
            13..=15 => Style::Shuffle,
            _ => Style::Quiet,
        };
        *stats.styles.entry(format!("{style:?}")).or_default() += 1;
        let mut game = Game::from_fen(fen)
            .expect("valid FEN")
            .with_max_plies(MAX_PLIES);
        let mut last_move: [Option<Move>; 2] = [None, None];

        while !game.is_over() {
            let pos = game.position().clone();
            let stm = pos.side_to_move();
            let legal = game.legal_moves();
            let m = choose_move(&pos, &legal, style, last_move[stm.index()], &mut rng);
            last_move[stm.index()] = Some(m);

            let mut legal_uci: Vec<String> = legal.iter().map(Move::to_uci).collect();
            legal_uci.sort();

            line.clear();
            let _ = write!(
                line,
                "{{\"game\":{game_idx},\"ply\":{},\"fen\":\"{}\",\"stm\":\"{}\",\"legal\":[",
                game.ply(),
                pos.to_fen(),
                stm.to_char()
            );
            for (i, u) in legal_uci.iter().enumerate() {
                if i > 0 {
                    line.push(',');
                }
                let _ = write!(line, "\"{u}\"");
            }
            line.push_str("],\"obs\":{\"w\":");
            write_obs(&mut line, &game.observation(Color::White));
            line.push_str(",\"b\":");
            write_obs(&mut line, &game.observation(Color::Black));

            stats.castles += is_castle(&pos, m) as u64;
            stats.en_passant += is_ep(&pos, m) as u64;
            stats.promotions += m.promo.is_some() as u64;
            stats.captures += pos.is_capture(m) as u64;
            stats.plies += 1;

            game.push(m).expect("chosen move is legal");
            let _ = write!(
                line,
                "}},\"move\":\"{}\",\"outcome\":{}}}",
                m.to_uci(),
                outcome_json(game.outcome())
            );
            line.push('\n');
            w.write_all(line.as_bytes())?;
        }
        let key = match game.outcome().expect("game over") {
            Outcome::Win { winner } => format!("Win({winner})"),
            Outcome::Draw(r) => format!("Draw({r:?})"),
        };
        *stats.outcomes.entry(key).or_default() += 1;
    }
    w.flush()?;

    eprintln!(
        "{} games, {} plies: {} captures, {} castlings, {} en passant, {} promotions",
        args.games, stats.plies, stats.captures, stats.castles, stats.en_passant, stats.promotions
    );
    eprintln!("outcomes: {:?}", stats.outcomes);
    eprintln!("styles:   {:?}", stats.styles);
    // Draw reasons that never occurred (useful when choosing N / seed).
    let missing: Vec<&str> = [
        DrawReason::FiftyMove,
        DrawReason::Repetition,
        DrawReason::NoLegalMoves,
        DrawReason::MaxPlies,
    ]
    .iter()
    .filter(|r| !stats.outcomes.contains_key(&format!("Draw({r:?})")))
    .map(|r| match r {
        DrawReason::FiftyMove => "FiftyMove",
        DrawReason::Repetition => "Repetition",
        DrawReason::NoLegalMoves => "NoLegalMoves",
        DrawReason::MaxPlies => "MaxPlies",
    })
    .collect();
    if !missing.is_empty() {
        eprintln!("draw reasons not seen: {missing:?}");
    }
    Ok(())
}
