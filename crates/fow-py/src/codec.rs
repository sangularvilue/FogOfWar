//! Compact, versioned byte encoding of [`Observation`] and [`Outcome`]
//! (used for pickling, so observations can cross process boundaries, and
//! handy for storing datasets).
//!
//! Layout (version 1, [`OBS_BYTES_LEN`] = 115 bytes, integers little-endian):
//!
//! | offset | size | field |
//! |---|---|---|
//! | 0 | 1 | version (= 1) |
//! | 1 | 1 | flags: bit0 observer is Black, bit1 side to move is Black, bit2/3 own castling K/Q, bit4/5 castling legal K/Q |
//! | 2 | 4 | ply (u32) |
//! | 6 | 8 | visible (u64) |
//! | 14 | 48 | own pieces, 6 × u64 (P,N,B,R,Q,K) |
//! | 62 | 48 | visible enemy pieces, 6 × u64 |
//! | 110 | 1 | e.p. square, 0xFF = none |
//! | 111 | 3 | last own move: from, to, promotion kind (0xFF = none); from = 0xFF ⇒ no move |
//! | 114 | 1 | outcome code (see [`outcome_code`]) |

use std::fmt;

use fow_core::{Color, DrawReason, Move, Observation, Outcome, PieceKind};

/// Current encoding version.
pub const OBS_BYTES_VERSION: u8 = 1;
/// Length of an encoded observation.
pub const OBS_BYTES_LEN: usize = 115;

const NONE: u8 = 0xFF;

/// Decoding failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodecError(pub String);

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid observation bytes: {}", self.0)
    }
}

impl std::error::Error for CodecError {}

fn err<T>(msg: impl Into<String>) -> Result<T, CodecError> {
    Err(CodecError(msg.into()))
}

/// `0` = none, `1`/`2` = White/Black won, `3..=6` = draw by fifty-move,
/// repetition, no legal moves, max plies.
pub fn outcome_code(o: Option<Outcome>) -> u8 {
    match o {
        None => 0,
        Some(Outcome::Win {
            winner: Color::White,
        }) => 1,
        Some(Outcome::Win {
            winner: Color::Black,
        }) => 2,
        Some(Outcome::Draw(DrawReason::FiftyMove)) => 3,
        Some(Outcome::Draw(DrawReason::Repetition)) => 4,
        Some(Outcome::Draw(DrawReason::NoLegalMoves)) => 5,
        Some(Outcome::Draw(DrawReason::MaxPlies)) => 6,
    }
}

/// Inverse of [`outcome_code`].
pub fn outcome_from_code(code: u8) -> Result<Option<Outcome>, CodecError> {
    Ok(match code {
        0 => None,
        1 => Some(Outcome::Win {
            winner: Color::White,
        }),
        2 => Some(Outcome::Win {
            winner: Color::Black,
        }),
        3 => Some(Outcome::Draw(DrawReason::FiftyMove)),
        4 => Some(Outcome::Draw(DrawReason::Repetition)),
        5 => Some(Outcome::Draw(DrawReason::NoLegalMoves)),
        6 => Some(Outcome::Draw(DrawReason::MaxPlies)),
        _ => return err(format!("bad outcome code {code}")),
    })
}

fn put_u64(out: &mut [u8], at: usize, v: u64) {
    out[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

fn get_u64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().expect("8 bytes"))
}

/// Encodes `obs` into [`OBS_BYTES_LEN`] bytes.
pub fn encode_observation(obs: &Observation) -> [u8; OBS_BYTES_LEN] {
    let mut out = [0u8; OBS_BYTES_LEN];
    out[0] = OBS_BYTES_VERSION;
    let mut flags = 0u8;
    flags |= (obs.observer == Color::Black) as u8;
    flags |= ((obs.side_to_move == Color::Black) as u8) << 1;
    flags |= (obs.own_castling[0] as u8) << 2;
    flags |= (obs.own_castling[1] as u8) << 3;
    flags |= (obs.castle_legal[0] as u8) << 4;
    flags |= (obs.castle_legal[1] as u8) << 5;
    out[1] = flags;
    out[2..6].copy_from_slice(&obs.ply.to_le_bytes());
    put_u64(&mut out, 6, obs.visible);
    for k in 0..6 {
        put_u64(&mut out, 14 + 8 * k, obs.own[k]);
        put_u64(&mut out, 62 + 8 * k, obs.enemy_visible[k]);
    }
    out[110] = obs.ep_square.unwrap_or(NONE);
    match obs.last_own_move {
        Some(m) => {
            out[111] = m.from;
            out[112] = m.to;
            out[113] = m.promo.map_or(NONE, |k| k.index() as u8);
        }
        None => out[111..114].fill(NONE),
    }
    out[114] = outcome_code(obs.outcome);
    out
}

fn square_or_none(v: u8, what: &str) -> Result<Option<u8>, CodecError> {
    match v {
        NONE => Ok(None),
        0..=63 => Ok(Some(v)),
        _ => err(format!("bad {what} square {v}")),
    }
}

/// Decodes bytes produced by [`encode_observation`]. Rejects malformed input
/// (wrong length/version, out-of-range squares, overlapping piece sets, …).
pub fn decode_observation(b: &[u8]) -> Result<Observation, CodecError> {
    if b.len() != OBS_BYTES_LEN {
        return err(format!("expected {OBS_BYTES_LEN} bytes, got {}", b.len()));
    }
    if b[0] != OBS_BYTES_VERSION {
        return err(format!("unsupported version {}", b[0]));
    }
    let flags = b[1];
    if flags & 0xC0 != 0 {
        return err("unknown flag bits");
    }
    let color = |bit: u8| {
        if flags & bit != 0 {
            Color::Black
        } else {
            Color::White
        }
    };
    let mut own = [0u64; 6];
    let mut enemy_visible = [0u64; 6];
    for k in 0..6 {
        own[k] = get_u64(b, 14 + 8 * k);
        enemy_visible[k] = get_u64(b, 62 + 8 * k);
    }
    let visible = get_u64(b, 6);
    let mut seen = 0u64;
    for &bb in own.iter().chain(enemy_visible.iter()) {
        if seen & bb != 0 {
            return err("overlapping piece bitboards");
        }
        seen |= bb;
    }
    let own_occ = own.iter().fold(0, |a, &x| a | x);
    let enemy_occ = enemy_visible.iter().fold(0, |a, &x| a | x);
    if (own_occ | enemy_occ) & !visible != 0 {
        return err("pieces outside the visible set");
    }
    let ep_square = square_or_none(b[110], "e.p.")?;
    let last_own_move = match square_or_none(b[111], "move origin")? {
        None => {
            if b[112] != NONE || b[113] != NONE {
                return err("bad empty move");
            }
            None
        }
        Some(from) => {
            let to = square_or_none(b[112], "move destination")?
                .ok_or_else(|| CodecError("move without destination".into()))?;
            let promo = match b[113] {
                NONE => None,
                1..=4 => Some(PieceKind::from_index(b[113] as usize)),
                v => return err(format!("bad promotion kind {v}")),
            };
            Some(Move { from, to, promo })
        }
    };
    Ok(Observation {
        observer: color(1),
        side_to_move: color(2),
        ply: u32::from_le_bytes(b[2..6].try_into().expect("4 bytes")),
        visible,
        own,
        enemy_visible,
        own_castling: [flags & 4 != 0, flags & 8 != 0],
        castle_legal: [flags & 16 != 0, flags & 32 != 0],
        ep_square,
        last_own_move,
        outcome: outcome_from_code(b[114])?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use fow_core::rng::Rng;
    use fow_core::{Game, START_FEN};

    #[test]
    fn roundtrip_random_games() {
        let mut rng = Rng::new(7);
        let fens = [
            START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/PPP4k/8/8/8/8/4Kppp/8 w - - 0 1",
        ];
        let mut n = 0;
        for fen in fens {
            for _ in 0..30 {
                let mut g = Game::from_fen(fen).unwrap().with_max_plies(200);
                loop {
                    for c in Color::ALL {
                        let obs = g.observation(c);
                        let bytes = encode_observation(&obs);
                        assert_eq!(decode_observation(&bytes).unwrap(), obs);
                        n += 1;
                    }
                    let moves = g.legal_moves();
                    if moves.is_empty() {
                        break;
                    }
                    g.push(moves[rng.below(moves.len())]).unwrap();
                }
                assert!(g.outcome().is_some());
            }
        }
        assert!(n > 1000);
    }

    #[test]
    fn outcome_codes_roundtrip() {
        for code in 0..=6 {
            assert_eq!(outcome_code(outcome_from_code(code).unwrap()), code);
        }
        assert!(outcome_from_code(7).is_err());
    }

    #[test]
    fn rejects_malformed() {
        let obs = Game::new().observation(Color::White);
        let good = encode_observation(&obs);
        assert!(decode_observation(&good[..100]).is_err());
        let mut bad = good;
        bad[0] = 9;
        assert!(decode_observation(&bad).is_err());
        let mut bad = good;
        bad[110] = 64;
        assert!(decode_observation(&bad).is_err());
        let mut bad = good;
        bad[111] = 12; // origin without destination
        assert!(decode_observation(&bad).is_err());
        let mut bad = good;
        bad[14 + 8] |= 1; // knight on a1 overlapping the rook
        assert!(decode_observation(&bad).is_err());
    }
}
