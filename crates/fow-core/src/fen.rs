//! FEN parsing and formatting for [`Position`].
//!
//! Formatting writes the raw en-passant square after *every* double push
//! (python-chess `fen(en_passant="fen")` style). Parsing accepts 4–6 fields
//! (missing clocks default to `0 1`), silently drops castling rights whose
//! king or rook is not on its home square (like python-chess's
//! `clean_castling_rights`), and requires an en-passant square, if given, to
//! be on the third rank of the side that just moved.

use std::fmt;

use crate::castling::{geometry, CastleSide, CastlingRights};
use crate::position::Position;
use crate::types::{make_square, parse_square, rank_of, square_name, Color, Piece, PieceKind};

/// Error returned by [`Position::from_fen`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FenError {
    /// The offending FEN.
    pub fen: String,
    /// Human-readable reason.
    pub reason: String,
}

impl fmt::Display for FenError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid FEN {:?}: {}", self.fen, self.reason)
    }
}

impl std::error::Error for FenError {}

impl Position {
    /// Parses a FEN string.
    pub fn from_fen(fen: &str) -> Result<Position, FenError> {
        let err = |reason: String| FenError {
            fen: fen.to_string(),
            reason,
        };
        let fields: Vec<&str> = fen.split_whitespace().collect();
        if !(4..=6).contains(&fields.len()) {
            return Err(err(format!("expected 4-6 fields, got {}", fields.len())));
        }

        let mut pos = Position::empty();
        let ranks: Vec<&str> = fields[0].split('/').collect();
        if ranks.len() != 8 {
            return Err(err(format!("expected 8 ranks, got {}", ranks.len())));
        }
        for (i, rank_str) in ranks.iter().enumerate() {
            let rank = 7 - i as u8;
            let mut file = 0u8;
            for ch in rank_str.chars() {
                if let Some(d) = ch.to_digit(10) {
                    if !(1..=8).contains(&d) {
                        return Err(err(format!("bad empty-square count {ch:?}")));
                    }
                    file += d as u8;
                } else {
                    let piece = Piece::from_fen_char(ch)
                        .ok_or_else(|| err(format!("bad piece letter {ch:?}")))?;
                    if file >= 8 {
                        return Err(err(format!("rank {} too long", rank + 1)));
                    }
                    pos.put_piece(make_square(file, rank), piece);
                    file += 1;
                }
                if file > 8 {
                    return Err(err(format!("rank {} too long", rank + 1)));
                }
            }
            if file != 8 {
                return Err(err(format!("rank {} has {} files", rank + 1, file)));
            }
        }

        let side = match fields[1] {
            "w" => Color::White,
            "b" => Color::Black,
            s => return Err(err(format!("bad side to move {s:?}"))),
        };

        let mut castling = CastlingRights::NONE;
        if fields[2] != "-" {
            for ch in fields[2].chars() {
                let (c, s) = match ch {
                    'K' => (Color::White, CastleSide::Kingside),
                    'Q' => (Color::White, CastleSide::Queenside),
                    'k' => (Color::Black, CastleSide::Kingside),
                    'q' => (Color::Black, CastleSide::Queenside),
                    _ => return Err(err(format!("bad castling letter {ch:?}"))),
                };
                let g = geometry(c, s);
                let king_ok = pos.piece_at(g.king_from) == Some(Piece::new(c, PieceKind::King));
                let rook_ok = pos.piece_at(g.rook_from) == Some(Piece::new(c, PieceKind::Rook));
                if king_ok && rook_ok {
                    castling.insert(c, s);
                }
            }
        }

        let ep = if fields[3] == "-" {
            None
        } else {
            let sq = parse_square(fields[3])
                .ok_or_else(|| err(format!("bad en-passant square {:?}", fields[3])))?;
            let expected_rank = match side {
                Color::White => 5,
                Color::Black => 2,
            };
            if rank_of(sq) != expected_rank {
                return Err(err(format!(
                    "en-passant square {} on wrong rank",
                    fields[3]
                )));
            }
            Some(sq)
        };

        let parse_num = |idx: usize, default: u32| -> Result<u32, FenError> {
            match fields.get(idx) {
                None => Ok(default),
                Some(s) => s
                    .parse::<u32>()
                    .map_err(|_| err(format!("bad number {s:?}"))),
            }
        };
        let halfmove = parse_num(4, 0)?;
        let fullmove = parse_num(5, 1)?.max(1);

        pos.set_state(side, castling, ep, halfmove, fullmove);
        Ok(pos)
    }

    /// FEN of this position. The e.p. field is the raw e.p. square (set
    /// after every double push).
    pub fn to_fen(&self) -> String {
        let mut s = String::with_capacity(90);
        for rank in (0..8u8).rev() {
            let mut empty = 0;
            for file in 0..8u8 {
                match self.piece_at(make_square(file, rank)) {
                    None => empty += 1,
                    Some(p) => {
                        if empty > 0 {
                            s.push((b'0' + empty) as char);
                            empty = 0;
                        }
                        s.push(p.to_fen_char());
                    }
                }
            }
            if empty > 0 {
                s.push((b'0' + empty) as char);
            }
            if rank > 0 {
                s.push('/');
            }
        }
        s.push(' ');
        s.push(self.side_to_move().to_char());
        s.push(' ');
        s.push_str(&self.castling_rights().to_fen_field());
        s.push(' ');
        match self.ep_square() {
            Some(sq) => s.push_str(&square_name(sq)),
            None => s.push('-'),
        }
        s.push_str(&format!(
            " {} {}",
            self.halfmove_clock(),
            self.fullmove_number()
        ));
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::position::START_FEN;

    #[test]
    fn round_trips() {
        for fen in [
            START_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
            "8/8/8/8/8/8/8/8 w - - 0 1",
            "4k3/8/8/8/8/8/8/4K2R b K - 99 120",
        ] {
            assert_eq!(Position::from_fen(fen).unwrap().to_fen(), fen);
        }
    }

    #[test]
    fn defaults_and_cleaning() {
        let p = Position::from_fen("4k3/8/8/8/8/8/8/4K3 w KQkq -").unwrap();
        assert_eq!(p.to_fen(), "4k3/8/8/8/8/8/8/4K3 w - - 0 1");
        let p = Position::from_fen("r3k3/8/8/8/8/8/8/4K2R w KQkq - 3 7").unwrap();
        assert_eq!(p.castling_rights().to_fen_field(), "Kq");
    }

    #[test]
    fn errors() {
        for bad in [
            "",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP w KQkq - 0 1",
            "rnbqkbnr/pppppppp/9/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rnbqkbnr/pppppppp/7/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rnbqkbnr/ppppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rnbqkbnx/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR x KQkq - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkX - 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq e3 0 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - x 1",
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 extra",
        ] {
            assert!(Position::from_fen(bad).is_err(), "{bad}");
        }
    }
}
