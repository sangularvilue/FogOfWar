//! Text boards for `fow-arena play`.

use fow_core::{make_square, Observation, Position, Square};

/// Eight rank lines (rank 8 first) plus a file-letter footer.
pub fn board_rows(cell: impl Fn(Square) -> char) -> Vec<String> {
    let mut rows = Vec::with_capacity(9);
    for rank in (0..8u8).rev() {
        let mut s = format!("{} ", rank + 1);
        for file in 0..8u8 {
            s.push(cell(make_square(file, rank)));
            if file < 7 {
                s.push(' ');
            }
        }
        rows.push(s);
    }
    rows.push("  a b c d e f g h".to_string());
    rows
}

/// The true board (FEN letters, `.` empty).
pub fn true_board(pos: &Position) -> Vec<String> {
    board_rows(|sq| pos.piece_at(sq).map_or('.', |p| p.to_fen_char()))
}

/// A player's view: own and visible enemy pieces, `.` visible empty, `?` fog.
pub fn foggy_view(obs: &Observation) -> Vec<String> {
    board_rows(|sq| {
        if obs.visible & (1u64 << sq) == 0 {
            '?'
        } else {
            obs.known_piece_at(sq).map_or('.', |p| p.to_fen_char())
        }
    })
}

/// Places titled blocks of lines next to each other.
pub fn side_by_side(blocks: &[(String, Vec<String>)], gap: usize) -> String {
    let width = |b: &(String, Vec<String>)| {
        b.1.iter()
            .map(|l| l.chars().count())
            .chain(std::iter::once(b.0.chars().count()))
            .max()
            .unwrap_or(0)
    };
    let widths: Vec<usize> = blocks.iter().map(width).collect();
    let height = blocks.iter().map(|b| b.1.len()).max().unwrap_or(0);
    let mut out = String::new();
    let pad = |s: &str, w: usize| format!("{s:<w$}");
    let line: Vec<String> = blocks
        .iter()
        .zip(&widths)
        .map(|(b, &w)| pad(&b.0, w))
        .collect();
    out.push_str(line.join(&" ".repeat(gap)).trim_end());
    out.push('\n');
    for i in 0..height {
        let line: Vec<String> = blocks
            .iter()
            .zip(&widths)
            .map(|(b, &w)| pad(b.1.get(i).map_or("", |s| s.as_str()), w))
            .collect();
        out.push_str(line.join(&" ".repeat(gap)).trim_end());
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use fow_core::Color;

    #[test]
    fn start_views() {
        let p = Position::startpos();
        let t = true_board(&p);
        assert_eq!(t[0], "8 r n b q k b n r");
        assert_eq!(t[7], "1 R N B Q K B N R");
        let w = foggy_view(&p.observation(Color::White));
        assert_eq!(w[0], "8 ? ? ? ? ? ? ? ?");
        assert_eq!(w[4], "4 . . . . . . . .");
        let s = side_by_side(&[("A".into(), t), ("B".into(), w)], 3);
        assert!(s.lines().nth(1).unwrap().contains("r n b q k b n r   8 ? ?"));
    }
}
