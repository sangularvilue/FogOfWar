# Human Fog of War games

There is no public Fog of War game database. chess.com's Published-Data API
does not serve Fog of War games: a top fog player's monthly archive lists none
of the ~200 fog games the player played that month. The one source we use is a
crawl of chess.com games shipped with the third-party obscuro-chess project
(`fow-crawl-*.json`).

## Converting

```bash
python scripts/convert_chesscom_crawl.py path/to/fow-crawl-*.json     # -> runs/human/chesscom_fow.jsonl
```

The output is **anonymous**: no usernames, game ids or dates. One JSON object
per game: `idx`, `result` (`1-0` / `0-1` / `1/2-1/2`), `termination`
(`king_capture` / `resign` / `timeout` / `draw` / `unknown`), `white_elo`,
`black_elo`, `time_control`, `plies`, `moves` (UCI). A summary with every
rejection reason is written next to it. The games are chess.com data: they stay
in `runs/` (git-ignored) and are not published with this repository.

Each chess.com move string is matched against the referee's legal moves (no
check in Fog of War, so standard SAN parsers would reject moves that leave the
king attacked). Single-letter tokens after the last move are end-of-game
markers: `R` resign, `T` timeout, `D` draw (a `P` before `R` is ignored); `#`
marks a king capture.

## The crawl (August 2026)

| | |
|---|---|
| games kept | 3,154 of 3,156 (2 have no moves) |
| moves | 184,723 (mean 58.6 plies per game) |
| players | the recent games of the top 20 fog players and their opponents, Elo 1,329–2,371 (median 1,976) |
| time controls | 3+2 (62%), 10 min (21%), 1 min (7%), others |
| endings | king capture 1,952, resignation 957, timeout 226, draw 19 |

Every game replays exactly, and every king capture ends the game on the same
move with the same result.

Caveats for training: these are fast games between strong humans, so the moves
include blitz mistakes; for value targets, timeouts say little about the
position and are better dropped or down-weighted. The set is about the size of
one engine dataset (4,200 games): useful for pretraining, for measuring how
often a network or engine plays the human move, and for refitting the opponent
move prior of the engines' belief. That prior is now fitted on these games
together with engine games; it is the `human` component of `prior=adapt`
(crates/fow-agents/README.md, "Opponent model v2").
