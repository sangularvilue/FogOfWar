//! CFR+ convergence and table cost of observation-grouped subgames on
//! positions from E5-vs-E5 games (development tool).
//!
//! ```text
//! cargo run --release -p fow-agents --example isgame_cfr -- [GAMES] [GWORLDS] [MARGIN]
//! ```
//!
//! At every 4th decision of White, the subgame of E5's chosen move is
//! built on `GWORLDS` posterior worlds and solved with 8..512 iterations;
//! prints the bound width (upper − lower), the mid value, PIMC on the table
//! and the solve time, averaged over the positions.

use std::time::Instant;

use fow_agents::common::sample_worlds;
use fow_agents::isgame::{world_table, Subgame, TableParams};
use fow_agents::search::{SearchAgent, SearchConfig};
use fow_agents::Agent;
use fow_core::{Color, Game};
use fow_engine::{mix_seed, Limits};
use fow_search::Searcher;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let games: usize = args.first().map_or(2, |s| s.parse().unwrap());
    let gworlds: usize = args.get(1).map_or(32, |s| s.parse().unwrap());
    let margin: i32 = args.get(2).map_or(0, |s| s.parse().unwrap());
    let iters = [8usize, 16, 32, 48, 96, 192, 512];
    let mut width = vec![0.0f64; iters.len()];
    let mut gap = vec![0.0f64; iters.len()];
    let mut secs = vec![0.0f64; iters.len()];
    let (mut n, mut build_secs, mut fixed_gap) = (0usize, 0.0f64, 0.0f64);
    let mut s = Searcher::default();
    for g in 0..games {
        let seed = mix_seed(77, g as u64);
        let mut w = SearchAgent::new(SearchConfig::default());
        let mut b = SearchAgent::new(SearchConfig::default());
        w.new_game(Color::White, mix_seed(seed, 1));
        b.new_game(Color::Black, mix_seed(seed, 2));
        let mut game = Game::new().with_max_plies(200);
        w.observe(&game.observation(Color::White));
        b.observe(&game.observation(Color::Black));
        let mut k = 0;
        while !game.is_over() {
            let m = if game.side_to_move() == Color::White {
                let m = w.choose_move(&Limits::NONE);
                k += 1;
                if k % 4 == 0 && w.tracker().belief().len() > 1 {
                    let belief = w.tracker().belief();
                    let worlds = sample_worlds(belief, gworlds, k as u64);
                    let tp = TableParams {
                        margin,
                        ..TableParams::exact(Color::White)
                    };
                    let t = Instant::now();
                    let tables: Vec<_> = worlds
                        .iter()
                        .map(|&(i, _)| world_table(&mut s, &belief.states()[i], m, &tp, None))
                        .collect();
                    let sg = Subgame::assemble(m, &worlds, tables);
                    build_secs += t.elapsed().as_secs_f64();
                    if sg.counts().0 > 0 {
                        let pimc = sg.pimc();
                        fixed_gap += pimc - sg.fixed_reply();
                        for (j, &it) in iters.iter().enumerate() {
                            let t = Instant::now();
                            let sol = sg.solve(it, 0.0);
                            secs[j] += t.elapsed().as_secs_f64();
                            width[j] += sol.upper - sol.lower;
                            gap[j] += pimc - sol.mid();
                        }
                        n += 1;
                    }
                }
                m
            } else {
                b.choose_move(&Limits::NONE)
            };
            game.push(m).unwrap();
            w.observe(&game.observation(Color::White));
            b.observe(&game.observation(Color::Black));
        }
    }
    let nf = n.max(1) as f64;
    println!(
        "{n} subgames ({gworlds} worlds, margin {margin}): table build {:.1} ms, \
         PIMC - fixed-reply value {:.4}",
        build_secs * 1e3 / nf,
        fixed_gap / nf
    );
    for (j, it) in iters.iter().enumerate() {
        println!(
            "iters {it:>4}: mean width {:.4}  mean PIMC - mid {:.4}  solve {:.2} ms",
            width[j] / nf,
            gap[j] / nf,
            secs[j] * 1e3 / nf
        );
    }
}
