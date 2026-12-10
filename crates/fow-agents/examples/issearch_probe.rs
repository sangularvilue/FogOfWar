//! Probe E6 `issearch` decisions in a few games: per decision, the subgame
//! sizes, node counts and times (development tool).
//!
//! ```text
//! cargo run --release -p fow-agents --example issearch_probe -- [SPEC] [OPP] [GAMES] [SEED]
//! ```

use fow_agents::issearch::{IsSearchAgent, IsSearchConfig};
use fow_agents::{make_agent, Agent};
use fow_core::{Color, Game};
use fow_engine::{mix_seed, EngineConfig, Limits};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let spec = args.first().cloned().unwrap_or_else(|| "issearch".into());
    let opp = args.get(1).cloned().unwrap_or_else(|| "search".into());
    let games: usize = args.get(2).map_or(2, |s| s.parse().unwrap());
    let seed: u64 = args.get(3).map_or(1, |s| s.parse().unwrap());
    let mut tot = [0.0f64; 7];
    let mut changed = 0usize;
    let mut n = 0usize;
    for g in 0..games {
        let s = mix_seed(seed, g as u64);
        let me = if g % 2 == 0 {
            Color::White
        } else {
            Color::Black
        };
        let mut a = IsSearchAgent::new(IsSearchConfig::parse(&spec).unwrap());
        let mut b: Box<dyn Agent> = make_agent(&opp).unwrap();
        a.new_game(me, mix_seed(s, 1));
        b.new_game(!me, mix_seed(s, 2));
        let mut game = Game::new().with_max_plies(400);
        a.observe(&game.observation(me));
        b.observe(&game.observation(!me));
        while !game.is_over() {
            let m = if game.side_to_move() == me {
                let m = a.choose_move(&Limits::NONE);
                let d = a.last_decision().unwrap();
                if !d.forced {
                    n += 1;
                    tot[0] += d.belief_secs;
                    tot[1] += d.pimc_secs;
                    tot[2] += d.subgame_secs;
                    tot[3] += d.subgames.len() as f64;
                    tot[4] += d.kc_secs;
                    let sub_nodes: u64 = d.subgames.iter().map(|s| s.nodes).sum();
                    tot[5] += (d.nodes - sub_nodes) as f64;
                    tot[6] += sub_nodes as f64;
                    changed += (d.best != d.pimc_best) as usize;
                    let sg: Vec<String> = d
                        .subgames
                        .iter()
                        .map(|s| {
                            format!(
                                "{}:w{}r{}g{}n{}k pimc={:.3} v={:.3} [{:.3},{:.3}]",
                                d.moves[s.idx],
                                s.worlds,
                                s.replies,
                                s.groups,
                                s.nodes / 1000,
                                s.pimc,
                                s.value,
                                s.lower,
                                s.upper
                            )
                        })
                        .collect();
                    println!(
                        "g{g} ply {:3} {} |P|={:6} moves={:2} pimc {:6.1} ms sub {:6.1} ms  {}",
                        game.ply(),
                        if d.best != d.pimc_best { "CHG" } else { "   " },
                        d.belief_len,
                        d.moves.len(),
                        d.pimc_secs * 1e3,
                        d.subgame_secs * 1e3,
                        sg.join("  ")
                    );
                }
                m
            } else {
                b.choose_move(&Limits::NONE)
            };
            game.push(m).unwrap();
            a.observe(&game.observation(me));
            b.observe(&game.observation(!me));
        }
        println!("game {g}: {:?} (we are {me:?})", game.outcome());
    }
    let nf = n.max(1) as f64;
    println!(
        "{n} decisions ({changed} changed by the subgames): belief {:.1} ms, kc {:.1} ms, \
         pimc {:.1} ms, subgames {:.1} ms ({:.2} per decision); nodes pimc {:.0}k subgames {:.0}k",
        tot[0] * 1e3 / nf,
        tot[4] * 1e3 / nf,
        tot[1] * 1e3 / nf,
        tot[2] * 1e3 / nf,
        tot[3] / nf,
        tot[5] / nf / 1e3,
        tot[6] / nf / 1e3
    );
}
