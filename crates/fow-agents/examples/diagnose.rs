//! Where does E5 lose? Referee-side diagnostics of `search` decisions
//! (evaluation only: the referee inspects the agent's belief after the
//! fact; the agent never sees any of this).
//!
//! ```text
//! cargo run --release -p fow-agents --example diagnose -- \
//!     [--search SPEC] [--opponent SPEC] [--games N] [--seed S]
//! ```
//!
//! For every decision of the search agent it records whether the true
//! position is in the belief P (and its rank / log-weight), |P| and the
//! belief status. For every move that leaves our king capturable in the
//! **true** position it classifies the cause:
//!
//! * `belief-lost`   — the true state is not in P;
//! * `avoidable`     — some legal move was safe in **every** state of P
//!   (DESIGN.md §7 "avoidable king loss"): a deliberate risk or a sampling
//!   miss of the search;
//! * `unavoidable`   — every move leaves the king capturable in some state
//!   of P;
//!
//! and splits `avoidable` by the agent's own estimate P_kc(m) of the move
//! it chose (0 = it never saw the danger in its sample).

use std::collections::BTreeMap;

use fow_agents::search::{SearchAgent, SearchConfig};
use fow_agents::{make_agent, Agent};
use fow_belief::eval as beval;
use fow_core::{Color, Game, Move};
use fow_engine::{mix_seed, EngineConfig, Limits};
use rayon::prelude::*;

#[derive(Default, Clone)]
struct Acc {
    games: usize,
    wins: f64,
    decisions: usize,
    contained: usize,
    exact: usize,
    sampled: usize,
    approx: usize,
    len_sum: f64,
    lp_sum: f64,
    lp_n: usize,
    rank0: usize,
    kc_events: usize,
    kc_belief_lost: usize,
    kc_avoidable: usize,
    kc_avoidable_unseen: usize,
    kc_unavoidable: usize,
    chosen_kc_sum: f64,
    lost_by_kc: usize,
    losses: usize,
    by_status: BTreeMap<&'static str, (usize, usize)>,
}

impl Acc {
    fn add(&mut self, o: &Acc) {
        self.games += o.games;
        self.wins += o.wins;
        self.decisions += o.decisions;
        self.contained += o.contained;
        self.exact += o.exact;
        self.sampled += o.sampled;
        self.approx += o.approx;
        self.len_sum += o.len_sum;
        self.lp_sum += o.lp_sum;
        self.lp_n += o.lp_n;
        self.rank0 += o.rank0;
        self.kc_events += o.kc_events;
        self.kc_belief_lost += o.kc_belief_lost;
        self.kc_avoidable += o.kc_avoidable;
        self.kc_avoidable_unseen += o.kc_avoidable_unseen;
        self.kc_unavoidable += o.kc_unavoidable;
        self.chosen_kc_sum += o.chosen_kc_sum;
        self.lost_by_kc += o.lost_by_kc;
        self.losses += o.losses;
        for (k, v) in &o.by_status {
            let e = self.by_status.entry(k).or_default();
            e.0 += v.0;
            e.1 += v.1;
        }
    }
}

fn play(spec: &str, opp: &str, g: usize, seed: u64) -> Acc {
    let s = mix_seed(seed, g as u64);
    let me = if g.is_multiple_of(2) {
        Color::White
    } else {
        Color::Black
    };
    let cfg = SearchConfig::parse(spec).expect("search spec");
    let mut agent = SearchAgent::new(cfg);
    let mut other: Box<dyn Agent> = make_agent(opp).expect("opponent spec");
    agent.new_game(me, mix_seed(s, 1));
    other.new_game(!me, mix_seed(s, 2));
    let mut game = Game::new().with_max_plies(400);
    agent.observe(&game.observation(me));
    other.observe(&game.observation(!me));
    let mut acc = Acc {
        games: 1,
        ..Acc::default()
    };
    let limits = Limits::NONE;
    let mut last_was_kc = false;
    while !game.is_over() {
        let c = game.side_to_move();
        let m: Move = if c == me {
            let truth = game.position().clone();
            let m = agent.choose_move(&limits);
            let b = agent.tracker().belief();
            let st = fow_agents::common::status_str(b.status());
            acc.decisions += 1;
            acc.len_sum += b.len() as f64;
            match b.status() {
                fow_belief::BeliefStatus::Exact => acc.exact += 1,
                fow_belief::BeliefStatus::Sampled => acc.sampled += 1,
                fow_belief::BeliefStatus::Approximate => acc.approx += 1,
            }
            let lp = beval::log_prob(b, &truth);
            let contained = lp.is_some();
            if let Some(l) = lp {
                acc.contained += 1;
                acc.lp_sum += l;
                acc.lp_n += 1;
                if beval::rank(b, &truth) == Some(0) {
                    acc.rank0 += 1;
                }
            }
            let e = acc.by_status.entry(st).or_default();
            e.0 += 1;
            let after = truth.after(m);
            let kc_true = fow_agents::common::king_capturable(&after, me);
            last_was_kc = kc_true;
            if kc_true {
                e.1 += 1;
                acc.kc_events += 1;
                let d = agent.last_decision().cloned().unwrap_or_default();
                let chosen_kc = d
                    .moves
                    .binary_search(&m)
                    .ok()
                    .and_then(|i| d.kc.get(i).copied())
                    .unwrap_or(0.0);
                acc.chosen_kc_sum += chosen_kc;
                if !contained {
                    acc.kc_belief_lost += 1;
                } else {
                    let mut moves = truth.legal_moves().to_vec();
                    moves.sort_unstable();
                    let safe_somewhere = moves.iter().any(|&x| {
                        b.states()
                            .iter()
                            .all(|p| !fow_agents::common::king_capturable(&p.after(x), me))
                    });
                    if safe_somewhere {
                        acc.kc_avoidable += 1;
                        if chosen_kc == 0.0 {
                            acc.kc_avoidable_unseen += 1;
                        }
                    } else {
                        acc.kc_unavoidable += 1;
                    }
                }
            }
            m
        } else {
            other.choose_move(&limits)
        };
        game.push(m).unwrap();
        agent.observe(&game.observation(me));
        other.observe(&game.observation(!me));
        if c != me && game.is_over() && last_was_kc {
            acc.lost_by_kc += 1;
        }
    }
    let sc = game.outcome().unwrap().score_for(me) as f64;
    acc.wins += sc;
    if sc < 0.25 {
        acc.losses += 1;
    }
    acc
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut spec = "search".to_string();
    let mut opp = "bayes".to_string();
    let mut games = 40usize;
    let mut seed = 7u64;
    let mut i = 0;
    while i < args.len() {
        let v = args.get(i + 1).cloned().unwrap_or_default();
        match args[i].as_str() {
            "--search" => spec = v,
            "--opponent" => opp = v,
            "--games" => games = v.parse().unwrap(),
            "--seed" => seed = v.parse().unwrap(),
            a => panic!("unknown argument {a}"),
        }
        i += 2;
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let accs: Vec<Acc> = pool.install(|| {
        (0..games)
            .into_par_iter()
            .map(|g| play(&spec, &opp, g, seed))
            .collect()
    });
    let mut a = Acc::default();
    for x in &accs {
        a.add(x);
    }
    let pc = |x: usize, n: usize| 100.0 * x as f64 / n.max(1) as f64;
    println!("diagnose: {spec} vs {opp}, {games} games (colours alternate), seed {seed}");
    println!(
        "score {:.1}%  losses {}  ... of which right after our king-capturable move {}",
        100.0 * a.wins / a.games as f64,
        a.losses,
        a.lost_by_kc
    );
    println!(
        "decisions {}: belief exact {:.1}% / sampled {:.1}% / approx {:.1}%; mean |P| {:.0}",
        a.decisions,
        pc(a.exact, a.decisions),
        pc(a.sampled, a.decisions),
        pc(a.approx, a.decisions),
        a.len_sum / a.decisions.max(1) as f64
    );
    println!(
        "true state in P {:.1}% of decisions; mean ln w(true) {:.2}; true state is the MAP state {:.1}%",
        pc(a.contained, a.decisions),
        a.lp_sum / a.lp_n.max(1) as f64,
        pc(a.rank0, a.decisions)
    );
    println!(
        "king left capturable (true position): {} = {:.2}% of decisions",
        a.kc_events,
        pc(a.kc_events, a.decisions)
    );
    println!(
        "  belief lost (truth not in P)            {:>4}",
        a.kc_belief_lost
    );
    println!(
        "  avoidable (a move safe in all of P)     {:>4}  (agent's P_kc of chosen move was 0: {})",
        a.kc_avoidable, a.kc_avoidable_unseen
    );
    println!(
        "  unavoidable given P                     {:>4}",
        a.kc_unavoidable
    );
    println!(
        "  mean P_kc estimate of the chosen move   {:.3}",
        a.chosen_kc_sum / a.kc_events.max(1) as f64
    );
    for (k, (n, kc)) in &a.by_status {
        println!(
            "  status {k:<8}: {n:>5} decisions, king left capturable {:.2}%",
            pc(*kc, *n)
        );
    }
}
