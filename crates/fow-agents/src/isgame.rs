//! The observation-grouped subgame of one root move (E6 `issearch`).
//!
//! PIMC searches every sampled world as if we would know it at our next
//! decision ("strategy fusion"). This module removes that assumption for
//! our next move. For a root move `a` and posterior worlds w:
//!
//! ```text
//!   chance: world w ~ belief          (opponent knows w, we do not)
//!   us:     a                         -> we observe o1(w, a)
//!   them:   reply r, knowing w        -> we observe o2(w, a, r)
//!   us:     one follow-up b per (o1, o2) group  (we cannot tell its members apart)
//!   leaf:   V(w, a, r, b) = win probability after b, alpha-beta on the
//!           true world (`score_root_moves(after r, 1)`: b + quiescence;
//!           optionally with the danger extensions of the depth-3 PIMC
//!           search; optionally exact only within a margin of the best b,
//!           fail-soft upper bounds below it — see [`TableParams`])
//! ```
//!
//! Worlds where our king is capturable right after `a` are left out (the
//! opponent sees an attacked king and captures it); the caller accounts for
//! them with the exact P_kc over the belief. Grouping is by exact
//! observation equality (the fields [`fow_core::Observation::same_info`]
//! compares); all members of a group have the same legal follow-ups, since
//! legal moves are a function of the observation.
//!
//! Solutions of the table ([`Subgame`]):
//!
//! * [`Subgame::pimc`] — every world on its own: `Σ_w ω_w min_r max_b V`
//!   (what PIMC computes, on the same leaves);
//! * [`Subgame::fixed_reply`] — the opponent plays its PIMC reply in every
//!   world, we best-respond per observation group;
//! * [`Subgame::solve`] — the zero-sum game itself (the opponent best
//!   responds knowing w, we only know the group), approximated by CFR+
//!   with alternating updates; returns the value of our best response to the
//!   opponent's average strategy (an upper bound) and of the opponent's best
//!   response to our average strategy (a lower bound). Optionally the
//!   opponent plays a mixture `(1 − soft)·σ + soft·π_prior` with the
//!   belief's opponent move model.
//!
//! Values are normalised over the safe worlds: `E[V | king safe after a]`.
//! Everything is a deterministic function of the inputs.

use std::collections::BTreeMap;

use fow_belief::MovePrior;
use fow_core::{Color, Move, Position};
use fow_search::Searcher;

use crate::common::{king_capturable, win_prob, World};

/// Our observation of a position as a totally ordered key: the fields
/// [`fow_core::Observation::same_info`] compares.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ObsKey {
    visible: u64,
    own: [u64; 6],
    enemy: [u64; 6],
    flags: u32,
}

impl ObsKey {
    /// `us`'s observation of `pos`.
    pub fn of(pos: &Position, us: Color) -> ObsKey {
        let o = pos.observation(us);
        let flags = o.side_to_move.index() as u32
            | (o.own_castling[0] as u32) << 1
            | (o.own_castling[1] as u32) << 2
            | (o.castle_legal[0] as u32) << 3
            | (o.castle_legal[1] as u32) << 4
            | o.ep_square.map_or(0, |s| s as u32 + 1) << 8;
        ObsKey {
            visible: o.visible,
            own: o.own,
            enemy: o.enemy_visible,
            flags,
        }
    }
}

/// One opponent reply of one world: our observation after it and the value
/// of each of our follow-ups (canonical move order).
#[derive(Clone, Debug)]
pub struct ReplyRow {
    pub reply: Move,
    pub o2: ObsKey,
    /// Our legal follow-ups, sorted (empty: no legal move, one 0.5 value).
    pub moves: Vec<Move>,
    pub vals: Vec<f64>,
    /// Opponent model probability of the reply (0 unless requested).
    pub prior: f64,
}

/// The table of one world (`None` from [`world_table`] if our king is
/// capturable right after the root move).
#[derive(Clone, Debug)]
pub struct WorldTable {
    pub o1: ObsKey,
    pub rows: Vec<ReplyRow>,
    pub nodes: u64,
}

/// How the leaves of a world table are scored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TableParams {
    /// Our colour (the side to move at the root).
    pub us: Color,
    /// Win-probability logistic scale (see [`win_prob`]).
    pub scale: f64,
    /// Danger extensions: follow-ups are searched one ply deeper when their
    /// king is attacked after our move and again when ours is attacked
    /// after their reply (as in the depth-3 PIMC search); otherwise every
    /// follow-up is b + quiescence.
    pub ext: bool,
    /// `> 0` (centipawns): only the follow-ups within `margin` of the best
    /// are scored exactly, the others by fail-soft upper bounds
    /// ([`Searcher::score_root_moves_margin`]), which is much cheaper.
    pub margin: i32,
}

impl TableParams {
    /// Exact b + quiescence leaves, default scale.
    pub fn exact(us: Color) -> TableParams {
        TableParams {
            us,
            scale: 400.0,
            ext: false,
            margin: 0,
        }
    }
}

/// Builds the table of one world: every opponent reply, every follow-up
/// (see [`TableParams`]), plus the opponent model's reply probabilities if
/// `prior` is given. The searcher is cleared first (node counts and bounds
/// are then reproducible).
pub fn world_table(
    s: &mut Searcher,
    pos: &Position,
    a: Move,
    tp: &TableParams,
    prior: Option<&dyn MovePrior>,
) -> Option<WorldTable> {
    let TableParams {
        us,
        scale,
        ext,
        margin,
    } = *tp;
    let p1 = pos.after(a);
    if king_capturable(&p1, us) {
        return None;
    }
    s.clear();
    let them = !us;
    let o1 = ObsKey::of(&p1, us);
    // Danger extensions as in the depth-3 search: +1 if their king is
    // attacked after our move, +1 if ours is attacked after their reply.
    let ext1 = (ext
        && p1
            .king_square(them)
            .is_some_and(|k| p1.attacks_square(us, k))) as u32;
    let replies = p1.legal_moves();
    let mut probs = Vec::new();
    if let Some(p) = prior {
        p.move_probs(&p1, replies.as_slice(), &mut probs);
    }
    let mut rows = Vec::with_capacity(replies.len());
    let mut nodes = 0u64;
    for (k, &r) in replies.iter().enumerate() {
        let p2 = p1.after(r);
        let o2 = ObsKey::of(&p2, us);
        let ext2 = (ext && king_capturable(&p2, us)) as u32;
        let d = 1 + ext1 + ext2;
        let mut sc: Vec<(Move, i32)> = if margin > 0 {
            s.score_root_moves_margin(&p2, d, margin)
                .into_iter()
                .map(|(m, v, _)| (m, v))
                .collect()
        } else {
            s.score_root_moves(&p2, d)
        };
        nodes += s.nodes();
        sc.sort_unstable_by_key(|x| x.0);
        let (moves, vals) = if sc.is_empty() {
            (Vec::new(), vec![0.5])
        } else {
            (
                sc.iter().map(|x| x.0).collect(),
                sc.iter().map(|x| win_prob(x.1, scale)).collect(),
            )
        };
        rows.push(ReplyRow {
            reply: r,
            o2,
            moves,
            vals,
            prior: probs.get(k).copied().unwrap_or(0.0),
        });
    }
    Some(WorldTable { o1, rows, nodes })
}

/// Result of [`Subgame::solve`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Solution {
    /// Value of the opponent's best response to our average strategy.
    pub lower: f64,
    /// Value of our best response to the opponent's average strategy.
    pub upper: f64,
}

impl Solution {
    pub fn mid(&self) -> f64 {
        0.5 * (self.lower + self.upper)
    }
}

/// The assembled subgame of one root move.
#[derive(Clone, Debug)]
pub struct Subgame {
    pub mv: Move,
    /// Σ ω over the sampled worlds, and over the safe ones.
    pub weight: f64,
    pub safe_weight: f64,
    /// Safe worlds: weight and reply range.
    worlds: Vec<(f64, usize, usize)>,
    /// Index of each safe world in the `worlds` slice given to `assemble`.
    world_index: Vec<usize>,
    /// Replies: group, offset into `vals`, prior probability.
    replies: Vec<(u32, u32, f64)>,
    reply_moves: Vec<Move>,
    /// Groups: number of follow-ups, offset into the per-action arrays.
    groups: Vec<(u32, u32)>,
    /// Our follow-ups of every group (canonical order).
    group_moves: Vec<Vec<Move>>,
    actions: usize,
    vals: Vec<f64>,
    pub nodes: u64,
}

impl Subgame {
    /// Assembles the per-world tables (in world order) of move `mv`.
    ///
    /// # Panics
    /// If two members of a group have different follow-up sets (cannot
    /// happen: legal moves are a function of the observation).
    pub fn assemble(mv: Move, worlds: &[World], tables: Vec<Option<WorldTable>>) -> Subgame {
        let mut sg = Subgame {
            mv,
            weight: 0.0,
            safe_weight: 0.0,
            worlds: Vec::new(),
            world_index: Vec::new(),
            replies: Vec::new(),
            reply_moves: Vec::new(),
            groups: Vec::new(),
            group_moves: Vec::new(),
            actions: 0,
            vals: Vec::new(),
            nodes: 0,
        };
        let mut o1_ids: BTreeMap<ObsKey, u32> = BTreeMap::new();
        let mut gids: BTreeMap<(u32, ObsKey), u32> = BTreeMap::new();
        for (wi, (&(_, w), t)) in worlds.iter().zip(tables).enumerate() {
            sg.weight += w;
            let Some(t) = t else { continue };
            sg.safe_weight += w;
            sg.nodes += t.nodes;
            let n1 = o1_ids.len() as u32;
            let o1 = *o1_ids.entry(t.o1).or_insert(n1);
            let start = sg.replies.len();
            for row in t.rows {
                let ng = gids.len() as u32;
                let g = *gids.entry((o1, row.o2)).or_insert(ng);
                if g == ng {
                    sg.groups.push((row.vals.len() as u32, sg.actions as u32));
                    sg.actions += row.vals.len();
                    sg.group_moves.push(row.moves);
                } else {
                    assert_eq!(
                        sg.group_moves[g as usize], row.moves,
                        "group members with different legal moves"
                    );
                }
                sg.replies.push((g, sg.vals.len() as u32, row.prior));
                sg.reply_moves.push(row.reply);
                sg.vals.extend_from_slice(&row.vals);
            }
            sg.worlds.push((w, start, sg.replies.len()));
            sg.world_index.push(wi);
        }
        sg
    }

    /// Observation group of `reply` in world `world` (an index into the
    /// `worlds` slice given to [`Subgame::assemble`]); `None` if that world
    /// is not safe or the reply is not legal there.
    pub fn group_of(&self, world: usize, reply: Move) -> Option<usize> {
        let k = self.world_index.iter().position(|&i| i == world)?;
        let (_, a, b) = self.worlds[k];
        (a..b)
            .find(|&e| self.reply_moves[e] == reply)
            .map(|e| self.replies[e].0 as usize)
    }

    /// Members (world index, reply) of observation group `g`.
    pub fn members(&self, g: usize) -> Vec<(usize, Move)> {
        let mut v = Vec::new();
        for (k, &(_, a, b)) in self.worlds.iter().enumerate() {
            for e in a..b {
                if self.replies[e].0 as usize == g {
                    v.push((self.world_index[k], self.reply_moves[e]));
                }
            }
        }
        v
    }

    /// Our legal follow-ups in group `g` (canonical order).
    pub fn group_moves(&self, g: usize) -> &[Move] {
        &self.group_moves[g]
    }

    /// Number of safe worlds, replies, observation groups.
    pub fn counts(&self) -> (usize, usize, usize) {
        (self.worlds.len(), self.replies.len(), self.groups.len())
    }

    #[inline]
    fn row(&self, e: usize) -> &[f64] {
        let (g, off, _) = self.replies[e];
        let nb = self.groups[g as usize].0 as usize;
        &self.vals[off as usize..off as usize + nb]
    }

    fn norm(&self, x: f64) -> f64 {
        if self.safe_weight > 0.0 {
            x / self.safe_weight
        } else {
            f64::NAN
        }
    }

    /// PIMC on the table: `Σ_w ω_w min_r max_b V / Σ ω`.
    pub fn pimc(&self) -> f64 {
        let mut s = 0.0;
        for &(w, a, b) in &self.worlds {
            let v = (a..b)
                .map(|e| self.row(e).iter().copied().fold(f64::MIN, f64::max))
                .fold(f64::MAX, f64::min);
            s += w * v;
        }
        self.norm(s)
    }

    /// Opponent strategy "the PIMC reply in every world" (first on ties).
    fn pimc_replies(&self) -> Vec<f64> {
        let mut sigma = vec![0.0; self.replies.len()];
        for &(_, a, b) in &self.worlds {
            let mut best = a;
            let mut bv = f64::MAX;
            for e in a..b {
                let v = self.row(e).iter().copied().fold(f64::MIN, f64::max);
                if v < bv {
                    bv = v;
                    best = e;
                }
            }
            if b > a {
                sigma[best] = 1.0;
            }
        }
        sigma
    }

    /// Our counterfactual action values against opponent strategy `sigma`
    /// (per reply, summing to 1 in every world).
    fn our_cfv(&self, sigma: &[f64], cfv: &mut [f64]) {
        cfv.fill(0.0);
        for &(w, a, b) in &self.worlds {
            for (&sg, &(g, off, _)) in sigma[a..b].iter().zip(&self.replies[a..b]) {
                let p = w * sg;
                if p == 0.0 {
                    continue;
                }
                let (nb, goff) = self.groups[g as usize];
                let (nb, goff, off) = (nb as usize, goff as usize, off as usize);
                for (c, &v) in cfv[goff..goff + nb]
                    .iter_mut()
                    .zip(&self.vals[off..off + nb])
                {
                    *c += p * v;
                }
            }
        }
    }

    /// Value of our best response to `sigma`.
    fn best_response_us(&self, sigma: &[f64]) -> f64 {
        let mut cfv = vec![0.0; self.actions];
        self.our_cfv(sigma, &mut cfv);
        let s: f64 = self
            .groups
            .iter()
            .map(|&(nb, off)| {
                cfv[off as usize..(off + nb) as usize]
                    .iter()
                    .copied()
                    .fold(f64::MIN, f64::max)
            })
            .sum();
        self.norm(s)
    }

    /// Value of the reply `e` against our strategy `pi` (per action).
    #[inline]
    fn reply_value(&self, pi: &[f64], e: usize) -> f64 {
        let (g, off, _) = self.replies[e];
        let (nb, goff) = self.groups[g as usize];
        let (nb, goff, off) = (nb as usize, goff as usize, off as usize);
        pi[goff..goff + nb]
            .iter()
            .zip(&self.vals[off..off + nb])
            .map(|(p, v)| p * v)
            .sum()
    }

    /// Value of the opponent's best response to `pi`; with `soft > 0` the
    /// opponent plays `(1 − soft)·BR + soft·prior`.
    fn best_response_opp(&self, pi: &[f64], soft: f64) -> f64 {
        let mut s = 0.0;
        for &(w, a, b) in &self.worlds {
            let mut mn = f64::MAX;
            let mut ex = 0.0;
            for e in a..b {
                let v = self.reply_value(pi, e);
                mn = mn.min(v);
                ex += self.replies[e].2 * v;
            }
            if b > a {
                s += w * ((1.0 - soft) * mn + soft * ex);
            }
        }
        self.norm(s)
    }

    /// Fixed opponent replies (PIMC's), our best response per group.
    pub fn fixed_reply(&self) -> f64 {
        let sigma = self.pimc_replies();
        self.best_response_us(&sigma)
    }

    /// CFR+ (alternating updates, linear averaging) for `iters`
    /// iterations. `soft`: weight of the opponent move model in the
    /// opponent's play (0 = a pure best responder).
    pub fn solve(&self, iters: usize, soft: f64) -> Solution {
        if self.worlds.is_empty() {
            return Solution {
                lower: f64::NAN,
                upper: f64::NAN,
            };
        }
        let soft = soft.clamp(0.0, 1.0);
        let nr = self.replies.len();
        let na = self.actions;
        let mut reg_o = vec![0.0f64; nr];
        let mut reg_u = vec![0.0f64; na];
        let mut avg_o = vec![0.0f64; nr];
        let mut avg_u = vec![0.0f64; na];
        let mut sigma = vec![0.0f64; nr];
        let mut eff = vec![0.0f64; nr];
        let mut pi = vec![0.0f64; na];
        let mut cfv = vec![0.0f64; na];
        let mut rv = vec![0.0f64; nr];
        // Our initial strategy: uniform per group.
        regret_match(&self.groups_ranges(), &reg_u, &mut pi);
        let wranges: Vec<(usize, usize)> = self.worlds.iter().map(|&(_, a, b)| (a, b)).collect();
        for t in 1..=iters.max(1) {
            let tw = t as f64;
            // Opponent update against our current strategy.
            for (e, v) in rv.iter_mut().enumerate() {
                *v = self.reply_value(&pi, e);
            }
            for &(a, b) in &wranges {
                regret_match_range(&reg_o, &mut sigma, a, b);
                // The opponent minimises our value.
                let u: f64 = (a..b).map(|e| sigma[e] * rv[e]).sum();
                for e in a..b {
                    reg_o[e] = (reg_o[e] + (u - rv[e])).max(0.0);
                }
                regret_match_range(&reg_o, &mut sigma, a, b);
                for e in a..b {
                    avg_o[e] += tw * sigma[e];
                    eff[e] = (1.0 - soft) * sigma[e] + soft * self.replies[e].2;
                }
            }
            // Our update against the opponent's new (effective) strategy.
            self.our_cfv(&eff, &mut cfv);
            for &(nb, off) in &self.groups {
                let (a, b) = (off as usize, (off + nb) as usize);
                let u: f64 = (a..b).map(|i| pi[i] * cfv[i]).sum();
                for i in a..b {
                    reg_u[i] = (reg_u[i] + (cfv[i] - u)).max(0.0);
                }
                regret_match_range(&reg_u, &mut pi, a, b);
                for i in a..b {
                    avg_u[i] += tw * pi[i];
                }
            }
        }
        // Normalise the averages.
        for &(a, b) in &wranges {
            normalise(&mut avg_o[a..b]);
        }
        for &(nb, off) in &self.groups {
            normalise(&mut avg_u[off as usize..(off + nb) as usize]);
        }
        for (e, x) in eff.iter_mut().enumerate() {
            *x = (1.0 - soft) * avg_o[e] + soft * self.replies[e].2;
        }
        Solution {
            lower: self.best_response_opp(&avg_u, soft),
            upper: self.best_response_us(&eff),
        }
    }

    fn groups_ranges(&self) -> Vec<(usize, usize)> {
        self.groups
            .iter()
            .map(|&(nb, off)| (off as usize, (off + nb) as usize))
            .collect()
    }
}

/// Regret matching (+): strategy ∝ positive regrets, uniform if none.
fn regret_match_range(reg: &[f64], out: &mut [f64], a: usize, b: usize) {
    let z: f64 = reg[a..b].iter().map(|r| r.max(0.0)).sum();
    if z > 0.0 {
        for i in a..b {
            out[i] = reg[i].max(0.0) / z;
        }
    } else {
        let u = 1.0 / (b - a).max(1) as f64;
        out[a..b].fill(u);
    }
}

fn regret_match(ranges: &[(usize, usize)], reg: &[f64], out: &mut [f64]) {
    for &(a, b) in ranges {
        regret_match_range(reg, out, a, b);
    }
}

fn normalise(x: &mut [f64]) {
    let z: f64 = x.iter().sum();
    if z > 0.0 {
        for v in x.iter_mut() {
            *v /= z;
        }
    } else if !x.is_empty() {
        let u = 1.0 / x.len() as f64;
        x.fill(u);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::sample_worlds;
    use fow_belief::eval as beval;
    use fow_belief::{Belief, BeliefConfig};
    use fow_core::rng::Rng;
    use fow_core::Game;

    fn tables(
        s: &mut Searcher,
        b: &Belief,
        worlds: &[World],
        m: Move,
        us: Color,
        margin: i32,
    ) -> Vec<Option<WorldTable>> {
        let tp = TableParams {
            margin,
            ..TableParams::exact(us)
        };
        worlds
            .iter()
            .map(|&(i, _)| world_table(s, &b.states()[i], m, &tp, None))
            .collect()
    }

    /// Random games, White's view. At decisions with a small exact belief,
    /// build the subgame of the move actually played over all of P; then
    /// the referee plays it and a random reply. The (true world, actual
    /// reply) pair must sit in the group of exactly the observations we then
    /// receive, every member of that group must produce the same
    /// observations, every (world, reply) pair producing them must be a
    /// member, and the group's follow-ups must be our real legal moves.
    #[test]
    fn true_world_lands_in_its_observation_group() {
        let us = Color::White;
        let mut s = Searcher::default();
        let (mut checked, mut shared, mut multi_world) = (0, 0, 0);
        for seed in 0..12u64 {
            let mut rng = Rng::new(seed);
            let mut g = Game::new().with_max_plies(70);
            let mut b = Belief::new(us, BeliefConfig::default());
            b.update(&g.observation(us));
            while !g.is_over() {
                let moves = g.legal_moves();
                let m = moves[rng.below(moves.len())];
                if g.side_to_move() == us && (2..=48).contains(&b.len()) {
                    let worlds = sample_worlds(&b, 64, 0);
                    assert_eq!(worlds.len(), b.len());
                    let truth = beval::index_of(&b, g.position()).expect("exact belief");
                    let sg = Subgame::assemble(m, &worlds, tables(&mut s, &b, &worlds, m, us, 150));
                    let mut g2 = g.clone();
                    g2.push(m).unwrap();
                    if !king_capturable(g2.position(), us) && !g2.is_over() {
                        let o1 = g2.observation(us);
                        let replies = g2.legal_moves();
                        let r = replies[rng.below(replies.len())];
                        g2.push(r).unwrap();
                        let o2 = g2.observation(us);
                        let grp = sg.group_of(truth, r).expect("true world and reply present");
                        let members = sg.members(grp);
                        assert!(members.contains(&(truth, r)));
                        for &(wi, rr) in &members {
                            let p1 = b.states()[worlds[wi].0].after(m);
                            assert!(p1.observation(us).same_info(&o1));
                            assert!(p1.after(rr).observation(us).same_info(&o2));
                        }
                        // Completeness: every matching pair is a member.
                        let mut n = 0;
                        for (wi, &(i, _)) in worlds.iter().enumerate() {
                            let p1 = b.states()[i].after(m);
                            if king_capturable(&p1, us) || !p1.observation(us).same_info(&o1) {
                                continue;
                            }
                            for rr in p1.legal_moves() {
                                if p1.after(rr).observation(us).same_info(&o2) {
                                    assert_eq!(sg.group_of(wi, rr), Some(grp));
                                    n += 1;
                                }
                            }
                        }
                        assert_eq!(n, members.len());
                        let mut ours = o2.legal_moves().to_vec();
                        ours.sort_unstable();
                        if !ours.is_empty() {
                            assert_eq!(sg.group_moves(grp), &ours[..]);
                        }
                        checked += 1;
                        shared += (members.len() > 1) as usize;
                        let mut ws: Vec<usize> = members.iter().map(|x| x.0).collect();
                        ws.dedup();
                        multi_world += (ws.len() > 1) as usize;
                    }
                }
                g.push(m).unwrap();
                b.update(&g.observation(us));
            }
        }
        assert!(checked >= 40, "{checked}");
        assert!(shared >= 10, "{shared}");
        assert!(multi_world >= 5, "{multi_world}");
    }

    /// Bounds on real subgames: lower ≤ fixed ≤ PIMC and lower ≤ upper;
    /// with singleton groups everything equals PIMC.
    #[test]
    fn solution_bounds() {
        let us = Color::White;
        let mut s = Searcher::default();
        let mut rng = Rng::new(5);
        let (mut tested, mut fused, mut singletons) = (0, 0, 0);
        for seed in 0..8u64 {
            let mut g = Game::new().with_max_plies(50);
            let mut b = Belief::new(us, BeliefConfig::default());
            b.update(&g.observation(us));
            while !g.is_over() {
                let moves = g.legal_moves();
                let m = moves[rng.below(moves.len())];
                if g.side_to_move() == us && g.ply() >= 4 && !b.is_empty() {
                    let worlds = sample_worlds(&b, 12, seed);
                    // Exact leaves in every other game, bounded ones else.
                    let margin = if seed % 2 == 0 { 0 } else { 150 };
                    let sg =
                        Subgame::assemble(m, &worlds, tables(&mut s, &b, &worlds, m, us, margin));
                    let (w, r, groups) = sg.counts();
                    if w > 0 {
                        let (pimc, fixed) = (sg.pimc(), sg.fixed_reply());
                        let sol = sg.solve(64, 0.0);
                        let eps = 1e-9;
                        assert!(fixed <= pimc + eps, "{fixed} {pimc}");
                        assert!(sol.lower <= fixed + eps, "{sol:?} {fixed}");
                        assert!(sol.lower <= sol.upper + eps, "{sol:?}");
                        if r == groups {
                            assert!((fixed - pimc).abs() < eps);
                            assert!((sol.lower - pimc).abs() < 1e-3, "{sol:?} {pimc}");
                            singletons += 1;
                        } else if pimc - sol.mid() > 1e-3 {
                            fused += 1;
                        }
                        assert_eq!(sol, sg.solve(64, 0.0));
                        let soft = sg.solve(64, 0.5);
                        assert!(soft.lower <= soft.upper + eps, "{soft:?}");
                        tested += 1;
                    }
                }
                g.push(m).unwrap();
                b.update(&g.observation(us));
            }
        }
        assert!(tested >= 30, "{tested}");
        assert!(fused >= 3, "{fused}");
        println!("tested {tested}, fused {fused}, singleton-only {singletons}");
    }
}
