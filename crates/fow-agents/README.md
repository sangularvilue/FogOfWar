# fow-agents — belief-based Fog of War engines (E4, E5, E6) and the full registry

Strong, **non-cheating** FoW agents on top of `fow-belief` (exact/sampled
information set from the agent's own observations) and `fow-search`
(perfect-information alpha-beta), plus the cheating reference
`oracle-search` and the registry of every engine.

```rust
let mut a = fow_agents::make_agent("search")?;            // E5, defaults
let e6 = fow_agents::make_agent("issearch")?;             // E6, defaults
let b = fow_agents::make_agent("bayes:info=0.005")?;      // E4
let p = fow_agents::make_player("oracle-search")?;        // CHEATS (Oracle)
fow_agents::agent_names();      // random greedy scout guardian bayes search issearch
fow_agents::oracle_names();     // oracle-greedy oracle-search
fow_agents::agent_specs_help(); // every engine and parameter
```

`make_agent / make_oracle / make_player / agent_names / agent_specs_help`
are drop-in replacements for the fow-engine functions of the same names and
cover all engines (fow-arena uses them; `fow-py`'s `build_agent` can switch
by replacing `fow_engine::` with `fow_agents::`).

## E5 `search` — PIMC over the belief

Per decision (`src/search.rs`):

1. A legal capture of the (visible) enemy king → probability 1.
2. Draw `worlds` states from the posterior: all of P with exact weights if
   |P| ≤ `worlds`, else systematic weight-proportional resampling (a state
   drawn c times is one world of weight c/K); seeded by (agent seed, ply).
3. In every world, `Searcher::score_root_moves(world, depth)` — the exact
   full-window score of every legal move — is mapped to a win probability
   `1/(1+10^(-cp/scale))` (clamped to [0.001, 0.999]; king captures map
   outside that range, faster wins / slower losses preferred).
4. P_kc(m) = posterior probability that the opponent can capture our king
   right after m, on a larger sample (`kcworlds`, one make-move + attack
   test per world and move).
5. `kcmix=true`: Q(m) = (1 − P_kc(m)) · E[win prob | king safe after m]
   (stratified estimate: the dominant loss term from the big sample, the
   rest from the searched worlds); otherwise Q = plain weighted mean.
6. score = Q − `lambda`·P_kc; policy = softmax(score/`temp`) (temp 0 =
   uniform over the arg-max set) mixed with `mix` uniform.

Worlds are searched by `threads` workers, one `Searcher` each, cleared
before every world; exact root scores do not depend on searcher state, so
the policy is bit-identical for any thread count (tested).
`Limits::depth` overrides `depth`; `Limits::nodes` is a node budget (worlds
in fixed batches of 8 until the budget is used, ≥ 1 batch);
`Limits::time_ms` likewise by wall clock (flagged NOT reproducible).
`last_info()`: value = max Q, belief size, notes with Q, P_kc, belief
status, worlds used, nodes, belief/search ms and belief counters.

| param | default | meaning |
|---|---|---|
| worlds | 64 | worlds per decision |
| depth | 3 | alpha-beta plies per world (+ quiescence) |
| temp | 0 | softmax temperature (win-prob units) |
| lambda | 0 | extra λ·P_kc penalty |
| kcworlds | 512 | sample for P_kc |
| kcmix | true | stratified Q (see 5.) |
| scale | 400 | cp per factor 10 of odds |
| states | 200000 | belief cap on the children of an expansion (resampled to half beyond) |
| parents | 50000 | belief parent cap: resampled to this before an opponent-ply expansion, after our own move's observation filtered the set (0 = states) |
| lookback | 1 | belief lookback: sets kept from before the last resamplings; an emptied belief is regrown from them (0 = off) |
| replays | 0 | belief replays per game after losing every state |
| prior | fitted | opponent model: uniform / softmax (hand-set) / fitted |
| mix, threads, ttmb | 0, 1, 4 | uniform mixing, workers, TT MiB per worker |

## E6 `issearch` — PIMC + observation-grouped subgames

E5's PIMC searches every sampled world as if we would see the true board
from then on ("strategy fusion") and lets the opponent play with full
information. E6 keeps E5's search and removes strategy fusion at our **next**
move for the best root moves (`src/issearch.rs`, `src/isgame.rs`,
`src/kingsafe.rs`):

1. A legal capture of the (visible) enemy king → probability 1.
2. **P_kc over the whole belief.** P_kc(m) = posterior probability that
   the opponent can capture our king right after m, over all of P (a
   weighted systematic sample of `kcworlds` = 65 536 states if P is
   larger; E5 samples 512). There is no make-move: our pieces are the
   same in every state of P, and a captured piece sits on a visible
   destination. So per move only our occupancy, our king square and the
   captured square change, and the attack test is a few bitboard lookups
   per state (`KingTest`, checked against make-move + attack test on
   > 10 000 (state, move) pairs). It costs ≈ 1–2 ms per decision.
3. **PIMC exactly as E5** (`search::search_worlds`: same worlds, depth,
   scale and kcmix) gives Q_pimc(m).
4. **Observation-grouped subgames** are built for the best `cands` moves
   by PIMC score. More are added, up to `maxcands`, while an unsolved
   move's PIMC score is above the best subgame score. For a root move a
   and `gworlds` posterior worlds w (a separate sample):

   ```text
   chance: world w ~ belief                (the opponent knows w, we do not)
   us:     a                    -> we observe o1(w, a)
   them:   any legal reply r    -> we observe o2(w, a, r)
   us:     one follow-up b per observation group (o1, o2)
   leaf:   V(w, a, r, b) = win probability of b + quiescence on the true w
   ```

   - **Groups.** A group's members are the (world, reply) pairs we cannot
     tell apart when we move next. Our legal moves depend only on the
     observation, so every member has the same move list (asserted).
   - **PIMC vs the grouped game.** PIMC on the same table is
     `Σ_w ω_w min_r max_b V`, with b chosen per world. The grouped game
     makes b a function of the observation only.
   - **`solver=fixed`** (default): the opponent plays its PIMC reply
     (`argmin_r max_b V`) in every world, and we best-respond with one
     follow-up per group. No iterations are needed.
   - **`solver=cfr`**: the zero-sum subgame by CFR+ (alternating updates,
     linear averaging, `iters` = 128). The opponent knows w and plays
     `(1 − soft)·σ + soft·π_prior`: σ is its CFR strategy and π_prior is
     the belief's opponent move model (the fitted prior). We play one
     strategy per group. `lower` is the value of the opponent's best
     response to our average strategy, `upper` is the value of our best
     response to the opponent's average strategy, and the subgame value is
     their midpoint (`gval=mid`).
   - **`gmode=gap`** (default): the move's safe value is the 64-world PIMC
     value minus the **fusion gap** measured on the subgame
     (`pimc_on_table − value`, same leaves). That is E5's estimate,
     corrected by what it over-promises because it lets our next move see
     the board (and, with `soft > 0`, by the opponent's softness).
   - **`gmode=replace`** uses the subgame value directly (fewer worlds and
     no danger extensions compared with the PIMC search).
   - In both modes Q(m) = (1 − P_kc)·safe + P_kc·KC_PROB.
   - **Leaves.** Follow-ups more than `gmargin` = 150 cp below the best one
     in that (world, reply) get fail-soft upper bounds instead of exact
     scores (`Searcher::score_root_moves_margin`, new in fow-search). This
     makes the tables 3.1× cheaper and changes the converged fusion gap by
     < 2% (table below).
5. score = Q − `lambda`·P_kc. Moves without a subgame are capped just below
   the worst solved one. policy = softmax(score/`temp`) mixed with `mix`
   uniform (as in E5).

**No cheating, deterministic.**
- The agent only ever uses its own observations. P is built from them
  (fow-belief), the worlds are samples of P, and o1/o2 inside a world are
  what we *would* see if that world were true.
- Every world table and PIMC world is computed with a freshly cleared
  searcher, and results are collected in world order. CFR is sequential,
  so the policy is bit-identical for any `threads` (unit test over both
  solvers, and an anti-cheat-harness test across thread counts). Nothing is
  carried between moves.

**Budgets and notes.**
- `Limits::nodes` is a node budget for the whole decision: half for PIMC
  (in batches of 8 worlds), the rest for subgames, with at least one
  subgame. It is checked between units, so results are reproducible.
- `Limits::time_ms` works the same way by wall clock and is flagged NOT
  reproducible.
- `last_info().notes` says "budget hit" when a budget cut the work short.
  The notes also give the best and PIMC-best move, Q, Q_pimc, P_kc, gap,
  groups, nodes, and the P_kc / PIMC / subgame times.
- Forced moves (a single legal move, or a king capture) are not evaluated.

| param | default | meaning |
|---|---|---|
| worlds, depth, scale | 64, 3, 400 | PIMC as in E5 |
| gworlds | 32 | worlds of each subgame (0 = no subgames) |
| cands, maxcands | 4, 8 | moves solved as subgames (see 4.) |
| solver | fixed | `fixed` or `cfr` (see 4.) |
| soft | 0 | cfr: weight of the belief's opponent move model in the subgame opponent (0 = best responder) |
| iters, gval | 128, mid | cfr: CFR+ iterations; value lower / mid / upper |
| gmode | gap | `gap` (E5 value − fusion gap) or `replace` |
| gmargin | 150 | subgame leaves exact only within this many cp of the best (0 = all exact) |
| gext | false | danger extensions in the subgame leaves |
| kcworlds | 65536 | states for P_kc (all of P if smaller) |
| kcflat | 0 | P_kc with belief weights w^(1−kcflat) (1 = every state of P equally) |
| temp, lambda, mix | 0, 0, 0 | as in E5 |
| states, parents, lookback, replays, prior | as in E5 | belief |
| threads, ttmb | 1, 4 | workers (results identical for any value), TT MiB per worker |

**Cost per decision.** `examples/issearch_probe.rs`, 4 games against E5,
1 thread, on a loaded machine, measured with `solver=cfr,soft=0.3`
(`fixed` builds the same tables and skips the ≈ 8 ms of CFR):
- 857 k nodes in total: 462 k for PIMC (= E5) and 395 k for 3.95
  subgames.
- Wall clock: 1.3 ms P_kc, 66 ms PIMC, 63 ms subgames (≈ 8 ms of that is
  CFR), and 23 ms belief.
- So the search costs ≈ 2.0× E5, or ≈ 1.7× counting the belief update.
- Subgames hold a median of 845 (world, reply) pairs (p10 66, p90 1 056)
  in a median of 45 observation groups (p10 17, p90 117, max 418).
- The chosen move differs from PIMC's in 40% of decisions; usually it is a
  swap among near-equal moves.

CFR convergence (`examples/isgame_cfr.rs`: 16 subgames of E5's chosen
moves in E5-vs-E5 games, 32 worlds, soft 0). Bound width is upper − lower:

| leaves | table build | iters 8 / 32 / 96 / 192 / 512: mean bound width | PIMC − mid at 512 | PIMC − fixed-reply | solve, 128 iters |
|---|---|---|---|---|---|
| exact | 35.3 ms | 0.045 / 0.010 / 0.0022 / 0.0008 / 0.0002 | 0.0061 | 0.0026 | ≈ 2 ms |
| margin 150 | 11.3 ms | 0.033 / 0.0075 / 0.0016 / 0.0006 / 0.0001 | 0.0060 | 0.0026 | ≈ 2 ms |

The fusion gap is small on average (0.6 percentage points of win
probability against a best-responding opponent; 0.26 against the opponent's
PIMC replies), but it is concentrated on the moves whose follow-up depends
on what we will see.

### E6 measurements

All runs used `fow-arena match`: colour-swapped pairs with the same seed,
a 95% CI over pairs, fixed worlds and depth (no wall clock), 2 games in
parallel, and `--inner-threads 1`. The machine was **shared and loaded**:
other agents' PPO and sequence-model training used 2–5 of the 4 cores, and
the load average was 5–9. So ms/move is only comparable within a row, and
equal compute is defined by nodes. "kc" = king left capturable per own move
(always exploited). Raw JSON + logs are in the session scratch area
(`e6/*.json`, `e6/summ.py`).

**Against E5 `search` at defaults** (screening: 200 games, seed 101, same
seeds for every row; paired differences use the same seeds):

| E6 variant | score | Elo [95% CI] | kc E6 / E5 | ms/move E6 / E5 |
|---|---|---|---|---|
| no subgames (`gworlds=0`: exact P_kc over P only) | 48.8 ± 6.4% | −9 [−53, +36] | 1.36 / 1.29% | 137 / 135 |
| P_kc with flat weights (`kcflat=1`) | 48.2 ± 6.8% | −12 [−60, +35] | 1.32 / 1.22% | 155 / 88 |
| subgames, `solver=cfr`, best-responding opponent (`soft=0`), exact leaves, 48 iters | 51.2 ± 6.7% | +9 [−38, +56] | 1.23 / 1.30% | 216 / 91 |
| ... margin-150 leaves, 128 iters | 52.2 ± 6.6% | +16 [−30, +62] | 1.20 / 1.32% | 155 / 90 |
| ... `gmode=replace` | 52.0 ± 6.4% | +14 [−30, +59] | 1.30 / 1.42% | 193 / 110 |
| ... `soft=0.3` | 58.5 ± 6.5% | +60 [+14, +108] | 1.05 / 1.51% | 178 / 107 |
| **`solver=fixed` (the default)** | **56.8 ± 7.0%** | **+47 [−1, +98]** | 1.07 / 1.42% | 195 / 123 |

Confirmation of the two best on 200 fresh seeds (seed 202):

| E6 variant vs E5 | seed 202 | pooled 400 games | Elo [95% CI] | kc E6 / E5 | ms/move E6 / E5 |
|---|---|---|---|---|---|
| **`solver=fixed` (the default)** | 54.8 ± 6.8% | **55.8 ± 4.9%** | **+40 [+6, +75]** | 1.14 / 1.44% | 183 / 114 |
| `solver=cfr,soft=0.3` | 57.8 ± 6.5% | 58.1 ± 4.6% | +57 [+24, +90] | 1.05 / 1.49% | 170 / 103 |

Against E5 alone, soft 0.3 looked best. By a rule fixed before the
confirmation run, it briefly became the default. The E4 cross-check below
reversed that.

Paired differences (same seeds):
- subgames (soft 0) vs none: +3.5 ± 8.9%;
- soft 0.3 vs soft 0: +6.2 ± 8.9%;
- fixed vs soft 0: +4.5 ± 9.8%;
- soft 0.3 vs fixed on seed 202: +3.0 ± 9.4%;
- kcflat=1 vs soft 0: −4.0 ± 5.2%.

**Equal compute.** E5 with 128 worlds uses ≈ 924 k nodes per decision,
slightly more than E6's 857 k, and about the same wall clock. E6 vs
`search:worlds=128`, 300 games (seed 303). For the default, the first 300
games were close, so 200 more were played on seed 606:

| E6 | score | Elo [95% CI] | kc E6 / E5 | ms/move E6 / E5 (search) |
|---|---|---|---|---|
| **`issearch` (default)**, seeds 303 + 606, 500 games | **56.7 ± 4.0%** | **+47 [+19, +76]** | 1.08 / 1.45% | 129 / 127 (105 / 100) |
| ... seed 303 only (300 games) | 54.2 ± 5.3% | +29 [−8, +66] | 1.15 / 1.38% | 132 / 128 |
| ... seed 606 only (200 games) | 60.5 ± 6.1% | +74 [+31, +120] | 0.98 / 1.55% | 126 / 124 |
| `solver=cfr,soft=0.3`, seed 303 | 56.3 ± 5.3% | +44 [+7, +83] | 1.09 / 1.43% | 183 / 178 (151 / 147) |

So the subgames are a better use of the same nodes and the same time than
twice as many PIMC worlds.

**Against E4 `bayes` and guardian.** E4 = default `bayes`: info 0.005,
re-tuned belief. 200 games, seed 404, the same seeds for every row; the
paired difference is against E5 on those seeds:

| engine vs E4 | score | Elo [95% CI] | kc engine / E4 | ms/move engine / E4 | paired vs E5 |
|---|---|---|---|---|---|
| E5 `search` | 76.5 ± 5.5% | +205 [+156, +263] | 0.54 / 2.01% | 88 / 35 | — |
| **E6 `issearch` (fixed)** | **74.5 ± 5.4%** | **+186 [+139, +240]** | 0.60 / 1.97% | 125 / 34 | −2.0 ± 8.6% |
| E6 `solver=cfr` (soft 0) | 76.5 ± 5.8% | +205 [+153, +267] | 0.62 / 2.25% | 143 / 32 | +0.0 ± 7.7% |
| E6 `solver=cfr,soft=0.3` | 59.5 ± 6.9% | +67 [+18, +119] | 0.96 / 1.49% | 209 / 39 | **−17.0 ± 7.6%** |

The soft opponent model **exploits E5 specifically**. The belief's fitted
opponent prior was fit on games that include `search` movers. Plausibly,
against E5 it lets E6 bet on replies that E5 tends not to find (+57 Elo),
while E4 finds them and loses only 59.5% instead of 76.5%. `fixed` keeps
most of the gain against E5 (+40) and E5's level against E4. It is
therefore the default; `soft` stays available.

Guardian, 100 games (seed 505): **99.5 ± 1.0%** (99 wins, 1 draw; kc
0.00% vs guardian's 4.35%; 65 ms/move). With `soft=0.3`: 100 wins (kc
0.00% vs 6.37%; 67 ms/move).

**Anti-cheat**: `fow-arena anticheat issearch --pairs 100` **PASS**
for both the default and `solver=cfr,soft=0.3`:
- default: 100 pairs, 79 of which diverged in hidden state; 1 210
  decisions compared, 319 of them with differing true positions; 0
  mismatches, 0 impure (265 s);
- `soft=0.3`: 100 pairs, 73 diverged; 1 077 decisions compared, 208 with
  differing true positions; 0 mismatches, 0 impure.
- Plus the harness tests in `tests/anticheat.rs`: CFR, fixed, replace,
  soft, kcflat, threads 1 vs 3, and a node limit.

**Where the king losses come from** (`examples/diagnose.rs`, 40 games
against E5, seed 7, referee-side). "Σ P_kc" is the expected number of
king-capturable events according to the belief: the sum, over all
decisions, of the exact P_kc over P of the chosen move. "Above the safest"
is that sum minus the same sum for the safest move at each decision.

| engine (vs E5) | score | decisions | king left capturable | of which: belief lost / avoidable / unavoidable | Σ P_kc(chosen), exact over P / P weighted equally | above the safest move | chose > safest + 0.05 | truth in P |
|---|---|---|---|---|---|---|---|---|
| E5 `search` | 43.8% | 1 355 | 22 = 1.62% | 3 / 9 / 10 | 6.8 / 9.6 | 3.6 | 1.25% | 81.8% |
| **E6 `issearch` (fixed)** | 47.5% | 1 412 | 23 = 1.63% | 4 / 11 / 8 | 8.4 / 12.2 | 5.5 | 2.41% | 85.1% |
| E6 `solver=cfr,soft=0.3` | 43.8% | 1 478 | 23 = 1.56% | 5 / 5 / 13 | 10.4 / 13.6 | 4.6 | 1.76% | 64.3% |

In all three, every loss came right after one of these events. The scores are
from only 40 games (± ≈ 15%); the 400-game matches above are the strength
measurement.

Two findings correct the earlier reading that E5's king losses are mostly
knowing risks:
- **The belief under-predicts them by 2–3×.** E5: 6.8 expected vs 22
  actual. Even equal weights over P give only 9.6. The mean P_kc of 0.2
  at the events is conditional on the event; most events happen in states
  the belief gives little weight (or none: belief lost).
- **The deliberate part is small.** Choosing a riskier move than the safest
  one accounts for ≈ 3.6 of E5's 22 events. That is why `lambda` (and
  `kcflat`) did not move the rate.

The subgames do **not** make E6 more careful at the root. It takes more of
this knowing risk than E5: 5.5 expected events above the safest move vs
3.6, and a chosen move more than 0.05 riskier than the safest in 2.4% vs
1.25% of decisions.

Over the 400 head-to-head games, E6 nevertheless left its king capturable
on fewer of its moves than E5 did in the same games: 1.14% vs 1.44%
(E5-vs-E5 runs at ≈ 1.3%). The 40 diagnosis games are too few to show
this (1.63% vs 1.62%). The likely mechanism is that plans whose next move
would need to see an attacker we cannot see are now penalised. That avoids
dangerous positions later rather than at the move itself.

The belief, and in particular its opponent model, is the next bottleneck.

What did not help:
- **Exact P_kc over all of P** instead of E5's 512-state sample: −9 Elo,
  n.s. E5's sample already sees almost every danger; only 1 of 9 avoidable
  events had P_kc = 0.
- **Flattening the belief weights for P_kc** (`kcflat=1`) makes the agent
  more careful exactly where the opponent model is over-confident. In
  practice it was −12 Elo, with an unchanged king-capturable rate.
- **E5 knobs** (200 games, E5 variant vs E5):
  - `lambda=0.5`, an extra king-risk penalty: 49.2 ± 6.7% (−5 Elo, kc
    1.28 vs 1.24%);
  - `scale=800`, flatter win probabilities: 47.8 ± 6.4% (−16).
- **A best-responding subgame opponent** (CFR, soft 0): only +16 Elo
  against E5, n.s. The fusion gap is real but small. Against an opponent
  that knows the world *and* our grouped strategy, the correction mostly
  penalises moves whose follow-ups need information we will not have,
  which is more caution than the real opponent can exploit. The fixed PIMC
  replies are the better middle ground.
- **A soft opponent** (`soft=0.3`): +57 against E5 but −17 points against
  E4 compared with E5. It is an opponent-specific exploit, not strength.
- **`gmode=replace`**: the same as gap (+14).
- **Exact leaves and 48 iterations**: the same as margin leaves and 128
  iterations (+9 vs +16), at 1.4× the cost.

**Recommended settings.**
- `issearch` (defaults, `solver=fixed`) beats E5 by +40 Elo [+6, +75]
  head-to-head (400 games), at ≈ 1.6× E5's time per move.
  - At equal compute (E5 with 128 worlds: equal nodes and wall clock) it
    is +47 Elo [+19, +76] (500 games).
  - Against E4 it is level with E5 (−2.0 ± 8.6 points, n.s.).
- `issearch:solver=cfr,soft=0.3` is only for play against E5-like
  engines.
- For a cheaper E6, lower `gworlds` / `cands` before `worlds`.

Next steps:
- **Subgame solving in the Obscuro style:**
  - seed the subgame from all of P (or a much larger sample) together with
    our information sets one move later;
  - use deeper leaves through the margin search;
  - model the opponent's own uncertainty about our pieces (their belief
    about us) instead of a world-knowing opponent.
- The opponent model is the lever this work points to. The belief
  under-predicts our king losses by ≈ 3×. The subgames gain most from a
  less omniscient opponent, but a learned soft model over-fits to the
  opponents it was fit on. An opponent prior fitted per opponent family,
  or adapted online from the opponent's observed moves (in fow-belief),
  would help both the belief and the subgames.
- Measure against a wider pool (E4, E5, the NN engines) before adopting
  any opponent-model change: E5-only tuning picked the wrong default
  here.

## E4 `bayes` — one-ply expected objective

`Q(m) = value·E_w[v_w(m)] − kc·P_kc(m) + info·IG(m)` over `worlds` (256)
posterior samples: `v_w` = win probability after m by quiescence
(`score_root_moves(world, 1)`, `qs=true`) or static eval (`qs=false`);
`IG(m)` = expected Σ, over squares newly visible after m, of the belief's
marginal entropy of that square (empty or one of six enemy kinds), nats.
Defaults: value 1, kc 1, **info 0.005** (measured +91 Elo over info=0,
below), temp 0, prior fitted; belief parameters `states`, `parents`,
`lookback`, `replays` as for E5 (same defaults). ~3–6 ms search per move.

## `oracle-search` — CHEATS

E5 with a perfect belief: the same root scores / win-prob / softmax on the
**true** position (an `Oracle`, handed the referee's `Game`; never an
`Agent`). Labelled `[CHEATS]` in every report.

## Opponent prior (`examples/fit_prior.rs`)

Conditional-logit maximum-likelihood fit (hand-written L-BFGS, L2 1e-3) of
π(m) = (1−ε)·softmax(w·f(m)/T) + ε/n on opponent decisions of 528 engine
games (guardian, greedy, search, random pairings; true positions from the
referee — offline training only); 80/20 split by game.

| model | held-out move log-loss (nats/decision) |
|---|---|
| uniform | 3.111 ± 0.053 |
| hand-set (fow-belief default) | 2.472 ± 0.042 |
| hand-set + fitted T=0.41, ε=0.21 | 2.345 ± 0.043 |
| **fitted** (11 weights, ε=0.12) | **2.020 ± 0.092** |

Belief check on 80 fresh games (both players tracked, 8 030 samples): mean
ln p(true state) −3.33 uniform, −2.82 hand-set, −2.68 hand+T/ε, **−2.57
fitted** (+0.81 ± 0.10 nats over uniform, per-game CI); survival 98.0% vs
98.8%. (In these engine games the hand-set prior is *better* than uniform,
+0.55 nats; the earlier opposite finding came from `belief_eval`'s
random/simple movers.) Inside `search` (vs the E4 reference, below):
uniform 53.0%, hand-set 69.8%, fitted 73.2% → `prior=fitted` is the default
of E4 and E5. The fit is weakest on `search` movers (2.61 vs 2.28 for
hand+T/ε): refit on stronger-engine games as the population changes.

## Measured strength

All runs: `fow-arena match` (colour-swapped pairs with the same seed, 95% CI
over pairs), fixed depth/worlds configs (no wall clock), 4 games in
parallel, agents single-threaded. This section predates the belief
re-tune below (belief `states=100000`, no `parents` cap, no lookback).
JSON + logs: `runs/fow_agents/eval/` (`python3 runs/fow_agents/summarize.py`).
"ref" = E4 `bayes` with info=0 (the default at the time; guardian/greedy
are saturated at 100%).

| match | games | score A | Elo A−B [95% CI] |
|---|---|---|---|
| search vs guardian / greedy / random | 200 each | 100% / 100% / 100% | > +1000 (clamped) |
| bayes (info=0) vs guardian / greedy | 200 each | 100% / 99.8% | > +850 |
| bayes (info=0.005) vs guardian / greedy | 200 each | 99.2% / 100% | > +700 |
| bayes info=0.005 vs bayes info=0 | 200 | 62.7 ± 5.4% | +91 [+51, +132] |
| **search (default) vs ref** | 200 | **73.2 ± 5.5%** | **+175 [+129, +228]** |
| depth 1, K=32 vs ref | 200 | 51.7 ± 6.6% | +12 [−34, +58] |
| depth 2, K=32 vs ref | 200 | 43.0 ± 6.6% | −49 [−97, −2] |
| depth 3, K=32 vs ref | 200 | 81.0 ± 4.7% | +252 [+203, +311] |
| depth 4, K=32 vs ref | 160 | 66.6 ± 7.1% | +120 [+66, +179] |
| K=8, depth 3 vs ref | 200 | 70.5 ± 6.0% | +151 [+104, +205] |
| K=128, depth 3 vs ref | 160 | 74.4 ± 6.0% | +185 [+134, +245] |
| K=32 vs K=64 (head-to-head, d3) | 200 | 42.5 ± 6.5% | −53 [−100, −7] |
| prior=uniform vs ref | 200 | 53.0 ± 7.0% | +21 [−28, +71] |
| prior=softmax (hand-set) vs ref | 200 | 69.8 ± 5.6% | +145 [+101, +194] |
| kcmix=false vs ref | 200 | 74.0 ± 5.3% | +182 [+137, +233] |
| lambda=0.5 vs ref | 200 | 71.8 ± 5.9% | +162 [+114, +216] |
| info=0.005 vs ref | 200 | 74.5 ± 5.1% | +186 [+143, +236] |
| states=400000, replays=4 vs ref | 200 | 77.0 ± 5.6% | +210 [+159, +271] |
| **oracle-search [CHEATS] vs search** | 100 | 99.5 ± 1.0% | > +700 |

Paired differences vs the default (same seeds; game correlation ≈ 0):
uniform prior −20.2 ± 8.9% (significant), hand-set −3.5 ± 8.2%, d4 vs d3
(K=32) −13.4 ± 9.1% (significant), 400k+replays +3.8 ± 7.5% at 2.6× the
time per move.

Readings: E5 ≫ E3 (every game won); E5 ≈ +175 Elo over E4; odd depths are
much better than even ones (an even-depth world search ends with the
*opponent* moving with full information — pessimistic); depth 3 is the
sweet spot (d4 costs 2× and is weaker); more worlds help head-to-head
(K64 > K32) with diminishing returns; the fitted opponent prior is worth
≈ +150 Elo over uniform; the information-gain term helps E4 (+91) but not
measurably E5; `lambda` and `kcmix` make no measurable difference at K=64.

**King left capturable** (referee, per own move): search 0.0% vs
guardian/greedy/random, 0.5% vs E4 (E4 itself 1.6–2.0% there), 1.1% in
search-vs-search; guardian 4–5% against these engines (≈1.2–1.7% against
heuristic opponents). **Time per move** (4 parallel games, 1 worker):
search ≈ 108 ms (71 search + 36 belief) vs E4, 60–65 ms vs heuristic
engines; E4 ≈ 45 ms (4 + 41 belief) vs search, ~1–5 ms vs heuristics;
oracle-search 1.7 ms. Single game with `threads=4`: 28 ms (19 + 9) vs
70 ms with 1 worker — bit-identical games.

**Where E5 loses** (`examples/diagnose.rs`, 60 games vs ref, referee-side):
all 11 losses came right after one of our moves left the king capturable
(12 events, 0.48% of decisions): 6 with the true state missing from the
belief, 4 "unavoidable given P", 2 avoidable (deliberate risk, P_kc > 0).
The belief was exact in only 20% of decisions, sampled 41%, approx
(constraint-sampled) 39%; the true state was in P 60% of the time. With
`states=400000,replays=4` (24 games): truth in P 82%, approx 11%,
king-capturable 0.10% — belief maintenance in long strong-vs-strong games
is the main loss channel.

## Belief settings (re-tuned)

E4/E5 now track with `states=200000, parents=50000, lookback=1` (before:
`states=100000`, no parent cap, no lookback) and benefit from fow-belief's
exact fast path for the opponent-ply expansion (identical results, ~1.3×
faster updates in games, 2–3× in the expansion itself). Measured with
`examples/belief_replay.rs` on fixed corpora of recorded games, so every
configuration sees identical observation streams (both players' beliefs
tracked; 3 games in parallel, 1 thread each, on a machine shared with
other jobs: times ±15%; runs back to back):

| corpus (decisions) | belief | exact / sampled / approx | truth in P | ln w(true) | ms per decision: mean / p95 / max | memory peak |
|---|---|---|---|---|---|---|
| E5 vs E4 (5176) | before (merge-base code) | 16.7 / 46.8 / 36.5% | 56.0% | −5.61 | 48.3 / 276 / 659 | 16 MB |
| | before settings, fast path | identical | identical | identical | 36.3 / 202 / 507 | 16 MB |
| | **re-tuned** | 16.7 / 55.5 / 27.8% | **61.8%** | −5.63 | 49.2 / 246 / 828 | 57 MB |
| E5 vs E5 (4343) | before (merge-base code) | 35.0 / 53.3 / 11.7% | 75.7% | −5.10 | 25.8 / 192 / 421 | 16 MB |
| | before settings, fast path | identical | identical | identical | 22.5 / 166 / 327 | 16 MB |
| | **re-tuned** | 32.9 / 62.1 / 5.0% | **79.1%** | −5.09 | 24.9 / 177 / 390 | 57 MB |

(Corpora: 60 games `search` vs `bayes:info=0` and 60 games `search` vs
`search`, recorded with the previous settings; `belief_replay --corpus F
--spec search [--belief states=100000,parents=0,lookback=0]`.) What the
corpus diagnostics showed: every loss of the true state happened at a
resampling, the lost truth was a typical state (median weight ≈ ½ the
average, its move ≈ ½ of uniform under the prior: no prior or
stratification fix helps), and P only ran empty ~20 plies later.
Hence: a bigger cap on the children, a smaller cap on the parents applied
after our own move's observation has filtered them (cheap), and one
lookback snapshot to regrow an emptied belief from instead of constraint
sampling. Other settings tried on the E5-vs-E4 corpus (truth in P / ms
per decision; in those sweeps the previous settings with the fast path
measured 56.0% / 41 ms): `parents=25000` 54.9% / 24;
`states=200000,parents=50000` 60.4% / 51; `states=400000,parents=50000`
63.7% / 83; `states=200000,parents=100000` 62.7% / 103; `lookback=2`
with the 200k/50k caps 63.3% / 77 (2 s spikes); `replays=2` (full
replays) 62.0% / 147 (9 s spikes). The re-tuned row is the best quality
at about the old belief cost (mean and p95 below the merge-base code,
max +25% from occasional regrowths). The exact share drops slightly in
E5-vs-E5 games (sets of 50–100 k states used to stay exact; they are now
cut at the parent cap). Memory: the larger caps and one snapshot cost
~40 MB more per belief at peak.

Live games (`examples/diagnose.rs`, 60 games, seed 7, referee-side; the
games diverge, so only the rates compare):

| match | belief | score | exact / sampled / approx | truth in P | king capturable (lost / avoidable / unavoidable) | belief ms per decision: mean / p95 / max | memory |
|---|---|---|---|---|---|---|---|
| E5 vs E4 ref | before | 73.3% | 20.2 / 40.8 / 38.9% | 60.3% | 0.48% (6 / 2 / 4) | 53.8 / 338 / 849 | 14 MB |
| | re-tuned (E5 only) | 78.3% | 21.2 / 55.9 / 22.8% | **72.3%** | 0.50% (4 / 6 / 2) | 46.0 / 252 / 381 | 52 MB |
| E5 vs E5 | before | 47.5% | 46.4 / 39.0 / 14.6% | 77.0% | 1.58% (3 / 16 / 13) | 41.3 / 364 / 725 | 15 MB |
| | re-tuned (both) | 45.0% | 44.2 / 51.4 / 4.4% | **81.4%** | 1.66% (4 / 12 / 17) | 26.5 / 205 / 452 | 42 MB |

Heuristic movers (fow-belief `belief_eval`, softmax prior, 20 games,
seed 5; survival = true state in P; opponent-ply update ms):

| mover | belief | exact | approx | survival | mean ln p(true) | opp update mean / p95 / max | memory |
|---|---|---|---|---|---|---|---|
| random | before | 49.6% | 2.6% | 92.1% | −5.03 | 8.4 / 53 / 193 | 16 MB |
| | re-tuned | 49.1% | 1.8% | **94.8%** | −5.10 | 9.1 / 59 / 219 | 53 MB |
| greedy | before | 89.6% | 0 | 100% | −3.77 | 1.1 / 3.7 / 126 | 16 MB |
| | re-tuned | 93.9% | 0 | 99.7% | −3.78 | 1.2 / 4.1 / 134 | 25 MB |

(ln p(true) is slightly lower because P keeps more states.)

**Strength** (`fow-arena match`, fixed depth/worlds, colour-swapped
pairs, 3 games in parallel, `--inner-threads 1`): re-tuned `search` vs
the previous settings head-to-head, 300 games: **48.0 ± 5.6%** (Elo −14
[−53, +25]), king left capturable 1.3% vs 1.2%, time per move 133 ms (98
search + 35 belief) vs 122 ms (96 + 25; the previous settings with the
fast path). Against the E4 reference (`bayes:info=0` with the previous
belief), same 300 seeds: re-tuned **80.0 ± 4.0%** (+241 Elo, king
capturable 0.38%, 128 ms/move) vs previous settings 76.7 ± 4.7% (+207,
0.46%, 118 ms/move); paired difference **+3.3 ± 6.2%**. Neither
difference is significant: the better belief does not yet translate into
measurable strength (in E5-vs-E5 games most king-capturable events are
avoidable or unavoidable given P, not belief losses). The previous
settings stay available as `states=100000,parents=0,lookback=0`.
