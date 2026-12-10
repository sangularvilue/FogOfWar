# fow-agents — belief-based Fog of War engines (E4, E5) and the full registry

Strong, **non-cheating** FoW agents on top of `fow-belief` (exact/sampled
information set from the agent's own observations) and `fow-search`
(perfect-information alpha-beta), plus the cheating reference
`oracle-search` and the registry of every engine.

```rust
let mut a = fow_agents::make_agent("search")?;            // E5, defaults
let b = fow_agents::make_agent("bayes:info=0.005")?;      // E4
let p = fow_agents::make_player("oracle-search")?;        // CHEATS (Oracle)
fow_agents::agent_names();      // random greedy scout guardian bayes search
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
