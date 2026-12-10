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
| states | 100000 | belief cap (resampled to half beyond) |
| replays | 0 | belief replays per game after losing every state |
| prior | fitted | opponent model: uniform / softmax (hand-set) / fitted |
| mix, threads, ttmb | 0, 1, 4 | uniform mixing, workers, TT MiB per worker |

## E4 `bayes` — one-ply expected objective

`Q(m) = value·E_w[v_w(m)] − kc·P_kc(m) + info·IG(m)` over `worlds` (256)
posterior samples: `v_w` = win probability after m by quiescence
(`score_root_moves(world, 1)`, `qs=true`) or static eval (`qs=false`);
`IG(m)` = expected Σ, over squares newly visible after m, of the belief's
marginal entropy of that square (empty or one of six enemy kinds), nats.
Defaults: value 1, kc 1, info 0 (see below), temp 0, states 100000, prior
fitted. ~3–5 ms per move.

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

See the crate-level report in the session notes / `runs/` for the full
tables; summary (fixed configs, no wall clock, colour-balanced pairs, 95%
CIs over pairs):

RESULTS_PLACEHOLDER
