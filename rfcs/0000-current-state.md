# RFC 0000: LagBot as it stands — architecture and weaknesses

| | |
|---|---|
| **Status** | Draft |
| **Date** | 2026-12-19 |
| **Scope** | Whole repository at `da6f711` |
| **Kind** | Informational (no code changes) |

## Summary

This RFC documents how LagBot works today and where it falls short, as the
baseline for the rework that later RFCs will propose. It proposes no
changes itself. Every claim cites code (`file:line`) or measured artifacts
(`models/`, `metrics/`) so it can be checked in review.

The short version: the engineering discipline around the project is strong,
but **the core learning approach (PPO self-play on a hand-engineered
observation, judged by relative evals against a weak pool) cannot be shown
to be improving**, and the data we do have says it mostly isn't. On top of
that the engine still has at least one confirmed rules bug, and the
measurements carry several silent errors.

## Motivation

Three times so far, a hidden defect invalidated every trained model:

- Post-flop equity was a constant 0.5.
- Heads-up positions were backwards.
- The big blind never got its option.

See `docs/CHANGELOG.md`, 2026-08-14 and 2026-08-17. Before we decide what to
build next, we need a shared, evidence-based picture of what exists, so the
rework fixes causes rather than symptoms.

---

## 1. Architecture today

```
train.py ──► TexasHoldemEnv (src/poker_env) ◄── OpponentAutoPlayWrapper ◄── RegretRewardWrapper
   │               │ GameState / PotManager / treys / OpponentTracker
   │               ▼
   │         SB3 PPO (MlpPolicy, CPU, single env)
   ▼
AgentRegistry (models/registry.json) ◄─ OpponentSampler ◄─ Eval gates
   ▲                                     (Best-checkpoint / Stratified / Regression)
   │
play surfaces: backend (FastAPI+React), play.py (CLI), play_app (tkinter)
cloud/: SkyPilot + RunPod launcher, watchdog
```

### 1.1 Engine (`src/poker_env/`)

- **Hand flow** (`game_state.py:266-427`):
  1. Shuffle with a private RNG when the reset is seeded.
  2. The button moves, skipping busted seats.
  3. Heads-up, the button posts the small blind and acts first preflop (`:301-307`). This was fixed in rules v2.
  4. Each betting round tracks an acted-since-last-raise set (`:362-396`, `:518-521`).
- **Pots** (`pot_manager.py`):
  - The pot is derived as `sum(total_bet_this_hand)`, so chips are conserved by construction (`:37-68`).
  - Side pots are built in layers (`:215-248`).
  - The uncalled excess is refunded (`:250-279`).
  - Rake is capped per hand.
- **Hand evaluation**: `treys`, a pure-Python library.
- **Stack resets**: all stacks reset to the starting stack once a step counter reaches N (3000 in configs) (`texas_holdem_env.py:147-156`). In between, stacks drift to arbitrary depths.

### 1.2 Action space

`Discrete(2 + len(raise_bins) + 1)`: fold, check/call, the raise bins as
fractions of the pot, then all-in (`texas_holdem_env.py:90-93`). The current
config uses 8 bins, so 11 actions.

Illegal choices are **not masked**. They are silently converted:

- An unaffordable raise becomes all-in or a call (`:388-395`).
- An out-of-range index becomes a call (`:372-373`).
- An undersized raise becomes a call (`pot_manager.py:179-181`).
- Folding when a check is free is allowed and actually folds (`game_state.py:443-445`).

### 1.3 Observation (161 dims, `Box(0, inf)`)

| Dims | Content | Source |
|---|---|---|
| 0–41 | 7 card slots × (rank/12, suit one-hot, present) | `texas_holdem_env.py:643-685` |
| 42 | `hand_strength` | `:523-609` |
| 43–44 | pot odds, SPR/20 (capped) | `:611-641` |
| 45–48 | stack, pot, own bet, to-call ÷ starting stack (**unbounded**) | `:481-493` |
| 49–52 | active count, button-relative position, street, absolute button seat | `:481-493` |
| 53–160 | 9 opponent slots × 12 HUD stats (VPIP, PFR, AF, 3bet, cbet, …, confidence) | `opponent_tracker.py:752-858` |

How `hand_strength` is computed:

- **Preflop** it is a heuristic, `0.3 + 0.4·maxrank/12 + 0.2·pair` (`:550-560`). It ignores kicker, suitedness and connectedness, so A2o and AKs both score 0.70.
- **Post-flop** it is 200 Monte-Carlo rollouts against exactly one random hand, whatever the number of opponents (`:569-597`).
- The rollouts are seeded from `hash(hole, board)`, so each spot gets a fixed bias of about ±3.5%.
- A broad `except` returns 0.5 on any error (`:602-609`). This is the same pattern that hid the original constant-equity bug.

Heads-up, opponent slots 1–8 are zero padding (`opponent_tracker.py:786`), so
about 96 of the 161 dims carry no information.

### 1.4 Reward

- **Terminal**: chip delta ÷ starting stack (`texas_holdem_env.py:286-291`).
- **Fold shaping**, always on, learner only (`:269-280`):
  - +0.1 for folding with equity < 0.3; −0.1 for folding with equity > 0.6.
  - It is not potential-based, so it changes the optimal policy.
  - Preflop the heuristic never goes below 0.3, so the bonus can't fire there.
  - The penalty fires for folding any queen-high hand or pair of 66+.
- **Regret wrapper** (`src/training/regret_reward_wrapper.py:144-154`), used by the current config as `regret_blend`, λ=1:
  - It computes `max(0, −invested_d/S − R)` over the learner's decisions.
  - Investment only grows within a hand, so the max is always the *first* decision.
  - It uses the hindsight outcome R, not an expected value. On every lost hand it acts as a loss-aversion multiplier `(1+λ)·R + λ·inv₀`, whether or not the decisions were good. That biases the policy toward folding.

### 1.5 Training (`train.py`, `src/training/`)

- **Driver**: `train()` loops over generations (`train.py:650-689`). Each generation:
  1. Loads its parent.
  2. Seats opponents.
  3. Trains 2M steps of PPO.
  4. Gates the result, then registers it.

  `train_one_generation` is a single 330-line function (`:315-647`).
- **PPO**:
  - SB3 2.4.1 `MlpPolicy` with the default separate 64×64 actor and critic networks (`ppo_agent.py:65-79`).
  - **One environment**, no vectorization, on CPU.
  - Current hyperparameters: lr 3e-4, n_steps 2048, batch 128, 5 epochs, ent_coef 0.05.
- **Opponents**: by default, opponent cards are drawn **once per run** (`train.py:366-376`), so in heads-up a generation trains 2M steps against a single opponent. Per-episode rotation exists but only two configs enable it. The current chain's opponents:

  | Gen | Trained against |
  |---|---|
  | 0 | counterpuncher anchor |
  | 1 | v6 gen14 (pre-fix model) |
  | 2 | shover anchor |
  | 3 | v1 gen4 (pre-fix model) |
  | 4 | trapper anchor |
  | 5 | v6 gen6 (pre-fix model) |
  | 6 | tight-passive anchor |
  | 7 | `run_20260521` gen0 (pre-fix model) |
  | 8 | loose-aggressive anchor |
  | 9 | shover anchor |

  Source: `trained_against_ids` in `models/registry.json`.
- **Registry**:
  - `models/registry.json` holds 171 cards: 159 PPO, 10 anchors, 1 call bot, 1 random bot.
  - Generation numbers are global across all lineages, not per lineage (`agent_registry.py:82-86`).
  - Cards store no environment spec: no raise bins, observation size or rules version.
  - Only the 10 `real_equity_v1` cards post-date rules v2. The other 149 were trained in the old, wrong world but can still be sampled as opponents and used in gates.
- **Opponent sampling**: `stratified_by_anchor` assigns each card to its nearest anchor by distance over behaviour stats (VPIP, PFR, AF, …). It picks a stratum uniformly, then a card within it uniformly (`opponent_sampler.py:47-70, 169-259`).

### 1.6 Evaluation

| Gate | What it does | Blocks? |
|---|---|---|
| `BestCheckpointCallback` (`callbacks.py:604-717`) | Every 100k steps, plays the checkpoint against the **parent only**, same seed each time; keeps the max | Yes: the max must clear −100 mbb/100 |
| `StratifiedEvalGate` | One card per stratum, 2000 hands per seat; ≥6 strata pass and mean ≥ −50 mbb/100 | Yes: a failing card is unregistered and the run retried |
| `RegressionEval` | Plays against every registry card, 500×2 hands each (~170k hands) | No (informational) |

`EvalGate` swaps seats between two passes (`eval_gate.py:117-164`), which
handles the earlier seat-bias concern. The two passes are *meant* to replay
the same decks, but they don't (see W4).

### 1.7 Play surfaces and tooling

- **Web**:
  - Backend: FastAPI with a push-only WebSocket and Postgres hand history (`backend/`, ~1.1k LOC).
  - Frontend: React, Vite, Zustand, Tailwind.
- **CLI**: `play.py`.
- **Desktop**: tkinter, heads-up only (`play_app/play.py`).
- All three import the training env, but each has its **own** model-loading and env-construction code. Only tkinter translates off-bin human bets onto the bot's bins (`play_app/play.py:129`). The backend passes custom raises straight through (`backend/services/game_session.py:251-258`).
- **Cloud** (`cloud/`): a SkyPilot/RunPod launcher with a local preflight, fetch-before-teardown, a 6h timeout and a watchdog. It's a careful design, but the first live campaign lost its artifacts (commit `da6f711`), and `cloud/README.md:99-105` still says the tooling hasn't been launched.
- **Tests**: 513 `test_` functions: 291 env, 175 training, 37 agents, 10 top-level. Engine and pot logic are well covered. The full suite
  passes at `da6f711` (513 passed, 1 skipped) but takes **18 minutes**, too
  slow to run on every PR.

---

## 2. Weaknesses

Each item is labelled as follows:

- **[confirmed]**: reproduced, or measured from artifacts.
- **[code]**: verified by reading the code.
- **[suspected]**: plausible but not verified.

Severity runs from S1 (invalidates results) to S3 (hygiene).

### 2.1 Learning approach — S1

**W1. PPO self-play does not improve generation over generation. [confirmed]**
`BestCheckpointCallback` scores every 100k-step checkpoint against its parent
(`models/real_equity_v1_gen*/best_history.json`):

| Gen | Checkpoints beating parent | Median vs parent (BB/100) | Selected (BB/100 @ step) |
|---|---|---|---|
| 1 | 6/20 | −46 | +212 @ 1.1M |
| 2 | 3/20 | −154 | +75 @ 0.7M |
| 3 | 13/20 | +146 | +517 @ 1.7M |
| 4 | 18/20 | +52 | +249 @ 0.3M |
| 5 | 1/20 | −783 | +13 @ 0.9M |
| 6 | 3/20 | −232 | +83 @ 0.7M |
| 7 | 6/20 | −22 | +64 @ 1.8M |
| 8 | 6/20 | −28 | +260 @ 1.9M |
| 9 | 1/20 | −103 | +127 @ 0.9M |

- 57 of 180 checkpoints beat their parent, and the median checkpoint *loses* to its parent in 6 of 9 generations.
- The checkpoint that gets selected is usually an outlier, with no trend in when it appears.
- This matches the earlier "peaks then collapses" observation in the legacy chains (`metrics/checkpoint_sweep.json`).
- In a game with hidden information, plain policy-gradient self-play is known to cycle rather than converge to equilibrium. Tuning won't remove that.

**W2. No absolute measure of strength. [code]**
No exploitability, best-response or equilibrium metric exists anywhere (grep for
`exploitab|best_response|LBR|nash` finds only a tracker heuristic,
`opponent_tracker.py:914`). Every number is mbb/100 against a pool made of:

- scripted anchors that use the same flawed equity signal, with fixed thresholds (`src/agents/anchors.py`);
- pre-fix checkpoints that misplay under real equity;
- call and random bots.

As a result, gate scores are hundreds of BB/100. That is the size of the
opponents' mistakes, not the candidate's strength. Gen 0 beat a v6 champion by
+1,490 BB/100 (`metrics/real_equity_v1_gen0/stratified_gate.json`), and the
aggregate score swings +209 → +521 → +52 → +496 BB/100 across gens 0–9 with no
trend.

**W3. Selection on noise ("winner's curse"). [code + confirmed]**
The best checkpoint is the argmax of ~20 evals on the *same seeded decks*, and
that same max is then tested against the threshold (`train.py:501-516`), so the
data used to select it is also used to accept it. Gens 5 and 9 each had 1/20
winning checkpoints and were accepted anyway.

**W4. Evaluation is underpowered by about 100×. [estimate]**
Thresholds are −100 / −50 mbb/100, i.e. 0.1 / 0.05 BB/100. A rough per-hand
SD of ~10 BB at 100bb gives a standard error of ~22 BB/100 over 2000 hands.


The duplicate dealing that should reduce this **does not work [confirmed]**.
`treys.Deck()` returns an already randomly shuffled deck, so shuffling it with
a seeded RNG (`game_state.py:278-283`) still gives random cards: three
`env.reset(seed=5)` calls deal three different hands. The mirrored passes
therefore play different decks and no card luck cancels. Stacks also carry
over between hands in the gate env (`texas_holdem_env.py:146-162`).

Pass/fail near zero is a coin flip.

**W5. The policy we evaluate is not the policy we train. [code]**
Gates force `deterministic=True`, i.e. argmax (`eval_gate.py:188-192`). In
poker the mixed strategy *is* the strategy: a pure argmax policy can't bluff
at balanced frequencies and is more exploitable than the policy that was
trained.

**W6. One opponent per generation. [confirmed]**
Each generation trains 2M steps against a single card (see the table in §1.5),
which invites overfitting to one archetype. The next generation then forgets
it when it trains against a different one.

### 2.2 Engine correctness — S1

**W7. A player who calls an all-in can fold later streets. [confirmed]**
The all-in runout loop stops as soon as any live player isn't all-in
(`texas_holdem_env.py:250-256`). When one player is all-in and the caller
still has chips behind, the caller is asked to act on the flop, and can fold a
pot they've already called. Repro (heads-up, short stack shoves, big blind
calls, big blind then folds the flop):

```python
env = TexasHoldemEnv(num_players=2, starting_stack=1000, raise_bins=[0.5, 1.0])
env.reset(seed=1); gs = env.game_state
gs.players[gs.current_player_idx].stack = 195
env.step(env.action_space.n - 1)   # SB shoves
env.step(1)                        # BB calls; hand should run out
# -> not done; BB is asked to act on the FLOP
env.step(0)                        # BB folds a called all-in pot
```

`tests/test_env/test_rules_v2.py:81-90` only covers the case where both players are all-in.

**W8. A short all-in reopens betting. [code]**
Any bet increase resets the acted-since-last-raise set (`game_state.py:518-519`).
Under standard rules, an all-in smaller than a full raise does not reopen
action for players who have already acted.

**W9. The stack-reset counter counts every env step. [code]**
That includes opponent steps and post-hand no-ops (`texas_holdem_env.py:210, 283`),
so "reset every 3000" doesn't mean what the config says. Between resets the
effective stack depth is anywhere, which makes the unbounded stack and pot
features (§1.3) drift and the reward scale vary.

### 2.3 Observation and reward design — S2

- **W10. The hand-strength signal is weak and fails silently. [code]** See §1.3 for the details:
  - The preflop heuristic ignores suitedness and kickers.
  - Post-flop equity is computed against a single random hand.
  - Errors fall back to 0.5.
  - The scripted anchors and the fold shaping both depend on this same signal, so its errors spread to them.
- **W11. Shaping and the regret wrapper inject biased, hindsight-based signals. [code]** See §1.4. Both push the policy toward folding in ways unrelated to EV.
- **W12. Walks are thrown away. [code]** Hands that finish before the learner acts are re-dealt (`opponent_autoplay_wrapper.py:169-193`), so their profit never reaches training.
- **W13. No action masking. [code]** Several logits collapse onto the same effective action (§1.2), which wastes policy capacity and muddies credit assignment.
- **W14. HUD slots are in absolute seat order and zero-padded. [code]** Slot order doesn't follow the hero or the button (`texas_holdem_env.py:512`). Zero padding differs from the tracker's own "unknown" defaults (`opponent_tracker.py:57-59`). AF uses a 50-action rolling window while VPIP and PFR are lifetime (`:185, 272-285`).

### 2.4 Silent measurement and plumbing errors — S2

- **W15. Continued generations ignore the config's hyperparameters. [code]** `PPO.load(path, env=env)` (`ppo_agent.py:144`) restores the parent's saved hyperparameters, yet the card records the config values (`train.py:550`).
- **W16. The action histogram drops actions 6–10. [code]** `record_actions` defaults to `num_actions=6` (`metrics.py:61, 104`), and callers don't pass the real value (`callbacks.py:373-374`).
- **W17. "Win rate" counts shaped folds as wins. [code]** `callbacks.py:112, 120`.
- **W18. A failed model load silently becomes "always call". [code]** Broad `except` blocks in the opponent wrappers (`opponent_ppo.py:79, 91-103, 116`). `RegressionEval` never checks `is_loaded()`.
- **W19. Cards don't record their environment. [suspected]** Without raise bins, obs size or rules version on a card, a mismatched checkpoint can hit W18 and be scored as a call bot without anyone noticing.

### 2.5 Performance — S2

- **W20. Pure-Python hot path. [code]**
  - Monte-Carlo equity runs 200 rollouts × 2 `treys` evaluations per player per street.
  - The pot total is recomputed by summing over players 6+ times per step.
  - The opponent tracker calls `datetime.now()` and rebuilds lists per action.
  - Everything runs in a single, non-vectorized env.

  Real-equity generations take roughly 1–15 hours each (`models/real_equity_v1_gen*/final_model.zip` timestamps, 2026-08-23 → 08-31), versus about 15 minutes for the legacy chains. The game simulator, not the neural network, is the bottleneck. That is also why renting a GPU doesn't help.

### 2.6 Product surfaces and hygiene — S3

- **W21. Three play surfaces with duplicated glue code.** There is no clean game API: the backend reads `env.game_state` internals in about 20 places. Bet translation exists in only one surface. The backend picks the highest-step checkpoint across *all* lineages (`game_session.py:55-80`), and its default table is three-handed while training is heads-up [suspected mismatch].
- **W22. No CI.**
  - There is no `.github/`.
  - Backend, frontend, `play.py`, `play_app` and `train.py` end to end have no tests.
  - Three test files are print-only scripts with no asserts: `tests/test_rewards.py`, `tests/test_wrapper_rewards.py`, `tests/test_opponent_profit_tracking.py`.
  - The dev group has no linter, formatter or type checker.
- **W23. Repo state.**
  - `metrics/` is gitignored, yet 47 files under it are tracked.
  - `value_calibration.json` dumps take up about 19 GB.
  - There's a stale Python 3.9 `venv/` that conflicts with `requires-python >=3.10`.
  - `configs/` holds 35 YAMLs, but only one post-dates rules v2.
  - Docs are stale: `docs/ARCHITECTURE.md` is from February, and `claude_workflow/` and `working_docs/` are historical.
- **W24. Backend runtime issues. [code]**
  - Sessions are never evicted.
  - There is a fixed 0.5 s sleep per bot action.
  - Bot inference runs synchronously on the event loop.
  - The `position` column is never written.

---

## 3. What is worth keeping

- **Engineering discipline**: the regression test that enforces matching observation shapes, the rules-v2 test suite, the 513 tests, and the CHANGELOG habit.
- **Pot and side-pot accounting** (`pot_manager.py`), which conserves chips by construction. Worth keeping as a reference when cross-checking a new engine, even if it is replaced.
- **Duplicate (mirrored-deck) evaluation** — the right idea, but broken today (W4), to be carried forward with proper statistics.
- **Registry concept**: cards with lineage, extended with an environment spec.
- **Cloud launcher patterns**: preflight, fetch before teardown, hard timeouts, watchdog.
- **The tkinter play app** and its bet translation.
- **Anchors**, as sanity-check opponents only, not as the measure of strength.

## 4. What this implies for the rework

These are pointers only; each becomes its own RFC.

1. **A fixed yardstick before any new training**: exact exploitability on small games, and an approximation (local best response, LBR) plus a fixed external benchmark (for example Slumbot) for heads-up no-limit (W2–W5).
2. **An algorithm that converges in two-player zero-sum games** (the CFR family), in place of PPO self-play (W1, W6, W11, W13).
3. **A vetted engine**, differentially tested against an independent implementation, in a fast language (W7–W9, W20).
4. **No hand-built features or reward shaping in the core learner** (W10–W12, W14).
5. **One game API and one model-loading path** shared by every play surface (W21).
6. **CI from day one** (W22).

## Unresolved questions

1. Fix W7–W9 in the current engine, or freeze LagBot as-is and put the effort into the new engine? This RFC leans toward freezing, but the fix for W7 is small if we want old results to be reproducible under correct rules.
2. Archive the current repo (tag `v1-final`) and start fresh, or rework in place?
3. Should the 149 pre-rules-v2 cards be pruned from the registry now, so nothing samples them accidentally?

## Appendix: method

- Three read-only audit passes covered the engine, the training and eval pipeline, and the apps and tooling.
- I spot-checked their claims against the code. W7 was reproduced by running the env.
- The W1 table was computed from `best_history.json`, and the §1.5 opponent list from `trained_against_ids` in `models/registry.json`.
