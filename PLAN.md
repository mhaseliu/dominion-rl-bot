# Dominion 2E Self-Play Pilot Plan (DGX Spark)

**Goal.** Train a 2-player Dominion (Base Set, 2nd Edition) agent from self-play alone, working toward superhuman play across random kingdoms.

**Pilot question.** On one calibrated engine kingdom, can a plain self-play PPO agent learn to beat Big Money, Big Money + Smithy, and a scripted engine from ordinary starting decks—and if not, can it pilot an engine that is already partly built?

---

## Phase 1: 17-Card Rust Simulator & Rule Verification

### Scope & Architecture
- Build a general pending-effect stack and vectorized Rust environment, initially populated with only the **17 cards** for Kingdom #1:
  - **Basic (7):** Copper, Silver, Gold, Estate, Duchy, Province, Curse.
  - **Kingdom (10):** Chapel, Cellar, Harbinger, Merchant, Vassal, Village, Poacher, Smithy, Festival, Market. *(Frozen after replacing Moat with Festival.)*
- **Explicit pilot rule simplification:** Auto-play all Treasures on entering the Buy phase, consistently for the learner, scripted bots, and human client. *(Documented deviation from full rules, where a player may withhold a spare Treasure to conceal it at cleanup.)*
- **Determinism:** Seeded shuffles using a pinned portable RNG (`rand_chacha::ChaCha8Rng`) and replayable action logs for bit-identical reproduction across Mac, DGX Spark (ARM64), and x86_64 hosts.

### State & Action Interface
- **Tokens (18):** One token per supply pile (static card features, card ID, and observable/inferable per-zone counts for the acting seat and opponent) plus one global token (phase, actions, buys, coins, draw-pile count, empty-pile count, VP, turn, seat, Merchant bonus, pending effect, picks remaining, and revealed/target card context).
- **Actions:** Masked discrete choice over pile-indexed options (scored from their pile tokens) plus `pass / done` (scored from the global token).

### Required Pre-Calibration Tests
1. **Core rules:** Exact seeded replay determinism, card-count conservation across all zones, reshuffles, end-of-turn Province and 3-pile endings, and the fewer-turns tiebreak.
2. **Effect stack:** **Vassal hitting Chapel**—the player must complete Chapel's trash picks before the turn resumes.
3. **Card semantics:** Cellar waits until all discards are chosen before drawing; Merchant triggers only on the first Silver played in a turn; Poacher discards one card per empty Supply pile.
4. **Information-leak invariance:**
   - **Cellar test:** Change one privately discarded card while keeping discard count and visible top discard identical → opponent's entire observation tensor and legal-action mask remain identical.
   - **Harbinger test:** Change which non-top discard card is placed on top of the deck while preserving the public discard top → opponent's observation and mask remain identical.

---

## Phase 2: Calibration Bots, Freeze Gate & Basic GUI Client

### Calibration & Freeze Gate
- **Three evaluation bots** (all using Treasure autoplay): **Big Money**, **Big Money + Smithy**, and a **Chapel–Festival–Smithy engine**.
- **Calibration matches:** Develop the scripted engine on development seeds, then lock the board and scripts and run one fresh confirmation set of **500 seat-swapped pairs** per matchup with paired shuffle seeds (draws = 0.5, 95% CI computed over pairs).
- **Freeze gate:** Freeze Kingdom #1 for PPO if both engine matchups clear a **95% CI lower bound above 55%** on the fresh confirmation set.
  - **Frozen Confirmation Results (`seed 5_000_000`, `data/calibration_report.json`):**
    - `Engine vs Big Money`: **85.45%**, 95% CI **[83.35%, 87.55%]** (`0` truncated)
    - `Engine vs Big Money + Smithy`: **59.90%**, 95% CI **[56.95%, 62.85%]** (`0` truncated)
    - `Big Money + Smithy vs Big Money`: **72.85%**, 95% CI **[70.31%, 75.39%]** (`0` truncated)
- **Saved-midgame suite (`seed 9_000_000+`, `data/saved_midgames.json`):** 200 frozen legal, partially built engine positions (100 Seat 0 / 100 Seat 1) on disjoint seeds; scripted pilot baseline vs Big Money + Smithy is **62.50%**, 95% CI **[56.03%, 68.97%]** (`0` truncated).

### Visual Sanity Check: Replay Viewer & Interactive Play Client
Keep the hot training simulator untouched; expose replay/interactive tooling through a thin CLI/server layer:
- **JSON replay dumper (`--dump-replay`):** Exports per-step snapshots (supply counts, hands/decks/discards/in-play, actions/buys/coins, VP, pending effect, legal actions, chosen action) from any seeded game.
- **Local HTTP server (`tiny_http` or `axum`) + single-file HTML/JS client:**
  - **Replay mode:** Load any saved game JSON, scrub step-by-step or turn-by-turn, play/pause, and toggle **Seat 0 / Seat 1 observation view** vs. **omniscient view**.
  - **Interactive play mode:** Play directly as a human against **Big Money**, **Big Money + Smithy**, the **scripted engine**, or (later) any **PPO checkpoint**—clicking legal pile/`pass` actions sends moves to the Rust engine so you can manually sanity-check card interactions (Chapel, Cellar, Harbinger, Vassal, Merchant, Poacher, Treasure autoplay) and bot play.

---

## Phase 3: RL Data Pipeline & Sanity Checks

- **Per-seat trajectory collector:** Track transitions by acting seat, attaching terminal rewards (`+1, 0, -1`) to each seat's own final decision.
- **Terminal-credit & buffer-flush test:** Construct a game where Seat A buys the last Province and still loses. Assert that **both** seats' final transitions reach the PPO batch **exactly once**, with Seat A receiving `-1` and Seat B receiving `+1`.
- **Winner-prediction sanity check:** Train a short supervised predictor on logged games with whole games held out, reporting accuracy/loss by game stage against a trivial baseline using only `(VP lead, turn, Provinces left)`. Discard these weights and initialize the RL policy afresh afterward so RL training remains pure self-play.

---

## Phase 4: DGX Spark Benchmark & Plain PPO Pilot

### Model & Training Recipe
- **Network:** 2-layer Transformer, width `128`, `4` heads, 18 tokens (17 pile tokens + 1 global token). Per-pile pointer logits score card choices; global token scores `pass / done` and predicts scalar value $P(\text{win}) - P(\text{loss})$.
- **Algorithm:** Plain self-play PPO with $\gamma = 1$, ordinary starting decks, and terminal rewards `+1, 0, -1`. The same policy plays both seats, frozen during each rollout batch. Scripted bots are strictly evaluation-only.
- **Safety cap & truncation:** Use a high turn/decision safety cap, keep ordinary cutoffs separate from true draws, and bootstrap the critic at those cutoffs. Log cap frequency and inspect the first few capped replays in the GUI viewer; introduce an explicit draw convention only if genuinely perpetual positions recur.
- **Spark execution:** Vectorize environments in Rust across the Spark's 20 ARM cores with batched GPU inference and PPO updates.

### Throughput Budgeting & Seeds
1. Benchmark **1 hour of end-to-end training** on the DGX Spark (rollouts + inference + PPO updates). Record both `games/s` and `decisions/s`, then remeasure once longer engine turns become common.
2. Set the pilot training budget from the measured rate.
3. Use **1 training seed** for the pilot/debug pass; use **3 sequential independent seeds** for any comparative result you rely on.

---

## Phase 5: Checkpoint Evaluation Protocol

At fixed checkpoints, evaluate over seat-swapped pairs with paired shuffle seeds (draws = 0.5) and plot each matchup separately against **completed training games** and **Spark hours**:

| Evaluation Suite | Opponent | What It Measures |
|---|---|---|
| Ordinary opening | Big Money | Beats a consistent Province buyer |
| Ordinary opening | Big Money + Smithy | Beats a fast money-draw baseline |
| Ordinary opening | Scripted engine | Beats the calibrated engine (including via rush endings) |
| Saved engine midgames | Big Money + Smithy | Engine piloting quality vs. scripted pilot from identical states |

- Save representative replays at checkpoints for inspection in the HTML replay viewer (and optional interactive test games against promising checkpoints).
- **Confirmation gate:** Confirm any checkpoint that appears to beat a bot on fresh evaluation games; call the matchup won when the **lower bound of its 95% CI exceeds 50%**.

---

## Phase 6: Experiment 2 Decision Tree

Defer search, exploiters, and architecture comparisons until a measured failure motivates them.

| Observed Pilot Result | Next Experiment |
|---|---|
| Pilots supplied engines well, rarely builds one, and loses from ordinary starts | Test one opening-exploration intervention against the plain baseline (3 seeds). |
| Struggles even from supplied midgame engines | Replay matched positions in the viewer alongside the scripted pilot and diff turn-by-turn decisions before modifying training. |
| Beats all three bots from ordinary starts | Inspect winning strategy; add a second kingdom with a calibrated **Workshop–Gardens** rush; then scale to randomized Base 2E kingdoms with separate dev and untouched test sets. |

---

## Execution Split & Hardware Portability

- **Local Mac (Phases 1–3 + analysis):** Build and test the Rust simulator, 500-pair bot calibration, saved midgames, HTML replay/interactive client, PPO/data-pipeline tests, winner-prediction check, and a short local smoke run (`cpu`/`mps`). Pull Spark replays and checkpoints back locally to inspect or play against.
- **DGX Spark (Phases 4–6 training):** Run the 1-hour throughput benchmark, full pilot runs, 3-seed confirmation runs, and later multi-kingdom scaling.
- **GPU portability (moving off Spark later):**
  - Build pure Rust (`maturin`/PyO3) + standard PyTorch with generic device selection (`cuda`/`mps`/`cpu`); avoid platform-specific SIMD or committed binaries.
  - Use standard contiguous NumPy/Torch buffers with pinned-memory transfers (`.to(device, non_blocking=True)`) rather than Spark-specific unified-memory assumptions.
  - Keep `num_envs`, `rust_threads`, `batch_size`, and `precision` (`bf16`/`fp16`/`fp32`) as CLI/config flags; standard `.pt` checkpoints transfer directly across ARM64 and x86_64 GPUs.

---

## Immediate First Deliverable

Implement **Phase 1 + Phase 2** in `/Users/mhaseliu/Experiments/dominion`:
1. 17-card Rust simulator passing all Phase 1 unit and information-leak tests.
2. 500-pair calibration scores for the scripted engine vs. Big Money and Big Money + Smithy.
3. Local HTML replay viewer + interactive human-vs-bot play client for manual rule and bot sanity checks before spending Spark compute on PPO.
