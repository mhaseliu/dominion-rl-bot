# Dominion 2E Self-Play Experiment Log (Kingdom #1 — Frozen)

**Frozen Kingdom #1 (17 cards):** Copper, Silver, Gold, Estate, Duchy, Province, Curse + Chapel, Cellar, Harbinger, Merchant, Vassal, Village, Poacher, Smithy, Festival, Market.
**Rule simplification:** Auto-play all Treasures on entering Buy phase (applied consistently to all agents and bots).
**Frozen Confirmation Baselines (500 pairs, `seed 5_000_000`):**
- `Engine vs Big Money`: **85.45%** `[83.35%, 87.55%]`
- `Engine vs Big Money + Smithy`: **59.90%** `[56.95%, 62.85%]`
- `Big Money + Smithy vs Big Money`: **72.85%** `[70.31%, 75.39%]`
- `Saved Midgames (200 positions, scripted pilot vs BMS)`: **62.50%** `[56.03%, 68.97%]`

---

## Experiment 0 — 1-Hour M5 MPS Benchmark (`runs/pilot_seed1`)
- **Date / Hardware:** Apple M5 (10 CPU cores, 24 GB RAM), `mps`, `fp32`, `256` envs, `32,768` steps/update, `mb=1024`.
- **Result:** `515` updates, `288,157` games, `0` truncations in `60.1m` (~`4,381` steady-state dec/s, `73.7` games/s → ~`3.8` hrs/1M games).
- **Checkpoints (50 pairs/bot + 200 saved midgames):**
  - `30m` (`156k` games): BM `69.5%`, BMS `58.0%`, Engine `29.5%`, Midgames `13.5%`.
  - `60m` (`288k` games): BM `71.5%`, BMS `49.0%`, Engine `37.5%`, Midgames `7.0%`.
- **Post-run audit found & fixed two bugs before Experiment 1:**
  1. `--resume` created a new model while keeping the optimizer bound to the old model (`train_ppo.py`).
  2. Non-acting seat rollout-boundary bootstrap fed OOD `g[0]=0` and opponent's mid-turn coins/phase (`rollout.py`, `obs.rs`, `engine.rs`).

---

## Experiment 1 — Plain Self-Play PPO Baseline (`runs/pilot_seed1_v2`)
- **Setup:** Seed 1, post-fix clean run, ordinary starting decks, plain PPO ($\gamma=1, \lambda=0.95, \text{ent\_coef}=0.01$, `lr=3e-4`), frozen weights during rollout collection, bots evaluation-only.
- **Stopped early at:** `130.7m`, `948` updates, `484,431` games, `0` truncations (`61.8` games/s overall, `~45–50` games/s steady-state thermals).
- **Checkpoints (50 pairs/bot + 200 saved midgames):**

| Time | Update | Games | vs. Big Money | vs. BM + Smithy | vs. Festival Engine | Saved Midgames |
|---|---:|---:|---:|---:|---:|---:|
| 30m | 241 | 132,222 | `62.0%` `[53.3%, 70.7%]` | `50.5%` `[41.5%, 59.5%]` | `27.5%` `[19.8%, 35.2%]` | `8.8%` `[4.9%, 12.7%]` |
| 60m | 460 | 244,661 | `71.0%` `[62.4%, 79.6%]` | `55.5%` `[46.4%, 64.6%]` | `31.5%` `[22.0%, 41.0%]` | `17.5%` `[12.3%, 22.7%]` |
| 90m | 676 | 350,763 | `75.5%` `[67.6%, 83.4%]` | `47.0%` `[38.2%, 55.8%]` | `28.0%` `[18.6%, 37.4%]` | `8.5%` `[4.6%, 12.4%]` |
| 120m | 881 | 453,522 | `68.5%` `[59.6%, 77.4%]` | `44.0%` `[36.0%, 52.0%]` | `31.0%` `[22.4%, 39.6%]` | `20.8%` `[15.2%, 26.3%]` |

- **Turn-1 opening distribution diagnostic (64 hands):**
  - `30m`: `$3 → 100% Silver`, `$4 → 98% Smithy`, `$5 → 88% Smithy, 11% Silver`.
  - `90m` & `120m`: **`$3 → 100% Silver`, `$4 → 100% Smithy`, `$5 → 100% Smithy`** (`0%` Chapel / Festival / Poacher).
- **Conclusion:** Plain PPO rapidly discovers and converges onto **Big Money + Smithy** (reliably beating Big Money, matching BMS, losing ~30–70 to the Festival engine), but Turn-1 opening probabilities collapse to `100%` Smithy/Silver before the agent ever learns how to use Chapel or build a Festival–Smithy engine. Motivates **Experiment 2: Opening Exploration**.

---

## Experiment 2 — Opening Exploration (`runs/exp2_openexp_seed1`)
- **Setup:** Seed 1, `2` hours (`120.1m`) on Apple M5 MPS (`fp32`, `256` envs, `32,768` steps/update, `mb=1024`). Added `50%` exploring starts (`--random-opening-prob 0.5`: random legal non-Copper/non-Curse Turn 1–2 buys, PPO starts Turn 3) + higher Turn 1–2 entropy (`--opening-ent-coef 0.05`, `--opening-turns 2`, `0.01` on Turn 3+). Pure self-play (current policy vs. current policy).
- **Totals:** `835` updates, `231,192` games, `5` truncations (`0.002%`). Speed dropped from `~51` games/s early to `~15–18` games/s late (`4,117` dec/s steady-state) as engine turns grew to ~230+ decisions/game.
- **Checkpoints (50 pairs/bot + 200 saved midgames):**

| Time | Update | Games | vs. Big Money | vs. BM + Smithy | vs. Festival Engine | Saved Midgames | Turn-1 Openings (`$2 / $3 / $4 / $5`) |
|---|---:|---:|---:|---:|---:|---:|---|
| 30m | 209 | 94,240 | `66.0%` `[57.1%, 74.9%]` | `51.0%` `[42.3%, 59.7%]` | `30.5%` `[22.5%, 38.5%]` | `38.5%` `[31.9%, 45.2%]` | Chapel 51% / Silver 98% / Smithy 90% / Smithy 72% |
| 60m | 390 | 162,771 | `70.5%` `[62.4%, 78.6%]` | `43.5%` `[35.0%, 52.0%]` | `38.0%` `[29.3%, 46.7%]` | `43.0%` `[36.2%, 49.8%]` | Chapel 99% / Silver 100% / Smithy 96% / Market 93% |
| 90m | 609 | 203,425 | **`81.5%`** `[74.3%, 88.8%]` | `55.0%` `[45.7%, 64.3%]` | **`70.0%`** `[62.3%, 77.7%]` | `9.8%` `[5.7%, 13.8%]` | Chapel 100% / Chapel 100% / Poacher 98% / Market 68% |
| 120m | 835 | 231,192 | `45.0%` `[35.2%, 54.8%]` | `9.5%` `[2.8%, 16.2%]` | `66.5%` `[58.3%, 74.7%]` | `5.3%` `[2.2%, 8.3%]` | Chapel 100% / Chapel 100% / Poacher 94% / Market 95% |

- **Fresh 500-pair confirmation on `ckpt_upd00609.pt` (90m, `seed 80M–82M`, 1,000 games/bot, `0` trunc):**
  - `vs. Big Money`: **79.50%** `[77.12%, 81.88%]` (`W/L/D = 786/196/18`, `17.0` turns) — **confirmed win**.
  - `vs. Festival Engine`: **64.25%** `[61.52%, 66.98%]` (`W/L/D = 626/341/33`, `14.3` turns; `76.2%` P0 / `52.3%` P1) — **confirmed win**.
  - `vs. Big Money + Smithy`: **49.90%** `[46.79%, 53.01%]` (`W/L/D = 489/491/20`, `19.5` turns; `57.9%` P0 / `41.9%` P1) — dead even.
- **Checkpoint head-to-head matrix (50 seat-swapped pairs, `seed 777_000`):**
  - `upd609 vs upd390` (golden deck vs. earlier BMS): **75.0%** (`72–22–6`, `15.3` turns)
  - `upd835 vs upd609`: **58.0%** (`55–39–6`, `14.6` turns)
  - `upd835 vs upd390`: **49.0%** (`47–49–4`, `17.1` turns) | `upd835 vs upd209`: **47.0%** (`45–51–4`, `17.1` turns)
- **Diagnosis & Takeaways:**
  1. **Breakthrough — genuine engine discovery from pure self-play:** Between 60m and 90m, PPO broke out of Big Money + Smithy and invented a **Chapel–Poacher–Market–Vassal "golden deck"** (trashes all 7 Coppers and 3 Estates, chains cantrips + Vassal + Gold to double-Province by Turn 13–14), decisively beating our hand-tuned Chapel–Festival–Smithy engine (`64.25%` on 500 fresh pairs).
  2. **Textbook self-play forgetting / mirror specialization (90m → 120m):** Once both seats switched to Chapel–Poacher–Market mirrors, `upd835` over-specialized for engine mirrors (buying Villages and building deeper Vassal chains, beating `upd609` `58%` and the Festival engine `66.5%`), but forgot how to race fast money decks—collapsing to `9.5%` vs. Big Money + Smithy and losing even to its own earlier `30m/60m` BMS checkpoints (`47–49%`). Similarly, `saved_midgames` dropped once the agent abandoned Smithy/Festival decks (at 90m, when handed a Turn-10 Smithy–Festival deck against BMS, it tried to buy Poachers/Vassals/Markets on Turns 10–16 instead of greening).
  3. **Motivates Experiment 3:** Add a **past-checkpoint opponent pool** (pure self-play against frozen historical snapshots alongside current self) so the policy keeps facing its earlier money and mid-evolution strategies and learns to adapt its greening speed to the opponent's deck.

---

## Experiment 3 — Opening Exploration + 80/20 Past-Checkpoint Pool (`runs/exp3_pool_seed1`)
- **Setup:** Seed 1, fresh from update 0 on Apple M5 MPS (`fp32`, `256` envs, `32,768` steps/update, `mb=1024`). Exact Experiment 2 setup (`--random-opening-prob 0.5`, `--opening-ent-coef 0.05`, `--opening-turns 2`) plus `--past-opponent-prob 0.2 --snapshot-every 50 --max-pool-size 32` (frozen CPU snapshots, strictly on-policy learner-seat updates).
- **Session 1 (0–120m):** `848` updates, `359,114` games, `1` truncation (`0.0003%`), `16` snapshots saved in `runs/exp3_pool_seed1/pool/`. Steady-state `3,690` dec/s, `44.6` games/s (`19.6%` rollout / `80.4%` PPO update).
- **Checkpoints (50 pairs/bot + 200 saved midgames):**

| Time | Update | Games | vs. Big Money | vs. BM + Smithy | vs. Festival Engine | Saved Midgames | Turn-1 Openings (`$2 / $3 / $4 / $5`) |
|---|---:|---:|---:|---:|---:|---:|---|
| 30m | 239 | 109,080 | `66.0%` `[58.6%, 73.4%]` | `54.5%` `[45.7%, 63.3%]` | `29.0%` `[20.4%, 37.6%]` | `26.8%` `[20.6%, 32.9%]` | Pass 62%, Chapel 19% / Silver 100% / Smithy 98% / Smithy 93% |
| 60m | 465 | 211,526 | `59.5%` `[50.3%, 68.7%]` | `36.0%` `[26.0%, 46.0%]` | `21.5%` `[13.6%, 29.4%]` | `27.3%` `[21.1%, 33.4%]` | Pass 53%, Chapel 43% / Silver 100% / Smithy 88% / Smithy 52%, Market 27% |
| 90m | 681 | 302,143 | `63.5%` `[55.1%, 71.9%]` | `43.0%` `[33.5%, 52.5%]` | `27.5%` `[19.8%, 35.2%]` | `22.0%` `[16.3%, 27.7%]` | Chapel 82% / Silver 99% / Smithy 88%, Poacher 5% / Market 56%, Smithy 26% |
| 120m | 848 | 359,114 | `71.5%` `[62.3%, 80.7%]` | `49.0%` `[40.2%, 57.8%]` | `41.0%` `[32.2%, 49.8%]` | `35.3%` `[28.7%, 41.8%]` | **Chapel 100% / Chapel 99% / Poacher 79%, Smithy 10% / Market 100%** |

- **Session 2 (120–240m, resumed from `latest.pt` with 16 pool snapshots restored):** `640` more updates (`1,488` total), `461,503` total games (`102,389` in Session 2), still `1` truncation total (`0.0002%`), `29` snapshots in pool (`3,093` dec/s, `13.2` games/s steady-state).
- **Training-time Checkpoints (note: logged with `deterministic=False` stochastic sampling, 50 pairs/bot + 200 midgames):**

| Time | Update | Games | vs. Big Money | vs. BM + Smithy | vs. Festival Engine | Saved Midgames | Turn-1 Openings (`$2 / $3 / $4 / $5`) |
|---|---:|---:|---:|---:|---:|---:|---|
| 150m | 1004 | 389,691 | `89.0%` `[82.7%, 95.3%]` | `50.0%` `[41.4%, 58.6%]` | `56.0%` `[46.9%, 65.1%]` | `17.3%` `[12.1%, 22.4%]` | Chapel 100% / Chapel 99% / Poacher 99% / Market 100% |
| 180m | 1159 | 415,343 | `71.5%` `[62.4%, 80.6%]` | `45.0%` `[36.3%, 53.7%]` | `45.5%` `[36.1%, 54.9%]` | `23.8%` `[17.9%, 29.6%]` | Chapel 100% / Chapel 70%, Silver 29% / Poacher 66%, Chapel 17% / Market 100% |
| 210m | 1328 | 440,756 | `76.5%` `[68.2%, 84.8%]` | `42.5%` `[33.2%, 51.8%]` | `59.0%` `[49.7%, 68.3%]` | `24.5%` `[18.6%, 30.4%]` | Chapel 100% / Chapel 51%, Silver 47% / Silver 59%, Chapel 24%, Merchant 13% / Market 99% |
| 240m | 1488 | 461,503 | `54.5%` `[43.6%, 65.4%]` | `27.0%` `[17.9%, 36.1%]` | `56.5%` `[47.2%, 65.8%]` | `7.0%` `[3.5%, 10.5%]` | Chapel 100% / Chapel 97% / Chapel 86%, Merchant 6% / Market 100% |

- **CRITICAL EVALUATION FINDING (`deterministic=False` vs. `deterministic=True`):**
  `evaluate_vs_bot` and `evaluate_saved_midgames` in `python/eval_policy.py` defaulted to `deterministic=False` (sampling stochastically from the entropy-regularized training policy, `ent ≈ 0.4–0.6`). Over ~200 engine decisions per game, stochastic sampling injected random blunders (such as trashing a Silver/Gold or buying Copper) costing `+15–25%` against Big Money + Smithy. Re-evaluating Experiment 2 and Experiment 3 checkpoints with **greedy (`deterministic=True`) play** on **200 fresh seat-swapped pairs (400 games/bot, `seed 90M–92M`) + 200 saved midgames**:

| Checkpoint | Archetype | vs. Big Money | vs. BM + Smithy | vs. Festival Engine | Saved Midgames |
|---|---|---:|---:|---:|---:|
| **Exp 2 @ 90m (`upd609`)** | Chapel–Poacher–Market–Vassal | **`89.4%`** `[86.3%, 92.4%]` | **`71.9%`** `[67.5%, 76.2%]` | **`73.4%`** `[69.3%, 77.5%]` | `18.0%` |
| Exp 2 @ 120m (`upd835`) | Overfit mirror engine (no pool) | `57.9%` `[53.3%, 62.5%]` | `26.5%` `[22.5%, 30.5%]` | `71.0%` `[67.1%, 74.9%]` | `8.8%` |
| **Exp 3 @ 150m (`upd1004`)** | Chapel–Poacher–Market | **`91.6%`** `[88.9%, 94.3%]` | **`66.5%`** `[62.2%, 70.8%]` | **`62.1%`** `[57.9%, 66.4%]` | `31.2%` |
| **Exp 3 @ 210m (`upd1328`)** | Chapel–Mega-Merchant–Market | **`88.4%`** `[85.4%, 91.4%]` | **`62.3%`** `[57.5%, 67.0%]` | **`70.8%`** `[66.7%, 74.8%]` | **`39.5%`** |
| **Exp 3 @ 240m (`upd1488`)** | Chapel–Mega-Merchant (late) | **`76.0%`** `[71.8%, 80.2%]` | **`53.5%`** `[48.6%, 58.4%]` | **`66.5%`** `[62.1%, 70.9%]` | `24.0%` |

- **Cross-experiment greedy head-to-head (100 pairs = 200 games each, `seed 999_000`):**
  - `exp3_1328 (Mega-Merchant)` vs `exp2_609 (Poacher–Vassal)`: **`69.0%`** (`137–61–2`, `14.5` turns)
  - `exp3_1488 (Mega-Merchant)` vs `exp2_609 (Poacher–Vassal)`: **`57.5%`** (`111–81–8`, `14.8` turns)
  - `exp3_1004 (early Poacher)` vs `exp2_609 (Poacher–Vassal)`: `44.5%` (`85–107–8`, `15.4` turns)
  - Within Exp 3 (50 pairs): `exp3_1328 vs exp3_1004 = 84.5%`, `exp3_1488 vs exp3_1004 = 83.5%`, `exp3_1488 vs exp3_1328 = 53.0%`.
- **Conclusions:**
  1. **Milestone 1 decisively passed:** Pure self-play PPO discovered two distinct competitive Dominion engines (**Chapel–Poacher–Vassal** and **Chapel–Mega-Merchant**), both crushing **all three frozen bots** simultaneously (`88–92%` vs Big Money, `62–72%` vs Big Money + Smithy, `62–73%` vs our hand-tuned Festival engine — all `95% CI low >> 50%`).
  2. **The 80/20 pool prevented catastrophic forgetting (even under greedy eval):** Whereas Exp 2 collapsed from `71.9% → 26.5%` vs BMS within 30 minutes of breakout, Exp 3 stayed above `50%` on all three bots across 90 post-breakout minutes, and evolved from Poacher–Market (`upd1004`) to a stronger Mega-Merchant engine (`upd1328`) that beats `exp2_609` `69.0%` head-to-head.
  3. **Remaining minor drift (`210m → 240m`):** Even with the pool, `upd1488` drifted slightly down vs BMS (`62.3% → 53.5%`) and entropy rose (`0.36 → 0.55+`) as newer engine snapshots filled half the pool and `50%` exploring starts + constant `lr=3e-4` remained on. Next clean improvements before moving to Kingdom #2 (Gardens rush) or multi-seed validation: switch eval default to `deterministic=True` (and optionally anneal `random_opening_prob` / `lr` or test PFSP prioritization).

---

# Kingdom #2 — Workshop–Gardens 3-Pile Rush (Multi-Kingdom Architecture)

**Frozen Kingdom #2 (17 cards):** Basic 7 + Workshop, Cellar, Harbinger, Merchant, Vassal, Village, Poacher, Smithy, Gardens, Market (replaces Chapel & Festival; Gardens starts with 8 copies in 2P).
**Architecture upgrade:** Separated global `Card::id()` from active 17-pile `GameState.board`, added `PendingEffect::GainCard { max_cost }`, upgraded `DominionTransformer` to permutation-equivariant `card_id_emb` (`vocab=64`, `pile_feat_dim=31`, `global_feat_dim=28`), and fixed `eval_policy.py` to default to greedy (`deterministic=True`).
**Frozen Confirmation Baselines (500 fresh pairs, `seed 5_000_000`, `data/calibration_report_kingdom2.json` — PASSED `>55% CI low` gate):**
- `Workshop-Gardens Rush vs Big Money`: **70.00%** `[67.40%, 72.60%]` (`W/L/D = 696/296/8`, `0` trunc, `53.8 vs 46.8` avg VP)
- `Workshop-Gardens Rush vs Big Money + Smithy`: **65.40%** `[62.46%, 68.34%]` (`W/L/D = 647/339/14`, `0` trunc, `51.7 vs 48.8` avg VP)
- `Big Money + Smithy vs Big Money`: **72.85%** `[70.31%, 75.39%]` (`0` trunc)
- Kingdom #1 parity re-verified bit-exact (`85.45%` / `59.90%` / `72.85%`).

## Kingdom #2 Run 1 — Exploring Starts + 80/20 Past-Checkpoint Pool (`runs/k2_exp1_pool_seed1`)
- **Setup:** Seed 1, fresh from update 0 on Apple M5 MPS (`3` hours / `180.1m`, `fp32`, `256` envs, `32,768` steps/update, `mb=1024`), exact Experiment 3 recipe (`--random-opening-prob 0.5`, `--opening-ent-coef 0.05`, `--opening-turns 2`, `--past-opponent-prob 0.2`, `--snapshot-every 50`, `--max-pool-size 32`), greedy (`deterministic=True`) eval every 30m.
- **Totals:** `1,304` updates, `344,786` games, **`0` truncations**, `26` pool snapshots (`3,872` dec/s, `26.6` games/s steady-state; `20.7%` rollout / `79.3%` update).
- **Checkpoints (50 pairs/bot, greedy `argmax`):**

| Time | Update | Games | vs. Big Money | vs. BM + Smithy | vs. Workshop–Gardens Rush | Turn-1 Openings (`$2 / $3 / $4 / $5`) |
|---|---:|---:|---:|---:|---:|---|
| 30m | 233 | 78,917 | `83.0%` `[75.4%, 90.6%]` | `65.0%` `[56.3%, 73.7%]` | `89.0%` `[83.2%, 94.8%]` | Pass 76%, Copper 21% / Workshop 90% / Workshop 79% / Market 94% |
| 60m | 460 | 147,016 | `82.5%` `[75.5%, 89.5%]` | `75.0%` `[67.1%, 82.9%]` | `97.0%` `[93.7%, 100%]` | Copper 44%, Pass 41% / Workshop 86% / Workshop 60%, Silver 35% / Market 99% |
| 90m | 683 | 206,533 | `91.0%` `[85.6%, 96.4%]` | `72.5%` `[63.7%, 81.3%]` | `90.0%` `[83.7%, 96.3%]` | Pass 90%, Cellar 8% / Workshop 74%, Silver 26% / Workshop 60%, Silver 30% / Market 98% |
| 120m | 901 | 263,026 | `83.5%` `[76.7%, 90.3%]` | `72.0%` `[64.5%, 79.5%]` | `90.0%` `[84.6%, 95.4%]` | Pass 65%, Cellar 29% / Workshop 100% / Workshop 73%, Silver 13%, Poacher 13% / Market 80% |
| 150m | 1125 | 311,244 | `90.5%` `[85.1%, 95.9%]` | **`77.0%`** `[69.0%, 85.0%]` | `95.0%` `[90.8%, 99.2%]` | Cellar 63%, Pass 36% / Workshop 96% / Workshop 38%, Silver 35%, Poacher 27% / Market 97% |
| 180m | 1304 | 344,786 | `90.0%` `[84.4%, 95.6%]` | `70.5%` `[61.5%, 79.5%]` | `93.0%` `[88.1%, 97.9%]` | Pass 65%, Cellar 32% / Workshop 100% / Workshop 88%, Poacher 10% / Market 72%, Workshop 26% |

- **Fresh 500-pair confirmations (1,000 games/bot, `seed 80M–82M`, greedy `argmax`, `0` trunc):**
  - **`ckpt_upd01125.pt` (150m):** BM **`89.70%`** `[87.86%, 91.54%]` (`892/98/10`) | BMS **`77.95%`** `[75.53%, 80.37%]` (`766/207/27`) | Gardens Rush **`92.40%`** `[90.79%, 94.01%]` (`921/73/6`).
  - **`ckpt_upd01304.pt` (180m):** BM **`91.00%`** `[89.22%, 92.78%]` (`905/85/10`) | BMS **`67.45%`** `[64.68%, 70.22%]` (`661/312/27`) | Gardens Rush **`89.80%`** `[87.97%, 91.63%]` (`895/99/6`).
- **Head-to-head progression (50 pairs = 100 games, greedy):** `upd1125 vs upd460 = 58.5%` (`56–39–5`), `upd1304 vs upd460 = 59.0%` (`56–38–6`), `upd1304 vs upd1125 = 47.5%` (`45–50–5`).
- **Conclusion:** Decisively confirms that the exact same pure self-play recipe generalizes to the opposite Dominion archetype—discovering a **Workshop–Market–Harbinger–Gardens hybrid** that uses Workshop and Market's extra Buys to stack 6–8 Gardens + free Copper/Estate bloat to ~45–55 cards (`4–5 VP/Gardens`), steals Gardens early to starve pure Village–Smithy–Workshop rushers, and closes games via 3-pile endings (`Estate/Duchy/Gardens` or `Estate/Village/Gardens`).

---

# Joint Multi-Kingdom Test — K1 + K2 (50/50) + Cosine LR + EMA (`runs/joint_k1k2_ema_seed1`)

- **Setup:** Seed 1, `3` hours (`180.2m`) on Apple M5 MPS (`fp32`, `256` envs = `128` K1 + `128` K2 alternating 50/50, `32,768` steps/update, `mb=1024`), `--lr 3e-4 --lr-end 5e-5` (cosine decay), `--ema-decay 0.99 --ema-start-upd 100`, `--random-opening-prob 0.5`, `--opening-ent-coef 0.05`, `--past-opponent-prob 0.2 --snapshot-every 50`.
- **Totals:** `907` updates, `295,808` total games (~`148k` per kingdom), `5` truncations (`0.002%`), `18` pool snapshots (`2,738` dec/s, `24.7` games/s steady-state).
- **Checkpoints (50 pairs/bot, greedy `argmax`, Live / EMA):**

| Time | Games | K1 BM (L/E) | K1 BMS (L/E) | K1 Engine (L/E) | K2 BM (L/E) | K2 BMS (L/E) | K2 Gardens (L/E) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 30m | 58k | 76.0 / 74.0 | 51.0 / 51.0 | 38.0 / 40.0 | 82.0 / **94.0** | 62.0 / **77.5** | 86.5 / **92.0** |
| 60m | 111k | 74.0 / 80.0 | 51.5 / 52.0 | 34.5 / 30.0 | 78.0 / **92.5** | 71.0 / **76.0** | 76.5 / **90.0** |
| 90m | 164k | 70.0 / 84.5 | 53.5 / 54.0 | 40.0 / 35.0 | 86.0 / **92.0** | 71.5 / **75.5** | 89.5 / **89.0** |
| 120m | 213k | 78.0 / 72.5 | 56.5 / 57.5 | 30.5 / 31.0 | 84.0 / **92.0** | 73.5 / **75.0** | 91.0 / **91.0** |
| 150m | 256k | **84.0** / 71.0 | 56.5 / 55.5 | 39.5 / 35.0 | 92.0 / **93.0** | **82.0** / 68.0 | **97.0** / 89.5 |
| 180m | 296k | 73.5 / 73.5 | 52.5 / **58.0** | 35.0 / 35.0 | 88.5 / **94.0** | 75.0 / **76.5** | 88.5 / **91.0** |

- **Turn-1 openings at 180m (same shared `421K`-param weights):**
  - **K1:** `$2 Chapel 89%` | `$3 Silver 100%` | `$4 Smithy 95%` | `$5 Market 80%, Smithy 9%, Poacher 7%`
  - **K2:** `$2 Cellar 80%` | `$3 Workshop 99%` | `$4 Workshop 88%, Poacher 11%` | `$5 Market 95%`
- **Conclusions:**
  1. **EMA + cosine LR eliminated the late-run oscillation:** K2 EMA scores held rock-steady (`94% / 76.5% / 91%`) through all 3 hours (`kl` cooled smoothly from `0.025 → 0.007`), beating our single-kingdom K2 180m checkpoint (`91% / 67.5% / 89.8%`).
  2. **Clean board-conditioned switching with zero interference:** One `421K` card-ID Transformer cleanly plays opposite openings (`89% Chapel / 100% Silver / 95% Smithy` on K1 vs. `80% Cellar / 99% Workshop / 88% Workshop` on K2).
  3. **K1 reached the exact pre-breakout threshold (`$2 Chapel 89%`, `$5 Market 80%`) in half as many K1 games (`148k` vs `302k` in Exp 3)**, likely benefiting from shared Market/Poacher experience on K2—but cosine LR decayed down to `5e-5` right before K1 finished breaking out of BMS into its Chapel engine. Lesson for random kingdoms: hold LR flat during discovery and anneal only in the final ~30–40% of training.

---

# Full 26-Card Base Set (2nd Edition) — Modal L40S Runs

**Simulator & split:** All 33 Base 2E cards (7 Basic + 26 Kingdom, including Attacks/Reactions `Moat, Bureaucrat, Militia, Bandit, Witch` and complex cards `Sentry, Throne Room, Library, Mine, Remodel, Moneylender, Council Room, Laboratory, Artisan`). 18-action pointer interface (`pile_feats: [B, 17, 37]`, `global_feats: [B, 45]`). Strictly disjoint 99% `random_train` (~5.26M boards) vs. 1% untouched `random_test` (~53k boards).
**Architecture:** 4-layer Pre-LN SDPA Transformer (`d=256, H=8, L=4, ffn=1024`, **`3,231,235` params**, `12.9 MB` fp32, `0.84 ms`/move on M5 CPU).

## Modal Run 1 — 1h L40S Benchmark (`bench_l40s_d256L4_seed1`, pre-optimization)
- **Setup:** 60.3m on 1× L40S (~$2.32), legacy `nn.TransformerEncoderLayer`, `mb=2048`, `epochs=4`, flat `lr=3e-4`, `1024` envs, `65,536` steps/upd.
- **Result:** `723` updates, `478,739` games (`0` trunc), `12,742 dec/s` (`122.2 g/s`, `25.7%` roll / `74.3%` upd), hot `kl ≈ 0.038`. 60m EMA: `rand_dev` `76.0/70.0%`, `fg` `85.0/85.0%`, `k2` `83.5/62.0/70.5%`, `k1` `74.5/46.0/27.5%`.

## Modal Run 2 — Full 10-Hour L40S Optimized Run (`runs/modal_base2e_3m_seed1`)
- **Optimizations:** Custom fused-QKV SDPA block, removed per-minibatch `.item()` GPU syncs, `AdamW(fused=True)`, `mb=4096`, `epochs=3`, `lr=2e-4` flat for 60% then cosine → `2e-5`, `ema=0.995`, GPU OpponentPool (`k=2`, refreshed every 8 rollouts). Boosted steady-state throughput **+42%** (`17,750 dec/s`, `roll=0.95s / upd=2.76s`) and calmed `kl` to `0.006–0.011`.
- **Saved final checkpoint (`latest.pt`):** **`upd 9475`**, **`4,300,424` games**, **`625,350,653` decisions**, **`163` truncations (`0.0038%`)**, `9.86h` training time (stopped at `10.13h` / `4.39M` games at end of `$30` Modal free credit).
- **200-Pair (400 greedy games/matchup, `0` truncations across 11,200 games) Untouched Held-Out & Preset Confirmation (`runs/modal_base2e_3m_seed1/heldout_eval_200p.json`):**

| Suite / Matchup | Live (200 pairs) | EMA (200 pairs) | EMA 95% CI | Avg Turns |
|---|---:|---:|---|---:|
| **`rand_test` (untouched held-out) vs. Big Money** | **90.9%** | **90.5%** | `[87.7%, 93.3%]` | 18.8 |
| **`rand_test` (untouched held-out) vs. BM + Best Action** | **80.1%** | **77.5%** | `[73.5%, 81.5%]` | 19.3 |
| **`k1` vs. Big Money** | **94.9%** | **93.9%** | `[91.6%, 96.2%]` | 15.0 |
| **`k1` vs. Big Money + Smithy** | 70.0% | **74.2%** | `[70.1%, 78.4%]` | 14.4 |
| **`k1` vs. Calibrated Festival Engine** | 75.1% | **78.1%** | `[74.3%, 81.9%]` | 13.9 |
| **`k2` vs. Big Money** | 79.6% | **82.0%** | `[78.3%, 85.7%]` | 17.8 |
| **`k2` vs. Big Money + Smithy** | **66.6%** | 65.0% | `[60.9%, 69.1%]` | 18.1 |
| **`k2` vs. Calibrated Workshop–Gardens Rush** | **76.4%** | 74.6% | `[70.4%, 78.9%]` | 23.1 |
| **`first_game` vs. Big Money** | 79.0% | **79.6%** | `[75.7%, 83.6%]` | 19.6 |
| **`first_game` vs. BM + Best Action** | **89.2%** | 88.1% | `[85.0%, 91.2%]` | 19.3 |
| **`attack_engine` vs. Big Money** | 98.8% | **99.6%** | `[99.1%, 100.0%]` | 20.9 |
| **`attack_engine` vs. BM + Best Action** | **95.5%** | 93.9% | `[91.5%, 96.2%]` | 20.5 |
| **`full_coverage` (no Chapel/Village) vs. Big Money** | 68.0% | **72.2%** | `[68.1%, 76.4%]` | 17.0 |
| **`full_coverage` (no Chapel/Village) vs. BM + Best Action** | 49.5% | **53.8%** | `[49.4%, 58.1%]` | 16.1 |

- **Takeaways:**
  1. **Strong general Base Set 2E mastery from pure self-play within `$30`:** Crushes unseen held-out random kingdoms (`90.9%` vs. Big Money, `80.1%` vs. Big Money + Best Action), beats our hand-tuned K1 Festival Engine (`78.1%` EMA — stronger than our earlier single-kingdom K1 specialist!), beats K2 Gardens Rush (`76.4%`), and goes `398–1–1` (`99.6%`) on `attack_engine`.
  2. **Clear remaining headroom for scaling/search:** On `full_coverage` (a tricky no-Chapel, no-Village board of `Bureaucrat, Moneylender, Remodel, Throne Room, Council Room, Lab, Library, Mine, Sentry, Artisan`), the agent is only slightly ahead of `BigMoneyBest` (`53.8%` EMA), pointing to where further self-play scale (e.g., on DGX Spark) and/or play-time search can add real strength.

---

## External Published-Bot Benchmark — Unmodified `techmatt/Provincial` (`runs/modal_base2e_3m_seed1/provincial_bench/results.json`)

- **Setup:** Compiled unmodified `techmatt/Provincial` (`DominionDLL`) on macOS (`benchmarks/provincial/provincial_cli`, zero edits to Dominion card/game/AI logic; only macOS types + lock-free PRNG + `std::thread` shim). Verified bit-for-bit observation parity (`max_abs_diff == 0.0` across 2,518 decisions covering all 19 shared Base 1E/2E cards, `known_top`, and `set_aside`) and an end-to-end sanity check vs. Provincial's Big Money on `attack_engine` (`100.0%` over 25 pairs).
- **Protocol:** Sampled **20 strictly untouched `random_test` boards** (`board_seed=20261217`) from the 19 shared Base 1E/2E cards (every card appearing 6–15 times) plus `attack_engine` separately. Evolved a fresh board-specific Provincial champion per kingdom under standard random shuffles (`32` generations × `2` independent chambers with a 20,000-game inter-chamber playoff; evolved menus beat Provincial's Big Money `71.1%–96.2%`). Played **100 seat-swapped pairs (200 greedy games) per board** inside Provincial's unmodified engine for both Live and EMA weights (`8,400` total games, **`0` truncations**).
- **Headline Results:**
  - **Untouched `random_test` (20 boards, 4,000 games each):**
    - **EMA:** **`59.65% ± 6.41%`** (95% CI across boards `[53.24%, 66.06%]`, median `53.5%`, **15–0–5** boards W/T/L, Seat 0 `66.7%`, Seat 1 `52.6%`)
    - **Live:** **`59.23% ± 6.50%`** (95% CI across boards `[52.72%, 65.73%]`, median `56.4%`, **13–1–6** boards W/T/L)
  - **`attack_engine` (preset, 200 games each):** **EMA `87.0%`** `[82.3%, 91.7%]` (`173–2–25`), **Live `83.5%`** `[78.6%, 88.4%]` vs. Provincial's evolved `chapel+witch+lab+village+market` menu (`vs BM 92.8%`).
  - **Per-board EMA distribution (20 untouched boards):** 8 statistically significant wins (95% CI strictly > 50%: `97.8%`, `79.5%`, `79.5%`, `74.2%`, `73.5%`, `67.5%`, `62.5%`, `61.3%`), 11 statistical ties (`45.8%–55.2%`), and only **1 statistically significant loss** (`rand_test_19`: `41.5%` `[36.1%, 46.9%]` vs. Provincial's `library@1|festival@6|militia@1|market@1|cellar@5`).
- **Interpretation & Caveats:**
  - Zero-shot `<1 ms`/move self-play policy beats a board-specialized coevolutionary champion (which runs millions of practice games per kingdom) by `+9.7%` across unseen boards, winning even from Seat 1 (`52.6%`).
  - Largest margins (`73–98%`) occur on engine/trashing/attack boards (both where Provincial failed to include Chapel in its menu, e.g. `rand_test_04`, and where Provincial *did* include Chapel/Witch/Lab, e.g. `attack_engine` `87.0%` and `rand_test_06` `73.5%`).
  - Tightest/losing boards (`rand_test_19` `41.5%`, `rand_test_17` `45.8%`, `rand_test_03` `47.5%`) are slower money-hybrid boards featuring `Library`, `Council Room`, `Remodel`, and `Militia` with no Chapel/Village engine — matching the earlier `full_coverage` diagnostic.
  - Scope limitation: Provincial only covers the 19 cards shared by Base 1st and 2nd Edition (excluding `Harbinger, Merchant, Vassal, Poacher, Bandit, Sentry, Artisan`).

