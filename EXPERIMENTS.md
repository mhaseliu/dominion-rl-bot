# Dominion self-play experiments

Can a single agent handle new combinations of familiar cards? The test used one trained agent and 20 opponents, each optimized for a different combination. After 20 million games of self-play, the agent scored **80.01%** across 4,000 games and finished ahead on **19 of 20 combinations** — up from **59.65%** and **15 of 20** in the earlier 4.3-million-game run.

A *kingdom* is the set of ten card piles that vary from game to game. All scores below give one point for a win and half a point for a draw.

## Test against Provincial

The training simulator supports 26 Kingdom cards from the second edition of the Base Set. [Provincial](https://github.com/techmatt/Provincial) supports 19 of those cards. The [sampler](python/provincial_bridge.py#L131-L148) drew 20 distinct kingdoms from the held-out combinations of those 19 cards, using seed `20261217`.

Provincial evolved a buying strategy for each kingdom over 32 generations in two independent populations. Both runs played those exact same 20 strategies in Provincial’s engine, without further training or search. Each of 100 pairs per kingdom used the same starting seed with the players swapping seats.

| Run and model weights | Wins | Draws | Losses | Score | Kingdoms ahead / tied / behind |
|---|---:|---:|---:|---:|---:|
| **20M run — EMA** | **3,168** | **65** | **767** | **80.01%** | **19 / 0 / 1** |
| 20M run — Latest update | 3,149 | 59 | 792 | 79.46% | 18 / 0 / 2 |
| 4.3M run — EMA | 2,328 | 116 | 1,556 | 59.65% | 15 / 0 / 5 |
| 4.3M run — Latest update | 2,303 | 132 | 1,565 | 59.23% | 13 / 1 / 6 |

The README reports the 20M exponential moving average (EMA) model, which won 79.2% of games outright (exact score 80.0125%).

On the 20M run, scores across the 20 kingdoms had a median of 83.0% and ranged from 43.0% to 100.0%. On the closest kingdom the agent won 99 games, drew 4 and lost 97. The approximate 95% confidence interval for the mean was **72.8% to 87.3%** (up from **53.2% to 66.1%** on the 4.3M run), using the 20 kingdoms as the units of comparison. This interval measures variation across kingdoms for one trained model.

Compared with the 4.3M run, the 20M EMA model improved on 19 of 20 kingdoms (mean gain +20.4 points; 95% CI +13.4 to +27.3). Gains held on both the 9 kingdoms with Witch (68.1% to **86.5%**) and the 11 kingdoms without Witch (52.8% to **74.7%**). The only loss was `rand_test_13` (43.0%, a Witch and Militia kingdom with no Chapel or Village).

The fixed `attack_engine` preset was a separate check. The 20M EMA model scored **98.0%** over 200 games there (196 wins, 0 draws, 4 losses; up from 87.0% on the 4.3M run). Those games are excluded from the table.

[20M match records](runs/gb10_base2e_3m_20m_seed2/provincial_bench/results.json) · [4.3M match records](runs/modal_base2e_3m_seed1/provincial_bench/results.json) · [Provincial strategies](runs/modal_base2e_3m_seed1/provincial_bench/champions.json) · [Recalculate the scores](python/check_results.py)

## Training across kingdoms

The [simulator](src/card.rs#L227-L282) reserves about 1% of the possible ten-card combinations for testing. The split depends on which cards are present, so changing their order cannot move a kingdom between splits.

The [Transformer](python/model.py) processes one token per pile and one for the overall position. Each pile’s score depends on its identity, the player’s cards and the other piles. Reordering the piles [reorders their scores](tests/test_phase3_pipeline.py#L448-L469) and leaves the estimated value of the position unchanged.

Both runs used the exact same 3.23M-parameter architecture. The 20M run trained from scratch with a game-indexed exploration schedule that kept the learning rate, entropy bonus and random-opening rate flat for the first 10 million games, then cosine-annealed all three through 20 million games.

| Setting | 4.3M run (`modal_base2e_3m_seed1`) | 20M run (`gb10_base2e_3m_20m_seed2`) |
|---|---|---|
| Model | 3,231,235 parameters, 4 layers, 8 heads, width 256 | Same |
| Training | PPO with self-play + past pool (20%), seed 1 | Same + flat-then-cosine exploration schedule, seed 2 |
| Experience | 4,300,424 games, 625,350,653 decisions, 163 cut short | 20,000,041 games, 4,220,783,516 decisions, 401 cut short |
| Compute | 9.86 hours on one NVIDIA L40S | 117.10 hours on one NVIDIA GB10 |
| Saved update | 9,475 | 63,951 |

In direct head-to-head play across 1,000 held-out 26-card games (500 seat-swapped pairs), the 20M EMA model scored **74.6%** against the 4.3M EMA model (726 wins, 38 draws, 234 losses, 2 cut short; 95% CI 72.1% to 77.1%, about +187 Elo), and scored **82.2% to 97.2%** across the five preset kingdoms.

On random held-out kingdoms drawn from the full 26-card pool (400 games per matchup in the Rust simulator), the 20M EMA model scored **96.1%** against Big Money and **89.8%** against Big Money + Best Action (up from 90.5% and 77.5% on the 4.3M run). On the five fixed presets, it scored **93.9%** vs. the scripted engine (`kingdom1`), **91.2%** vs. Gardens rush (`kingdom2`), **99.6%** on First Game, **99.5%** on `attack_engine`, and **79.9%** on `full_coverage` (Live: 82.0%; up from 53.8%). Card adoption widened substantially (`Remodel`, `Throne Room`, `Library`, `Smithy` and `Moneylender` all became regularly played), though `Council Room` and `Artisan` remain rarely bought.

[20M scripted results](runs/gb10_base2e_3m_20m_seed2/heldout_eval_200p.json) · [20M vs. 4.3M head-to-head](runs/gb10_base2e_3m_20m_seed2/h2h_vs_modal_ema.json) · [4.3M scripted results](runs/modal_base2e_3m_seed1/heldout_eval_200p.json) · [Training and evaluation commands](docs/running.md)

## Earlier experiments

The first [pilot](PLAN.md) used one fixed kingdom. The agent quickly settled on buying Silver and Smithy. The next run randomized each player’s first two purchases in half the games to encourage other openings. Later in the same run it lost much of its advantage against a fast opponent while remaining competitive against the Festival bot.

| Training time | vs. Big Money + Smithy | vs. Festival |
|---|---:|---:|
| 90 minutes | 71.9% | 73.4% |
| 120 minutes | 26.5% | 71.0% |

These checks used the highest-scoring legal move in 400 games per matchup. Earlier evaluations sampled moves, which made results sensitive to how much the agent explored.

In a separate run, 20% of games paired the agent with an earlier version of itself. Scores against Big Money + Smithy were 66.5%, 62.3% and 53.5% at 150, 210 and 240 minutes. Each run used one seed, so the comparison is exploratory.

A second kingdom favored a Workshop–Gardens rush. At 150 minutes the agent scored 92.4% against that scripted strategy in 1,000 games. The next run trained one model on both kingdoms. The final run used random combinations.

[First kingdom calibration](data/calibration_report.json) · [Second kingdom calibration](data/calibration_report_kingdom2.json) · [Original training notes](https://github.com/mhaseliu/dominion-rl-bot/blob/805f7f491d21ec6599528e933915a1faba6f60a9/EXPERIMENTS.md)
