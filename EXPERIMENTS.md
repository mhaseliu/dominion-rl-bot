# Dominion self-play experiments

Can a single agent handle new combinations of familiar cards? The test used one trained agent and 20 opponents, each optimized for a different combination. The agent scored **59.65%** across 4,000 games and finished ahead on **15 of 20 combinations**.

A *kingdom* is the set of ten card piles that vary from game to game. All scores below give one point for a win and half a point for a draw.

## Test against Provincial

The training simulator supports 26 Kingdom cards from the second edition of the Base Set. [Provincial](https://github.com/techmatt/Provincial) supports 19 of those cards. The [sampler](python/provincial_bridge.py#L131-L148) drew 20 distinct kingdoms from the held-out combinations of those 19 cards, using seed `20261217`.

Provincial evolved a buying strategy for each kingdom over 32 generations in two independent populations. The same Transformer played all 20 strategies in Provincial’s engine, without further training or search. Each of 100 pairs per kingdom used the same starting seed with the players swapping seats.

| Model weights | Wins | Draws | Losses | Score | Kingdoms ahead / tied / behind |
|---|---:|---:|---:|---:|---:|
| Exponential moving average (EMA) | 2,328 | 116 | 1,556 | **59.65%** | 15 / 0 / 5 |
| Latest update | 2,303 | 132 | 1,565 | 59.225% | 13 / 1 / 6 |

The two rows use the same training run. The README reports the EMA model, which won 58.2% of games outright.

Scores varied substantially by kingdom. The median was 53.5%, with a range of 41.5% to 97.75%. On the closest kingdom the agent won 96 games, drew 9 and lost 95. The approximate 95% confidence interval for the mean was **53.2% to 66.1%**, using the 20 kingdoms as the units of comparison. This interval measures variation across kingdoms for one trained model.

The fixed `attack_engine` preset was a separate check. The EMA model scored 87.0% over 200 games there. Those games are excluded from the table.

[Match records](runs/modal_base2e_3m_seed1/provincial_bench/results.json) · [Provincial strategies](runs/modal_base2e_3m_seed1/provincial_bench/champions.json) · [Recalculate the scores](python/check_results.py)

## Training across kingdoms

The [simulator](src/card.rs#L227-L282) reserves about 1% of the possible ten-card combinations for testing. The split depends on which cards are present, so changing their order cannot move a kingdom between splits.

The [Transformer](python/model.py) processes one token per pile and one for the overall position. Each pile’s score depends on its identity, the player’s cards and the other piles. Reordering the piles [reorders their scores](tests/test_phase3_pipeline.py#L448-L469) and leaves the estimated value of the position unchanged.

| Setting | Evaluated checkpoint |
|---|---|
| Model | 3,231,235 parameters, 4 layers, 8 heads, width 256 |
| Training | PPO with current and earlier versions of the agent, seed 1 |
| Experience | 4,300,424 games, 625,350,653 decisions, 163 games cut short |
| Compute | 9.86 hours on one NVIDIA L40S |
| Saved update | 9,475 in `modal_base2e_3m_seed1` |

On random held-out kingdoms drawn from the full 26-card pool, the EMA model scored **90.5%** against Big Money and **77.5%** against Big Money + Best Action. Each matchup used 400 games in the Rust simulator.

[Scripted opponent results](runs/modal_base2e_3m_seed1/heldout_eval_200p.json) · [Training and evaluation commands](docs/running.md)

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
