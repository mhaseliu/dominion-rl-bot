# Dominion self-play pilot

The first experiment asked whether an agent could learn to build and play a deck on one fixed kingdom. This was the starting plan. The [experiment log](EXPERIMENTS.md) covers the later model and the test against Provincial.

## Fixed kingdom

Use Chapel, Cellar, Harbinger, Merchant, Vassal, Village, Poacher, Smithy, Festival and Market alongside the seven basic piles. Both players automatically play their Treasures when the buy phase starts.

Check that the [simulator](tests/phase1_rules.rs) preserves card counts, handles nested card effects and reproduces games from a seed and action log. Changing a private choice should leave the opponent’s observation unchanged whenever the public information stays the same.

## Baselines

Compare three scripted opponents over 500 pairs of games per matchup. Swap seats within each pair and use the same starting seed.

| Opponent | What it tests |
|---|---|
| Big Money | Can the agent beat a player that buys Treasures and victory cards? |
| Big Money + Smithy | Can it keep up when that player also draws extra cards? |
| Chapel–Festival–Smithy | Can it compete against a deck that removes weak cards and chains actions? |

Use 200 saved midgames to separate two questions. Can the agent build a useful deck from its starting cards? Can it play one that is already partly built?

[Calibration results](data/calibration_report.json) · [Saved positions](data/saved_midgames.json)

## Learning and evaluation

Start with a two-layer Transformer and PPO self-play. Give the agent +1 for a win, 0 for a draw and −1 for a loss. Reserve scripted opponents for evaluation.

If the agent can play a strong deck but rarely builds one, vary the opening purchases. Once it competes with all three bots, test a second kingdom that favors a different strategy. Then train across random kingdoms and evaluate on combinations excluded from training.

[Original pilot plan](https://github.com/mhaseliu/dominion-rl-bot/blob/805f7f491d21ec6599528e933915a1faba6f60a9/PLAN.md)
