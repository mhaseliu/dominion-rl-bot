# Learning Dominion through self-play

Can one agent play a new combination of cards as well as a bot that practices on it first?

## How the agent plays

In Dominion, players build their decks by buying cards. Ten of the available card piles vary from game to game. A Transformer scores the legal moves using the cards on the table and the current game state. The agent chooses the highest-scoring move.

## Training

The agent played 20 million games against itself and earlier versions of itself. It learned from wins, draws and losses using proximal policy optimization (PPO).

## Test results

[Provincial](https://github.com/techmatt/Provincial) developed a separate buying strategy for each of 20 combinations excluded from training. The same agent played all 20 without further training. Each player went first 100 times per combination.

| Player | Wins | Draws | Losses | Score |
|---|---:|---:|---:|---:|
| Provincial | 767 | 65 | 3,168 | 19.99% |
| **Self-play agent** | 3,168 | 65 | 767 | **80.01%** |

Across 4,000 games, the agent won more often on **19 of 20 combinations**. Each draw counts as half a win.

[Experiment log](EXPERIMENTS.md) · [Test results (JSON)](runs/gb10_base2e_3m_20m_seed2/provincial_bench/results.json) · [Credits](README.md#credits)
