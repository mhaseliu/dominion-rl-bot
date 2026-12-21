# Learning Dominion through self-play

Can one agent play a new combination of cards as well as a bot that practices on it first?

## How the agent plays

In Dominion, players build their decks by buying cards. Ten of the available card piles vary from game to game. A Transformer scores the legal moves using the cards on the table and the current game state. The agent chooses the highest-scoring move.

## Training

The agent played 4.3 million games against itself and earlier versions of itself. It learned from wins, draws and losses using proximal policy optimization (PPO).

## Test results

[Provincial](https://github.com/techmatt/Provincial) developed a separate buying strategy for each of 20 combinations excluded from training. The same agent played all 20 without further training. Each player went first 100 times per combination.

| Player | Wins | Draws | Losses | Score |
|---|---:|---:|---:|---:|
| Provincial | 1,556 | 116 | 2,328 | 40.35% |
| **Self-play agent** | 2,328 | 116 | 1,556 | **59.65%** |

Across 4,000 games, the agent won more often on **15 of 20 combinations**. Each draw counts as half a win.

[Experiment log](EXPERIMENTS.md) · [Test results (JSON)](runs/modal_base2e_3m_seed1/provincial_bench/results.json) · [Credits](README.md#credits)
