# Learning Dominion through self-play

A single agent learned to play two-player Dominion (Base Set, second edition) over 4.3 million games of self-play. It won more games than [Provincial](https://github.com/techmatt/Provincial) on **15 of 20 new combinations of cards**.

Provincial optimized a buying strategy for each combination. The same trained agent played all 20 without further training.

| Player | Wins | Draws | Losses | Score |
|---|---:|---:|---:|---:|
| Provincial | 1,556 | 116 | 2,328 | 40.35% |
| **Self-play agent** | **2,328** | 116 | 1,556 | **59.65%** |

Each player went first in half of the 4,000 games. A win earns one point and a draw earns half a point.

[About](ABOUT.md) · [Experiment log](EXPERIMENTS.md) · [Match results](runs/modal_base2e_3m_seed1/provincial_bench/results.json)

## Check the results

Recalculate the scores from the published match records using only Python’s standard library.

```bash
git clone https://github.com/mhaseliu/dominion-rl-bot.git
cd dominion-rl-bot
python3 python/check_results.py
```

## Run locally

The [Rust simulator](src/engine.rs) supports all 26 Kingdom cards. The [PyTorch model](python/model.py) uses a Transformer to score legal moves and estimate the value of the position. It trains with [proximal policy optimization](python/train_ppo.py) (PPO).

[Setup and training instructions](docs/running.md) cover a short CPU run, GPU training and evaluation. The repository includes the [Provincial strategies](runs/modal_base2e_3m_seed1/provincial_bench/champions.json) and evaluation records. The trained weights are not included.

With Rust installed, run `cargo run --release -- serve` and open [the local app](http://127.0.0.1:7878/). It supports multiplayer games, scripted bots and replays. Use the Python evaluation code to test a trained checkpoint.

## Credits

I proposed using PPO, outlined the model architecture and suggested testing against Provincial. I used Gemini Carbon to write all the code for the original experiment.
