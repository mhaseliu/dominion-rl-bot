# Dominion Self-Play RL

A reinforcement learning agent for 2-player **Dominion (Base Set, 2nd Edition)** trained entirely from self-play — no scripted opponents during training, no human game logs, and no test-time search.

The repository includes a fast Rust simulator covering all 26 Base Set 2E Kingdom cards, a batched Python/PyO3 PPO training stack, a local web UI, and an automated evaluation bridge to unmodified [Provincial](https://github.com/techmatt/Provincial).

## Results

Trained for **10 hours** (~4.3M random 26-card games) on a single NVIDIA L40S GPU (~$30 compute). The resulting 3.2M-parameter Transformer plays any unseen Base Set board zero-shot in **<1 ms per move** on CPU.

### Against `techmatt/Provincial`

Evaluated inside unmodified Provincial's C++ engine across **20 untouched held-out boards** (drawn from the 19 cards shared by Base 1st and 2nd Edition) plus `attack_engine`. For each board, Provincial evolved a board-specific champion over 32 generations × 2 chambers before playing 100 seat-swapped pairs (200 greedy games):

| Benchmark | EMA Win Rate | 95% CI | Record |
|---|---:|---|---|
| **20 held-out boards** *(4,000 games)* | **59.7%** | `[53.2%, 66.1%]` | 15W – 0T – 5L across boards |
| **`attack_engine` preset** *(200 games)* | **87.0%** | `[82.3%, 91.7%]` | 173W – 2D – 25L |

- Biggest gains appear on interactive and cursing boards (`68.1%` on `Witch` boards); quieter money-hybrid boards are closer (`52.8%` on non-`Witch` boards).
- Zero truncated games across all 8,400 games.

### Internal 26-Card Benchmarks

200 seat-swapped pairs (400 greedy games) per matchup, zero truncations across 11,200 games:

| Board | Opponent | EMA Win Rate | 95% CI |
|---|---|---:|---|
| **Held-out random 26-card** | Big Money | **90.5%** | `[87.7%, 93.3%]` |
| **Held-out random 26-card** | Big Money + Best Action | **77.5%** | `[73.5%, 81.5%]` |
| `k1` *(engine board)* | Calibrated Festival Engine | **78.1%** | `[74.3%, 81.9%]` |
| `k2` *(rush board)* | Calibrated Workshop–Gardens | **74.6%** | `[70.4%, 78.9%]` |
| `first_game` | Big Money + Best Action | **88.1%** | `[85.0%, 91.2%]` |
| `attack_engine` | Big Money + Best Action | **93.9%** | `[91.5%, 96.2%]` |
| `full_coverage` *(no Chapel/Village)* | Big Money + Best Action | **53.8%** | `[49.4%, 58.1%]` |

See [EXPERIMENTS.md](EXPERIMENTS.md) for training curves, ablations, Live vs. EMA comparisons, and all 21 per-board Provincial results.

## Architecture

- **Rust Engine (`src/`, `pyext/`):** Full Base Set 2E rules with strict card conservation, legal-only observations (zero hidden-info leakage), and a disjoint 99% train / 1% held-out test split over all 5.3 million kingdoms.
- **Model (`python/model.py`):** 4-layer Transformer (`d=256`, 8 heads, 3.23M parameters) operating over the 17 active Supply piles plus global game state, with a permutation-invariant pointer action head.
- **Training (`python/train_ppo.py`, `python/rollout.py`):** Vectorized PPO self-play with EMA weights and a GPU-resident historical opponent pool.

## Quickstart

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
maturin develop --release -m pyext/Cargo.toml
```

### Run Tests

```bash
cargo test
PYTHONPATH=. pytest -v tests/test_phase3_pipeline.py
```

### Train

```bash
# Local PPO training
PYTHONPATH=. python -m python.train_ppo --kingdom random_train --run-dir runs/local_test

# Cloud GPU training on Modal
modal run modal_train.py --mode train --run-name base2e_3m_seed1 --hours 10
```

### Evaluate

```bash
# Internal 26-card benchmark suite
PYTHONPATH=. python -m python.eval_heldout \
  --checkpoint runs/modal_base2e_3m_seed1/checkpoints/latest.pt \
  --suite all --pairs 200

# External techmatt/Provincial benchmark (macOS)
git clone --depth 1 https://github.com/techmatt/Provincial.git /tmp/Provincial
benchmarks/provincial/build.sh /tmp/Provincial
PYTHONPATH=. pytest -v tests/test_provincial_parity.py
PYTHONPATH=. python -m python.provincial_bridge \
  --checkpoint runs/modal_base2e_3m_seed1/checkpoints/latest.pt
```

### Play in the Browser

```bash
cargo run --release -- serve
```

## Layout

| Path | Contents |
|---|---|
| `src/` | Rust Dominion 2E simulator, benchmark bots, and web UI server |
| `pyext/` | PyO3 + Rayon Python extension (`dominion_env`) |
| `python/` | Transformer model, PPO trainer, evaluators, and Provincial bridge |
| `benchmarks/provincial/` | macOS shim and CLI linking unmodified `techmatt/Provincial` |
| `tests/` | Rust rules tests, Python pipeline tests, and Provincial parity tests |
| `modal_train.py` | Modal cloud GPU training runner |
| `EXPERIMENTS.md` | Full experiment log and benchmark tables |
| `PLAN.md` | Original phased project plan |
