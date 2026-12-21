# Running the experiments

From the repository root, use Python 3.12 and a current Rust toolchain. The commands below use a Unix shell.

## Setup and tests

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
maturin develop --release -m pyext/Cargo.toml
cargo test --locked
PYTHONPATH=. python -m pytest -q
```

Rebuild the extension after changing the Rust code. The optional Provincial integration test requires the macOS build below and the original model checkpoint. You can [check the published scores](../python/check_results.py) without installing any dependencies or downloading weights.

## Short CPU run

Train for two updates, then play four games against each of two scripted opponents. This checks that training, saving and evaluation work together. The model is smaller than the one in the [experiment log](../EXPERIMENTS.md).

```bash
python -m python.train_ppo --kingdom random_train --device cpu \
  --updates 2 --num-envs 8 --rollout-steps 128 --minibatch-size 64 \
  --eval-pairs 2 --no-save-replays --run-dir runs/local_test

python -m python.eval_heldout --device cpu --suite heldout --pairs 2 \
  --checkpoint runs/local_test/checkpoints/latest.pt
```

For the full set of scripted opponents, use `--suite all --pairs 200` with your own checkpoint. The reports contain a row for each matchup and weight set.

## GPU training on Modal

The [cloud runner](../modal_train.py) uses a separate Modal installation and an authenticated account. This example requests up to ten hours of training on a paid L40S GPU. Use a new run name for each experiment.

```bash
modal run modal_train.py --mode train --run-name dominion_trial --max-minutes 600
modal run modal_train.py --mode eval --run-name dominion_trial --pairs 200
modal volume get dominion-rl-runs dominion_trial ./runs/dominion_trial
```

## Provincial evaluation on macOS

The bridge builds [Provincial](https://github.com/techmatt/Provincial) with Clang and a macOS compatibility layer. These commands use the saved buying strategies and the CPU example checkpoint. Replace the checkpoint path with your own model for a meaningful comparison.

```bash
git clone --depth 1 https://github.com/techmatt/Provincial.git /tmp/Provincial
benchmarks/provincial/build.sh /tmp/Provincial

mkdir -p runs/local_test/provincial_bench
cp runs/modal_base2e_3m_seed1/provincial_bench/champions.json runs/local_test/provincial_bench/
python -m python.provincial_bridge --skip-evolve --eval-only-which live \
  --checkpoint runs/local_test/checkpoints/latest.pt \
  --out-dir runs/local_test/provincial_bench
```

The bridge plays 100 pairs per kingdom by default. For a quick check, add `--pairs 1`. To evaluate averaged weights, use `--eval-only-which ema` with a checkpoint that contains them. To evolve new opponents, omit `--skip-evolve` and use a fresh output directory.
