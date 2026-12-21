"""Modal cloud training & benchmark runner for full 26-card Dominion Base Set (2nd Edition).

Usage examples (after `pip install modal && modal setup`):
  1. Safe 1-hour L40S throughput & sanity benchmark (~$2.31 total):
       modal run modal_train.py --mode benchmark

  2. Main L40S training run (e.g. 11 hours ~= $25.40, flat LR for first 60% then cosine + EMA):
       modal run --detach modal_train.py --mode train --run-name base2e_3m_seed1 --max-minutes 660

  3. Resume an interrupted or previous run cleanly from the persistent Modal Volume:
       modal run --detach modal_train.py --mode train --run-name base2e_3m_seed1 --max-minutes 300 --resume

  4. Evaluate a saved checkpoint on the strictly untouched held-out `random_test` split:
       modal run modal_train.py --mode eval --run-name base2e_3m_seed1 --pairs 200

  5. Download checkpoints, metrics, or replays back to your Mac:
       modal volume get dominion-rl-runs base2e_3m_seed1 ./runs/modal_base2e_3m_seed1
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

APP_NAME = "dominion-base2e-rl"
VOLUME_NAME = "dominion-rl-runs"
VOLUME_PATH = "/vol"

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# Build a clean cached CUDA + Rust + PyO3 container image.
# Only Rust manifests/sources are baked into the compile layer (~150 KB upload);
# `python/` is mounted dynamically at runtime so hyperparameter/script edits never rebuild Rust.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "curl", "pkg-config")
    .pip_install(
        "numpy>=1.26,<3",
        "maturin>=1.7,<2",
        "torch>=2.5",
    )
    .run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal"
    )
    .add_local_file("Cargo.toml", "/build/Cargo.toml", copy=True)
    .add_local_file("Cargo.lock", "/build/Cargo.lock", copy=True)
    .add_local_dir("src", "/build/src", copy=True)
    .add_local_file("web/index.html", "/build/web/index.html", copy=True)
    .add_local_file("web/about.html", "/build/web/about.html", copy=True)
    .add_local_file("pyext/Cargo.toml", "/build/pyext/Cargo.toml", copy=True)
    .add_local_file("pyext/Cargo.lock", "/build/pyext/Cargo.lock", copy=True)
    .add_local_file("pyext/pyproject.toml", "/build/pyext/pyproject.toml", copy=True)
    .add_local_dir("pyext/src", "/build/pyext/src", copy=True)
    .run_commands(
        'bash -lc \'source "$HOME/.cargo/env" && cd /build && '
        'maturin build --release -m pyext/Cargo.toml --interpreter python3 -o /tmp/wheels && '
        'pip install --force-reinstall /tmp/wheels/dominion_env-*.whl && '
        'rm -rf /build/target /build/pyext/target /tmp/wheels\''
    )
    .env({"PYTHONPATH": "/app", "PYTHONUNBUFFERED": "1"})
    .add_local_dir("python", "/app/python", copy=False, ignore=["__pycache__", "*.pyc"])
)

app = modal.App(APP_NAME, image=image)


def _run_with_periodic_commit(cmd: list[str], commit_interval_sec: int = 300) -> int:
    """Run subprocess streaming stdout/stderr live while periodically committing the Modal Volume."""
    stop_evt = threading.Event()

    def _committer() -> None:
        while not stop_evt.wait(commit_interval_sec):
            try:
                volume.commit()
            except Exception as exc:
                print(f"[modal] Warning: periodic volume.commit() failed: {exc}", flush=True)

    t = threading.Thread(target=_committer, daemon=True)
    t.start()
    try:
        proc = subprocess.run(cmd, cwd="/app", check=False)
        return int(proc.returncode)
    finally:
        stop_evt.set()
        t.join(timeout=5.0)
        volume.commit()


def _execute_train(
    run_name: str,
    kingdom: str,
    seed: int,
    d_model: int,
    n_heads: int,
    n_layers: int,
    num_envs: int,
    rollout_steps: int,
    epochs: int,
    minibatch_size: int,
    max_minutes: float,
    updates: int,
    lr: float,
    lr_end: float,
    lr_decay_start_frac: float,
    ema_decay: float,
    ema_start_upd: int,
    past_opponent_prob: float,
    snapshot_every: int,
    active_opponents_per_rollout: int,
    random_opening_prob: float,
    opening_ent_coef: float,
    eval_every_minutes: float,
    eval_pairs: int,
    precision: str,
    compile_model: bool,
    resume: bool,
    save_replays: bool,
) -> dict:
    import torch

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[modal] Device: {gpu_name} | CPUs: {os.cpu_count()} | run={run_name}", flush=True)
    if resume:
        volume.reload()

    run_dir = Path(VOLUME_PATH) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    latest_ckpt = run_dir / "checkpoints" / "latest.pt"

    cmd = [
        sys.executable,
        "-m",
        "python.train_ppo",
        "--kingdom",
        kingdom,
        "--seed",
        str(seed),
        "--d-model",
        str(d_model),
        "--n-heads",
        str(n_heads),
        "--n-layers",
        str(n_layers),
        "--num-envs",
        str(num_envs),
        "--rust-threads",
        "4",
        "--rollout-steps",
        str(rollout_steps),
        "--epochs",
        str(epochs),
        "--minibatch-size",
        str(minibatch_size),
        "--max-minutes",
        str(max_minutes),
        "--updates",
        str(updates),
        "--lr",
        str(lr),
        "--lr-end",
        str(lr_end),
        "--lr-decay-start-frac",
        str(lr_decay_start_frac),
        "--ema-decay",
        str(ema_decay),
        "--ema-start-upd",
        str(ema_start_upd),
        "--past-opponent-prob",
        str(past_opponent_prob),
        "--snapshot-every",
        str(snapshot_every),
        "--active-opponents-per-rollout",
        str(active_opponents_per_rollout),
        "--pool-device",
        "cuda",
        "--random-opening-prob",
        str(random_opening_prob),
        "--opening-ent-coef",
        str(opening_ent_coef),
        "--device",
        "cuda",
        "--precision",
        precision,
        "--eval-every-minutes",
        str(eval_every_minutes),
        "--eval-pairs",
        str(eval_pairs),
        "--run-dir",
        str(run_dir),
    ]
    if compile_model:
        cmd.append("--compile")
    if not save_replays:
        cmd.append("--no-save-replays")
    if resume and latest_ckpt.exists():
        cmd.extend(["--resume", str(latest_ckpt)])
    elif resume:
        print(f"[modal] --resume requested, but {latest_ckpt} does not exist yet; starting fresh.", flush=True)

    t0 = time.perf_counter()
    rc = _run_with_periodic_commit(cmd, commit_interval_sec=300)
    elapsed_min = (time.perf_counter() - t0) / 60.0
    if rc != 0:
        raise RuntimeError(f"train_ppo exited with return code {rc}")
    return {
        "run_name": run_name,
        "gpu": gpu_name,
        "elapsed_min": round(elapsed_min, 2),
        "volume_path": str(run_dir),
    }


@app.function(
    gpu="L40S",
    cpu=4.0,
    memory=16384,
    timeout=86400,
    volumes={VOLUME_PATH: volume},
)
def train_l40s(**kwargs) -> dict:
    return _execute_train(**kwargs)


@app.function(
    gpu="L4",
    cpu=4.0,
    memory=16384,
    timeout=86400,
    volumes={VOLUME_PATH: volume},
)
def train_l4(**kwargs) -> dict:
    return _execute_train(**kwargs)


@app.function(
    gpu="A10G",
    cpu=4.0,
    memory=16384,
    timeout=86400,
    volumes={VOLUME_PATH: volume},
)
def train_a10g(**kwargs) -> dict:
    return _execute_train(**kwargs)


@app.function(
    gpu="L40S",
    cpu=4.0,
    memory=16384,
    timeout=7200,
    volumes={VOLUME_PATH: volume},
)
def eval_heldout_remote(
    run_name: str,
    ckpt_name: str = "latest.pt",
    suite: str = "all",
    weights: str = "both",
    pairs: int = 200,
    precision: str = "bf16",
) -> dict:
    volume.reload()
    ckpt_path = Path(VOLUME_PATH) / run_name / "checkpoints" / ckpt_name
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found on Modal Volume: {ckpt_path}")
    out_json = Path(VOLUME_PATH) / run_name / f"heldout_eval_{ckpt_path.stem}_{suite}_{pairs}p.json"
    cmd = [
        sys.executable,
        "-m",
        "python.eval_heldout",
        "--checkpoint",
        str(ckpt_path),
        "--suite",
        suite,
        "--weights",
        weights,
        "--pairs",
        str(pairs),
        "--device",
        "cuda",
        "--precision",
        precision,
        "--rust-threads",
        "4",
        "--out-json",
        str(out_json),
    ]
    rc = _run_with_periodic_commit(cmd, commit_interval_sec=300)
    if rc != 0:
        raise RuntimeError(f"eval_heldout exited with return code {rc}")
    return {"out_json": str(out_json)}


@app.local_entrypoint()
def main(
    mode: str = "benchmark",
    gpu: str = "L40S",
    run_name: str = "",
    kingdom: str = "random_train",
    seed: int = 1,
    d_model: int = 256,
    n_heads: int = 8,
    n_layers: int = 4,
    num_envs: int = 1024,
    rollout_steps: int = 65536,
    epochs: int = 3,
    minibatch_size: int = 4096,
    max_minutes: float = 0.0,
    updates: int = 0,
    lr: float = 2e-4,
    lr_end: float = 3e-5,
    lr_decay_start_frac: float = 0.6,
    ema_decay: float = 0.995,
    ema_start_upd: int = 200,
    past_opponent_prob: float = 0.2,
    snapshot_every: int = 100,
    active_opponents_per_rollout: int = 2,
    random_opening_prob: float = 0.5,
    opening_ent_coef: float = 0.05,
    eval_every_minutes: float = 0.0,
    eval_pairs: int = 50,
    precision: str = "bf16",
    compile_model: bool = True,
    resume: bool = False,
    save_replays: bool = True,
    ckpt_name: str = "latest.pt",
    suite: str = "all",
    weights: str = "both",
    pairs: int = 200,
) -> None:
    m = mode.strip().lower()
    if m == "eval":
        if not run_name:
            raise ValueError("--run-name is required for --mode eval")
        res = eval_heldout_remote.remote(
            run_name=run_name,
            ckpt_name=ckpt_name,
            suite=suite,
            weights=weights,
            pairs=pairs,
            precision=precision,
        )
        print(f"\nHeld-out eval complete: {res}")
        print(f"Download results: modal volume get {VOLUME_NAME} {run_name} ./runs/modal_{run_name}")
        return

    if m == "speedcheck":
        run_name = run_name or f"speedcheck_{gpu.lower()}_d{d_model}L{n_layers}"
        max_minutes = max_minutes if max_minutes > 0.0 else 2.5
        eval_every_minutes = 0.0
        snapshot_every = 10
        ema_start_upd = 10
        lr_decay_start_frac = 1.0
        save_replays = False
        eval_pairs = 4
    elif m == "benchmark":
        run_name = run_name or f"bench_{gpu.lower()}_d{d_model}L{n_layers}_seed{seed}"
        max_minutes = max_minutes if max_minutes > 0.0 else 60.0
        eval_every_minutes = eval_every_minutes if eval_every_minutes > 0.0 else 20.0
        ema_start_upd = min(ema_start_upd, 50)
        snapshot_every = min(snapshot_every, 50)
        lr_decay_start_frac = 1.0  # Keep LR flat during 1h throughput/sanity benchmark
    elif m == "train":
        run_name = run_name or f"base2e_d{d_model}L{n_layers}_seed{seed}"
        max_minutes = max_minutes if max_minutes > 0.0 else 640.0  # ~10.7 hours ~= $24.65 on L40S
        eval_every_minutes = eval_every_minutes if eval_every_minutes > 0.0 else 60.0
    else:
        raise ValueError(f"Unknown --mode '{mode}'; expected 'speedcheck', 'benchmark', 'train', or 'eval'")

    fn_map = {"l40s": train_l40s, "l4": train_l4, "a10g": train_a10g}
    g_key = gpu.strip().lower()
    if g_key not in fn_map:
        raise ValueError(f"Unsupported --gpu '{gpu}'; expected one of L40S, L4, A10G")

    print(
        f"Launching Modal {m} on {gpu.upper()} | run={run_name} kingdom={kingdom} "
        f"d={d_model} L={n_layers} H={n_heads} ep={epochs} mb={minibatch_size} lr={lr:.1e}->{lr_end:.1e} "
        f"max_min={max_minutes:.1f}m precision={precision} compile={compile_model}"
    )
    res = fn_map[g_key].remote(
        run_name=run_name,
        kingdom=kingdom,
        seed=seed,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        num_envs=num_envs,
        rollout_steps=rollout_steps,
        epochs=epochs,
        minibatch_size=minibatch_size,
        max_minutes=max_minutes,
        updates=updates,
        lr=lr,
        lr_end=lr_end,
        lr_decay_start_frac=lr_decay_start_frac,
        ema_decay=ema_decay,
        ema_start_upd=ema_start_upd,
        past_opponent_prob=past_opponent_prob,
        snapshot_every=snapshot_every,
        active_opponents_per_rollout=active_opponents_per_rollout,
        random_opening_prob=random_opening_prob,
        opening_ent_coef=opening_ent_coef,
        eval_every_minutes=eval_every_minutes,
        eval_pairs=eval_pairs,
        precision=precision,
        compile_model=compile_model,
        resume=resume,
        save_replays=save_replays,
    )
    print(f"\nModal run finished: {res}")
    print(f"Download run artifacts: modal volume get {VOLUME_NAME} {run_name} ./runs/modal_{run_name}")
