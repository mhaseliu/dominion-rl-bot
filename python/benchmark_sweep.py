"""Quick hardware throughput sweep (CPU vs MPS/CUDA and parallel env counts) before a 1-hour benchmark."""

from __future__ import annotations

import argparse
import time

import numpy as np
import torch

import dominion_env as de
from python.model import DominionTransformer, ModelConfig
from python.rollout import PerSeatRolloutCollector
from python.train_ppo import ppo_update


def bench_one(
    device_str: str,
    precision: str,
    num_envs: int,
    rollout_steps: int,
    minibatch_size: int,
    updates: int = 3,
    rust_threads: int = 0,
) -> dict:
    device = torch.device(device_str)
    torch.manual_seed(1)
    model = DominionTransformer(ModelConfig()).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, eps=1e-5)
    env = de.VecEnv(num_envs=num_envs, base_seed=777, max_turns_per_player=100, auto_reset=True, rust_threads=rust_threads)
    collector = PerSeatRolloutCollector(env, gamma=1.0, gae_lambda=0.95)
    rng = np.random.default_rng(1)
    gen = torch.Generator(device="cpu").manual_seed(7)

    # Warmup 1 update (especially important for MPS/CUDA kernel compilation)
    b0 = collector.collect(model, min_steps=rollout_steps, device=device, precision=precision, generator=gen)
    ppo_update(model, opt, b0, device=device, precision=precision, epochs=4, minibatch_size=minibatch_size, rng=rng)
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()

    roll_s = 0.0
    upd_s = 0.0
    total_dec = 0
    for _ in range(updates):
        t0 = time.perf_counter()
        b = collector.collect(model, min_steps=rollout_steps, device=device, precision=precision, generator=gen)
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        roll_s += time.perf_counter() - t0

        t1 = time.perf_counter()
        ppo_update(model, opt, b, device=device, precision=precision, epochs=4, minibatch_size=minibatch_size, rng=rng)
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        upd_s += time.perf_counter() - t1
        total_dec += len(b)

    tot = roll_s + upd_s
    dec_s = total_dec / max(tot, 1e-6)
    return {
        "device": device_str,
        "precision": precision,
        "num_envs": num_envs,
        "rollout_steps": rollout_steps,
        "mb": minibatch_size,
        "roll_s": roll_s / updates,
        "upd_s": upd_s / updates,
        "dec_s": dec_s,
        "est_games_s": dec_s / 110.0,  # typical mid/late Dominion game ~110 decisions
        "est_hrs_1m": (1_000_000.0 / (dec_s / 110.0)) / 3600.0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Benchmark CPU vs MPS/CUDA batch sizes for Dominion PPO")
    ap.add_argument("--rollout-steps", type=int, default=8192)
    ap.add_argument("--updates", type=int, default=3)
    ap.add_argument("--rust-threads", type=int, default=0)
    args = ap.parse_args()

    configs = [("cpu", "fp32", 64, 512), ("cpu", "fp32", 128, 1024), ("cpu", "fp32", 256, 1024)]
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        configs.extend([
            ("mps", "fp32", 128, 1024),
            ("mps", "fp32", 256, 1024),
            ("mps", "fp32", 256, 2048),
        ])
    if torch.cuda.is_available():
        configs.extend([
            ("cuda", "fp32", 256, 2048),
            ("cuda", "bf16", 256, 2048),
            ("cuda", "bf16", 512, 4096),
        ])

    print(f"Available backends: cpu=True, mps={hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()}, cuda={torch.cuda.is_available()}")
    print(f"\n{'Device':<6} {'Prec':<5} {'Envs':>5} {'MB':>5} | {'Roll/u':>7} {'Upd/u':>7} | {'Dec/s':>8} | {'~Games/s*':>9} | {'~Hrs/1M*':>8}")
    print("-" * 80)

    results = []
    for dev, prec, envs, mb in configs:
        r = bench_one(dev, prec, envs, args.rollout_steps, mb, updates=args.updates, rust_threads=args.rust_threads)
        results.append(r)
        print(
            f"{r['device']:<6} {r['precision']:<5} {r['num_envs']:5d} {r['mb']:5d} | "
            f"{r['roll_s']:6.2f}s {r['upd_s']:6.2f}s | {r['dec_s']:8.0f} | "
            f"{r['est_games_s']:9.1f} | {r['est_hrs_1m']:8.1f}"
        )

    best = max(results, key=lambda x: x["dec_s"])
    rec_rollout = max(16384, best["num_envs"] * 128)
    print("\n* ~Games/s and ~Hrs/1M assume ~110 decisions/game (actual rate varies by policy stage).")
    print("\nRecommended 1-hour benchmark command:")
    print(
        f"PYTHONPATH=. .venv/bin/python python/train_ppo.py "
        f"--seed 1 --device {best['device']} --precision {best['precision']} "
        f"--num-envs {best['num_envs']} --rollout-steps {rec_rollout} --minibatch-size {best['mb']} "
        f"--max-minutes 60 --eval-every-minutes 30 --eval-pairs 50 --run-dir runs/pilot_seed1"
    )


if __name__ == "__main__":
    main()
