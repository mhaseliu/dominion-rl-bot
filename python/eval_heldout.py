"""Evaluate a saved Dominion PPO checkpoint (Live and/or EMA) on untouched held-out test kingdoms and presets."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch

from python.eval_policy import evaluate_vs_bot
from python.model import DominionTransformer, ModelConfig, resolve_device


DEFAULT_SUITES: Dict[str, List[Tuple[str, str, Tuple[str, ...]]]] = {
    "heldout": [
        ("rand_test", "random_test", ("big_money", "big_money_best")),
    ],
    "all": [
        ("k1", "kingdom1", ("big_money", "big_money_smithy", "engine")),
        ("k2", "kingdom2", ("big_money", "big_money_smithy", "gardens_rush")),
        ("fg", "first_game", ("big_money", "big_money_best")),
        ("attack_engine", "attack_engine", ("big_money", "big_money_best")),
        ("full_coverage", "full_coverage", ("big_money", "big_money_best")),
        ("rand_test", "random_test", ("big_money", "big_money_best")),
    ],
}


def load_models(ckpt_path: str | Path, device: torch.device, weights: str) -> Dict[str, DominionTransformer]:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = ModelConfig.from_dict(payload["model_config"])
    out: Dict[str, DominionTransformer] = {}

    if weights in ("live", "both"):
        m = DominionTransformer(cfg).to(device)
        m.load_state_dict(payload["model_state_dict"])
        m.eval()
        out["live"] = m

    if weights in ("ema", "both") and "ema_state_dict" in payload:
        m = DominionTransformer(cfg).to(device)
        m.load_state_dict(payload["ema_state_dict"])
        m.eval()
        out["ema"] = m

    if not out:
        raise ValueError(f"Requested weights='{weights}', but checkpoint has keys {list(payload.keys())}")
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Dominion PPO checkpoints on held-out 26-card test kingdoms")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to .pt checkpoint")
    p.add_argument("--suite", type=str, default="all", choices=["heldout", "all"])
    p.add_argument("--weights", type=str, default="both", choices=["live", "ema", "both"])
    p.add_argument("--pairs", type=int, default=200, help="Seat-swapped pairs per matchup (2*pairs games)")
    p.add_argument("--base-seed", type=int, default=70_000_000)
    p.add_argument("--max-turns", type=int, default=100)
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--precision", type=str, default="fp32", choices=["fp32", "bf16", "fp16"])
    p.add_argument("--rust-threads", type=int, default=0)
    p.add_argument("--out-json", type=str, default="", help="Optional output path for JSON report")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    models = load_models(args.checkpoint, device=device, weights=args.weights)
    suites = DEFAULT_SUITES[args.suite]

    t0 = time.perf_counter()
    results: Dict[str, Dict[str, dict]] = {}
    print(
        f"Evaluating {args.checkpoint} | suite={args.suite} weights={list(models.keys())} "
        f"pairs={args.pairs} ({2*args.pairs} games/matchup) device={device} precision={args.precision}",
        flush=True,
    )

    for w_name, model in models.items():
        results[w_name] = {}
        print(f"\n--- {w_name.upper()} weights ---", flush=True)
        for s_idx, (prefix, kingdom_arg, bots) in enumerate(suites):
            seed_band = args.base_seed + s_idx * 100_000
            for bot in bots:
                key = f"{prefix}/{bot}"
                res = evaluate_vs_bot(
                    model,
                    bot,
                    num_pairs=args.pairs,
                    base_seed=seed_band,
                    max_turns_per_player=args.max_turns,
                    device=device,
                    precision=args.precision,
                    deterministic=True,
                    rust_threads=args.rust_threads,
                    kingdom=kingdom_arg,
                )
                results[w_name][key] = res.__dict__
                print(
                    f"  {key:<28s}: {res.mean_score*100:5.1f}% "
                    f"[{res.ci95_low*100:4.1f}%, {res.ci95_high*100:4.1f}%] "
                    f"(W/L/D={res.wins}/{res.losses}/{res.draws}, trunc={res.truncated}, turns={res.avg_turns:.1f})",
                    flush=True,
                )

    elapsed = time.perf_counter() - t0
    print(f"\nEvaluation finished in {elapsed:.1f}s.", flush=True)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(
            json.dumps(
                {
                    "checkpoint": str(args.checkpoint),
                    "suite": args.suite,
                    "pairs": args.pairs,
                    "base_seed": args.base_seed,
                    "elapsed_sec": round(elapsed, 2),
                    "results": results,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved evaluation report to {out_p}", flush=True)


if __name__ == "__main__":
    main()
