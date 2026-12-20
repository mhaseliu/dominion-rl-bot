"""Plain self-play PPO trainer for 2-player Dominion (portable across Mac CPU/MPS and DGX Spark CUDA)."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

import dominion_env as de
from python.eval_policy import evaluate_saved_midgames, evaluate_vs_bot, record_policy_vs_bot_replay
from python.model import DominionTransformer, ModelConfig, autocast_context, masked_policy_stats, resolve_device, unwrap_model
from python.rollout import OpponentPool, PerSeatRolloutCollector, RolloutBatch

CARD_NAMES = [
    "Copper", "Silver", "Gold", "Estate", "Duchy", "Province", "Curse",
    "Chapel", "Cellar", "Harbinger", "Merchant", "Vassal", "Village",
    "Poacher", "Smithy", "Festival", "Market", "Pass",
]


def ppo_update(
    model: DominionTransformer,
    optimizer: torch.optim.Optimizer,
    batch: RolloutBatch,
    device: torch.device,
    precision: str = "fp32",
    epochs: int = 4,
    minibatch_size: int = 512,
    clip_eps: float = 0.2,
    vf_coef: float = 0.5,
    ent_coef: float = 0.01,
    opening_ent_coef: float | None = None,
    opening_turns: int = 2,
    max_grad_norm: float = 0.5,
    rng: np.random.Generator | None = None,
) -> Dict[str, float]:
    """Run clipped PPO epochs over a flushed per-seat RolloutBatch."""
    model.train()
    n = len(batch)
    if n == 0:
        return {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "approx_kl": 0.0, "clip_frac": 0.0}

    rng = rng or np.random.default_rng()
    stage_on_gpu = device.type == "cuda"
    open_ec = ent_coef if opening_ent_coef is None else opening_ent_coef

    def _to_tensor(arr: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.ascontiguousarray(arr))
        return t.to(device, non_blocking=True) if stage_on_gpu else t

    pile_all = _to_tensor(batch.pile_feats)
    glob_all = _to_tensor(batch.global_feats)
    mask_all = _to_tensor(batch.legal_mask)
    act_all = _to_tensor(batch.actions)
    old_lp_all = _to_tensor(batch.log_probs)
    ret_all = _to_tensor(batch.returns)
    cid_np = (
        batch.pile_card_ids
        if len(batch.pile_card_ids) == n
        else np.tile(np.arange(de.NUM_PILES, dtype=np.int64), (n, 1))
    )
    cid_all = _to_tensor(cid_np)
    turns_np = batch.turn_numbers if len(batch.turn_numbers) == n else np.full(n, 99, dtype=np.int32)
    turn_all = _to_tensor(turns_np)

    adv_np = batch.advantages.astype(np.float32, copy=True)
    if n > 1:
        adv_np = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-8)
    adv_all = _to_tensor(adv_np)

    use_scaler = device.type == "cuda" and precision.lower() == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    # Accumulate diagnostics on-device so the minibatch loop has ZERO synchronous GPU->CPU `.item()` stalls.
    pg_sum = torch.zeros((), device=device, dtype=torch.float32)
    vf_sum = torch.zeros((), device=device, dtype=torch.float32)
    ent_sum = torch.zeros((), device=device, dtype=torch.float32)
    kl_sum = torch.zeros((), device=device, dtype=torch.float32)
    clip_sum = torch.zeros((), device=device, dtype=torch.float32)
    nonfinite = torch.zeros((), device=device, dtype=torch.bool)
    num_steps = 0
    mb = min(minibatch_size, n)

    for _ in range(epochs):
        perm_np = rng.permutation(n)
        perm_t = torch.from_numpy(perm_np).to(device, non_blocking=True) if stage_on_gpu else None
        for start in range(0, n, mb):
            if stage_on_gpu:
                idx = perm_t[start : start + mb]
                c_b = cid_all[idx]
                p_b = pile_all[idx]
                g_b = glob_all[idx]
                m_b = mask_all[idx]
                a_b = act_all[idx]
                old_lp_b = old_lp_all[idx]
                adv_b = adv_all[idx]
                ret_b = ret_all[idx]
                turn_b = turn_all[idx]
            else:
                idx = perm_np[start : start + mb]
                c_b = cid_all[idx].to(device, non_blocking=True)
                p_b = pile_all[idx].to(device, non_blocking=True)
                g_b = glob_all[idx].to(device, non_blocking=True)
                m_b = mask_all[idx].to(device, non_blocking=True)
                a_b = act_all[idx].to(device, non_blocking=True)
                old_lp_b = old_lp_all[idx].to(device, non_blocking=True)
                adv_b = adv_all[idx].to(device, non_blocking=True)
                ret_b = ret_all[idx].to(device, non_blocking=True)
                turn_b = turn_all[idx].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with autocast_context(device, precision):
                # Call model(...) directly so torch.compile wrappers remain active.
                raw_logits, new_v = model(p_b, g_b, pile_card_ids=c_b)
                _, log_probs, entropy = masked_policy_stats(raw_logits, m_b)
                new_lp = log_probs.gather(-1, a_b.long().unsqueeze(-1)).squeeze(-1)
                new_v = new_v.float()
                log_ratio = new_lp - old_lp_b
                ratio = log_ratio.exp()

                surr1 = ratio * adv_b
                surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_b
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = 0.5 * ((new_v - ret_b) ** 2).mean()
                ent_mean = entropy.mean()
                if open_ec != ent_coef:
                    ent_w = torch.where(turn_b <= opening_turns, open_ec, ent_coef)
                    ent_bonus = (ent_w * entropy).mean()
                else:
                    ent_bonus = ent_coef * ent_mean
                loss = policy_loss + vf_coef * value_loss - ent_bonus

            nonfinite |= ~torch.isfinite(loss)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

            with torch.no_grad():
                pg_sum += policy_loss.detach().float()
                vf_sum += value_loss.detach().float()
                ent_sum += ent_mean.detach().float()
                kl_sum += ((ratio - 1.0) - log_ratio).detach().float().mean()
                clip_sum += ((ratio - 1.0).abs() > clip_eps).float().mean()
                num_steps += 1

    if bool(nonfinite.item()):
        raise RuntimeError("Non-finite PPO loss detected during update")

    denom = max(num_steps, 1)
    stats = torch.stack([pg_sum, vf_sum, ent_sum, kl_sum, clip_sum]).cpu().numpy() / denom
    return {
        "policy_loss": float(stats[0]),
        "value_loss": float(stats[1]),
        "entropy": float(stats[2]),
        "approx_kl": float(stats[3]),
        "clip_frac": float(stats[4]),
    }


def save_checkpoint(
    path: str | Path,
    model: DominionTransformer,
    optimizer: torch.optim.Optimizer,
    update: int,
    total_games: int,
    total_decisions: int,
    extra: dict | None = None,
    ema_model: DominionTransformer | None = None,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    raw = unwrap_model(model)
    payload = {
        "model_config": raw.cfg.to_dict(),
        "model_state_dict": {k: v.detach().cpu() for k, v in raw.state_dict().items()},
        "optimizer_state_dict": optimizer.state_dict(),
        "update": update,
        "total_games": total_games,
        "total_decisions": total_decisions,
        "extra": extra or {},
    }
    if ema_model is not None:
        raw_ema = unwrap_model(ema_model)
        payload["ema_state_dict"] = {k: v.detach().cpu() for k, v in raw_ema.state_dict().items()}
    torch.save(payload, p)


def load_checkpoint(
    path: str | Path,
    device: torch.device = torch.device("cpu"),
    model: DominionTransformer | None = None,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[DominionTransformer, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    cfg = ModelConfig.from_dict(payload["model_config"])
    if optimizer is not None and model is None:
        raise ValueError(
            "Pass the existing `model` bound to `optimizer` when restoring optimizer state, "
            "or construct `optimizer` after calling `load_checkpoint`."
        )
    if model is None:
        model = DominionTransformer(cfg).to(device)
    else:
        model.to(device)
    unwrap_model(model).load_state_dict(payload["model_state_dict"])
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        # Ensure optimizer state tensors reside on target device after resume
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)
    return model, payload


def _append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _inspect_turn1_openings(
    model: DominionTransformer, device: torch.device, kingdom: str = "kingdom1"
) -> Dict[str, Dict[str, float]]:
    """Measure the policy's Turn-1 opening buy distribution across 64 ordinary starting hands."""
    model.eval()
    env = de.VecEnv(64, base_seed=55555, auto_reset=False, rust_threads=1, kingdom=kingdom)
    names = list(env.card_names()) + ["Pass"]
    obs = env.observe()
    with torch.no_grad():
        logits, _ = model(
            torch.from_numpy(obs["pile_feats"]).to(device),
            torch.from_numpy(obs["global_feats"]).to(device),
            pile_card_ids=torch.from_numpy(obs["pile_card_ids"]).to(device),
        )
        probs, _, _ = masked_policy_stats(logits, torch.from_numpy(obs["legal_mask"]).to(device))
    probs_np = probs.cpu().numpy()
    coins = np.round(obs["global_feats"][:, int(de.GLOBAL_COINS_IDX)] * 12).astype(int)
    summary: Dict[str, Dict[str, float]] = {}
    for c_val in (2, 3, 4, 5):
        sel = coins == c_val
        if not np.any(sel):
            continue
        mp = probs_np[sel].mean(axis=0)
        top = np.argsort(mp)[::-1][:4]
        summary[f"${c_val}"] = {names[i]: round(float(mp[i]), 3) for i in top if mp[i] >= 0.01}
    return summary


def _flat_then_cosine(
    start_val: float,
    end_val: float | None,
    prog: float,
    decay_start_frac: float,
) -> float:
    """Hold `start_val` flat until `decay_start_frac`, then cosine-anneal to `end_val`."""
    if end_val is None or end_val == start_val or float(decay_start_frac) >= 1.0:
        return float(start_val)
    start_f = max(0.0, float(decay_start_frac))
    if prog <= start_f:
        return float(start_val)
    decay_prog = min(1.0, (prog - start_f) / max(1.0 - start_f, 1e-6))
    return float(end_val + 0.5 * (start_val - end_val) * (1.0 + math.cos(math.pi * decay_prog)))


def _eval_suites_for_kingdom(kingdom: str) -> List[tuple[str, str, tuple[str, ...]]]:
    """Return list of (prefix, kingdom_arg, bots) evaluation suites."""
    low = kingdom.strip().lower()
    if low in ("random_train", "train", "base2e_train", "random", "random_any", "base2e"):
        # Development suites only — untouched held-out `random_test` is strictly reserved for post-run eval!
        return [
            ("k1", "kingdom1", ("big_money", "big_money_smithy", "engine")),
            ("k2", "kingdom2", ("big_money", "big_money_smithy", "gardens_rush")),
            ("fg", "first_game", ("big_money", "big_money_best")),
            ("fc", "full_coverage", ("big_money", "big_money_best")),
            ("rand_dev", "random_train", ("big_money", "big_money_best")),
        ]
    if low in ("random_test", "test", "base2e_test", "heldout_test"):
        return [("rand_test", "random_test", ("big_money", "big_money_best"))]
    if low in ("joint", "both") or "+" in low or ";" in low:
        sep = ";" if ";" in low else "+"
        parts = ["kingdom1", "kingdom2"] if low in ("joint", "both") else [p.strip() for p in kingdom.split(sep) if p.strip()]
        suites: List[tuple[str, str, tuple[str, ...]]] = []
        for idx, k in enumerate(parts):
            kl = k.lower()
            if "2" in kl or "garden" in kl:
                suites.append(("k2", k, ("big_money", "big_money_smithy", "gardens_rush")))
            elif "1" in kl or "engine" in kl:
                suites.append(("k1", k, ("big_money", "big_money_smithy", "engine")))
            else:
                suites.append((f"b{idx}", k, ("big_money", "big_money_best")))
        return suites
    if "2" in low or "garden" in low:
        return [("", kingdom, ("big_money", "big_money_smithy", "gardens_rush"))]
    if low in ("kingdom1", "kingdom_1", "k1", "engine"):
        return [("", kingdom, ("big_money", "big_money_smithy", "engine"))]
    return [("", kingdom, ("big_money", "big_money_best"))]


def _eval_model_suites(
    model: DominionTransformer,
    suites: List[tuple[str, str, tuple[str, ...]]],
    args: argparse.Namespace,
    device: torch.device,
    tag: str = "eval",
) -> Dict[str, dict]:
    report: Dict[str, dict] = {}
    for s_idx, (prefix, k_arg, bots) in enumerate(suites):
        # Use a fresh disjoint seed band for random_train dev eval so it never collides with training seeds.
        base_seed = 90_000_000 + s_idx * 100_000 if k_arg.startswith("random") else args.eval_base_seed
        for bot in bots:
            key = f"{prefix}/{bot}" if prefix else bot
            res = evaluate_vs_bot(
                model,
                bot,
                num_pairs=args.eval_pairs,
                base_seed=base_seed,
                max_turns_per_player=args.max_turns,
                device=device,
                precision=args.precision,
                deterministic=True,
                rust_threads=args.rust_threads,
                kingdom=k_arg,
            )
            report[key] = res.__dict__
            print(
                f"  {tag:<4s} vs {key:<22s}: {res.mean_score*100:5.1f}% "
                f"[{res.ci95_low*100:4.1f}%, {res.ci95_high*100:4.1f}%] "
                f"(W/L/D={res.wins}/{res.losses}/{res.draws}, trunc={res.truncated}, turns={res.avg_turns:.1f})",
                flush=True,
            )
    return report


def _inspect_kingdom_buy_probs(
    model: DominionTransformer,
    device: torch.device,
    precision: str,
    num_games: int = 64,
    base_seed: int = 95_000_000,
    rust_threads: int = 0,
) -> Dict[str, float]:
    """Measure live stochastic P(buy | affordable) per Kingdom card across random_train dev boards."""
    all_names = [
        "Copper", "Silver", "Gold", "Estate", "Duchy", "Province", "Curse",
        "Chapel", "Cellar", "Harbinger", "Merchant", "Vassal", "Village", "Poacher",
        "Smithy", "Festival", "Market", "Workshop", "Gardens", "Moat", "Bureaucrat",
        "Militia", "Moneylender", "Remodel", "Throne Room", "Bandit", "Council Room",
        "Laboratory", "Library", "Mine", "Sentry", "Witch", "Artisan",
    ]
    model.eval()
    seeds = [base_seed + i for i in range(num_games)]
    env = de.VecEnv.from_seeds(
        seeds, max_turns_per_player=60, auto_reset=False, rust_threads=rust_threads, kingdom="random_train"
    )
    obs = env.observe()
    gen = torch.Generator(device=device if device.type == "cuda" else torch.device("cpu")).manual_seed(base_seed ^ 0x5A5A)
    prob_sums = np.zeros(len(all_names), dtype=np.float64)
    prob_counts = np.zeros(len(all_names), dtype=np.int64)
    done_count = 0
    while done_count < num_games:
        active = ~obs["is_over"]
        if not np.any(active):
            break
        idx = np.nonzero(active)[0]
        with torch.no_grad(), autocast_context(device, precision):
            c_t = torch.from_numpy(obs["pile_card_ids"][idx]).to(device, non_blocking=True)
            p_t = torch.from_numpy(obs["pile_feats"][idx]).to(device, non_blocking=True)
            g_t = torch.from_numpy(obs["global_feats"][idx]).to(device, non_blocking=True)
            m_t = torch.from_numpy(obs["legal_mask"][idx]).to(device, non_blocking=True)
            logits, _ = model(p_t, g_t, pile_card_ids=c_t)
            probs, _, _ = masked_policy_stats(logits, m_t)
            acts_t = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(-1)
        probs_np = probs.cpu().numpy()
        acts = np.full(num_games, de.ACTION_PASS, dtype=np.int64)
        acts[idx] = acts_t.cpu().numpy().astype(np.int64)

        is_buy = obs["global_feats"][idx, 3] > 0.5
        if np.any(is_buy):
            b_pos = np.nonzero(is_buy)[0]
            b_env = idx[b_pos]
            cids = obs["pile_card_ids"][b_env, 7:17]
            aff = obs["legal_mask"][b_env, 7:17]
            bp = probs_np[b_pos, 7:17]
            sel_cids = cids[aff]
            sel_bp = bp[aff]
            np.add.at(prob_sums, sel_cids, sel_bp)
            np.add.at(prob_counts, sel_cids, 1)

        out = env.step(acts)
        obs = out["obs"]
        done_count += len(out["finished"])

    return {
        all_names[cid]: round(float(prob_sums[cid] / prob_counts[cid]), 4)
        for cid in range(7, len(all_names))
        if prob_counts[cid] > 0
    }


def _run_checkpoint_eval(
    model: DominionTransformer,
    optimizer: torch.optim.Optimizer,
    upd: int,
    total_games: int,
    total_decisions: int,
    total_truncated: int,
    total_elapsed_sec: float,
    run_dir: Path,
    metrics_path: Path,
    args: argparse.Namespace,
    device: torch.device,
    ema_model: DominionTransformer | None = None,
    ema_ready: bool = False,
) -> dict:
    ckpt_dir = run_dir / "checkpoints"
    replays_dir = run_dir / "replays"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    replays_dir.mkdir(parents=True, exist_ok=True)

    ckpt_path = ckpt_dir / f"ckpt_upd{upd:05d}.pt"
    extra = {
        "seed": args.seed,
        "kingdom": args.kingdom,
        "total_truncated": total_truncated,
        "elapsed_sec": total_elapsed_sec,
        "device": str(device),
        "precision": args.precision,
        "ema_ready": ema_ready,
    }
    ema_to_save = ema_model if (ema_model is not None and ema_ready) else None
    save_checkpoint(
        ckpt_path, model, optimizer, upd, total_games, total_decisions, extra=extra, ema_model=ema_to_save
    )
    save_checkpoint(
        ckpt_dir / "latest.pt", model, optimizer, upd, total_games, total_decisions, extra=extra, ema_model=ema_to_save
    )

    t_eval0 = time.perf_counter()
    suites = _eval_suites_for_kingdom(args.kingdom)
    eval_report = _eval_model_suites(model, suites, args, device, tag="eval")

    is_single_k1 = len(suites) == 1 and args.kingdom.lower() in ("kingdom1", "kingdom_1", "k1", "engine")
    if is_single_k1 and args.eval_midgames_limit != 0 and Path("data/saved_midgames.json").exists():
        limit = args.eval_midgames_limit if args.eval_midgames_limit > 0 else None
        mg = evaluate_saved_midgames(
            model,
            "data/saved_midgames.json",
            limit=limit,
            device=device,
            precision=args.precision,
            deterministic=True,
            rust_threads=args.rust_threads,
        )
        eval_report["saved_midgames"] = mg.__dict__
        print(
            f"  eval saved_midgames        : {mg.mean_score*100:5.1f}% "
            f"[{mg.ci95_low*100:4.1f}%, {mg.ci95_high*100:4.1f}%] "
            f"(W/L/D={mg.wins}/{mg.losses}/{mg.draws}, trunc={mg.truncated})"
        )

    ema_report: Dict[str, dict] | None = None
    if ema_model is not None and ema_ready:
        ema_report = _eval_model_suites(ema_model, suites, args, device, tag="ema")

    if args.save_replays:
        for prefix, k_arg, bots in suites:
            fname_pref = f"{prefix}_" if prefix else ""
            replay_bots = list(dict.fromkeys([bots[0], bots[-1]]))
            for idx_b, bot in enumerate(replay_bots):
                rep_seed = 42 if idx_b == 0 else 5100001
                rep_json, _ = record_policy_vs_bot_replay(
                    model,
                    bot,
                    seed=rep_seed,
                    policy_seat=0,
                    policy_label=f"PPO (upd {upd})",
                    max_turns_per_player=args.max_turns,
                    device=device,
                    precision=args.precision,
                    deterministic=True,
                    kingdom=k_arg,
                )
                (replays_dir / f"upd{upd:05d}_{fname_pref}vs_{bot}_seed{rep_seed}.json").write_text(
                    rep_json, encoding="utf-8"
                )

    openings_by_suite: Dict[str, Dict[str, Dict[str, float]]] = {}
    for prefix, k_arg, _ in suites:
        if k_arg.lower().startswith("random"):
            continue
        op = _inspect_turn1_openings(model, device, kingdom=k_arg)
        open_str = " | ".join(
            f"{k}: " + ", ".join(f"{cn} {p*100:.0f}%" for cn, p in v.items())
            for k, v in op.items()
        )
        lbl = f"T1 openings ({prefix})" if prefix else "T1 openings"
        print(f"  {lbl}: {open_str}", flush=True)
        if prefix:
            openings_by_suite[prefix] = op
        else:
            openings_by_suite = op  # preserve flat schema for single-kingdom runs

    buy_probs_26: Dict[str, float] | None = None
    if args.kingdom.strip().lower() in ("random_train", "train", "base2e_train", "random", "random_any", "base2e"):
        buy_probs_26 = _inspect_kingdom_buy_probs(
            model,
            device=device,
            precision=args.precision,
            num_games=64,
            base_seed=95_000_000,
            rust_threads=args.rust_threads,
        )
        ordered = sorted(buy_probs_26.items(), key=lambda kv: kv[1], reverse=True)
        top_s = ", ".join(f"{k} {v*100:.1f}%" for k, v in ordered[:6])
        bot_s = ", ".join(f"{k} {v*100:.2f}%" for k, v in ordered[-6:])
        print(f"  26-card P(buy|afford) top6: {top_s} | bot6: {bot_s}", flush=True)

    eval_sec = time.perf_counter() - t_eval0
    out_eval = {"live": eval_report, "ema": ema_report} if ema_report is not None else eval_report
    (ckpt_dir / f"eval_upd{upd:05d}.json").write_text(json.dumps(out_eval, indent=2), encoding="utf-8")
    row = {
        "type": "eval",
        "update": upd,
        "elapsed_sec": round(total_elapsed_sec, 2),
        "total_games": total_games,
        "total_decisions": total_decisions,
        "total_truncated": total_truncated,
        "eval_sec": round(eval_sec, 2),
        "scores": {k: round(v["mean_score"], 4) for k, v in eval_report.items()},
        "ci95_low": {k: round(v["ci95_low"], 4) for k, v in eval_report.items()},
        "ci95_high": {k: round(v["ci95_high"], 4) for k, v in eval_report.items()},
        "turn1_openings": openings_by_suite,
    }
    if buy_probs_26 is not None:
        row["buy_probs_26"] = buy_probs_26
    if ema_report is not None:
        row["ema_scores"] = {k: round(v["mean_score"], 4) for k, v in ema_report.items()}
        row["ema_ci95_low"] = {k: round(v["ci95_low"], 4) for k, v in ema_report.items()}
        row["ema_ci95_high"] = {k: round(v["ci95_high"], 4) for k, v in ema_report.items()}
    _append_jsonl(metrics_path, row)
    return eval_report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Self-play PPO for Dominion 2E (full 26-card multi-kingdom)")
    p.add_argument("--kingdom", type=str, default="kingdom1", help="Board spec ('kingdom1', 'kingdom2', 'kingdom1+kingdom2', 'random_train', 'first_game', or 10 card names)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--n-heads", type=int, default=4)
    p.add_argument("--n-layers", type=int, default=2)
    p.add_argument("--ffn-dim", type=int, default=0, help="Transformer FFN width (0 = 4 * d_model)")
    p.add_argument("--num-envs", type=int, default=128)
    p.add_argument("--rust-threads", type=int, default=0)
    p.add_argument("--max-turns", type=int, default=100)
    p.add_argument("--rollout-steps", type=int, default=16384)
    p.add_argument("--updates", type=int, default=0, help="Max updates (0 = unlimited when --max-minutes or --max-games > 0)")
    p.add_argument("--max-minutes", type=float, default=0.0, help="Wall-clock budget in minutes (0 = no time cap)")
    p.add_argument("--max-games", type=int, default=0, help="Total game budget across session/resumes (0 = no game cap; drives schedule progress when set)")
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--minibatch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--lr-end", type=float, default=None, help="Optional final LR for cosine decay (None = constant --lr)")
    p.add_argument("--lr-decay-start-frac", type=float, default=0.0, help="Hold LR/exploration flat for this fraction of the run before cosine annealing (e.g. 0.5)")
    p.add_argument("--ema-decay", type=float, default=0.0, help="Optional EMA shadow-weight decay for eval (e.g. 0.99; 0 = disabled)")
    p.add_argument("--ema-start-upd", type=int, default=100, help="Update index to initialize EMA shadow copy from live weights")
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--ent-coef-end", type=float, default=None, help="Optional final ent_coef for cosine annealing (None = constant --ent-coef)")
    p.add_argument("--random-opening-prob", type=float, default=0.0, help="Fraction of training games using random legal Turn 1-2 exploring starts")
    p.add_argument("--random-opening-prob-end", type=float, default=None, help="Optional final random_opening_prob for cosine annealing (None = constant)")
    p.add_argument("--opening-ent-coef", type=float, default=None, help="Optional entropy coef on Turns 1..opening-turns (defaults to --ent-coef)")
    p.add_argument("--opening-ent-coef-end", type=float, default=None, help="Optional final opening_ent_coef for cosine annealing (None = constant)")
    p.add_argument("--opening-turns", type=int, default=2)
    p.add_argument("--past-opponent-prob", type=float, default=0.0, help="Fraction of training games played against frozen historical self-play snapshots")
    p.add_argument("--snapshot-every", type=int, default=50, help="Add a frozen policy snapshot to the opponent pool every N updates")
    p.add_argument("--max-pool-size", type=int, default=32, help="Maximum frozen snapshots retained in the historical opponent pool")
    p.add_argument("--active-opponents-per-rollout", type=int, default=2, help="Distinct historical snapshots active per rollout batch for batched GPU inference")
    p.add_argument("--pool-device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"], help="Device for frozen OpponentPool snapshots ('auto' = GPU on CUDA, CPU otherwise)")
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "mps", "cuda"])
    p.add_argument("--precision", type=str, default="fp32", choices=["fp32", "bf16", "fp16"])
    p.add_argument("--compile", action="store_true", default=False, help="Enable torch.compile on the training/rollout policy (recommended on CUDA)")
    p.add_argument("--run-dir", "--checkpoint-dir", dest="run_dir", type=str, default="runs/pilot_seed42")
    p.add_argument("--resume", type=str, default="", help="Path to checkpoint .pt to resume from")
    p.add_argument("--eval-every", type=int, default=0, help="Evaluate every N updates (0 = disabled)")
    p.add_argument("--eval-every-minutes", type=float, default=30.0, help="Evaluate every M minutes (0 = disabled)")
    p.add_argument("--eval-pairs", type=int, default=50)
    p.add_argument("--eval-base-seed", type=int, default=8_000_000)
    p.add_argument("--eval-midgames-limit", type=int, default=200, help="Saved midgames to evaluate (0 = all)")
    p.add_argument("--save-replays", action="store_true", default=True)
    p.add_argument("--no-save-replays", dest="save_replays", action="store_false")
    p.add_argument("--max-capped-replays", type=int, default=5)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.updates <= 0 and args.max_minutes <= 0.0 and args.max_games <= 0:
        args.updates = 5

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = resolve_device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    if args.resume:
        resume_meta = torch.load(args.resume, map_location="cpu", weights_only=True)
        cfg = ModelConfig.from_dict(resume_meta["model_config"])
    else:
        ffn_dim = args.ffn_dim if args.ffn_dim > 0 else 4 * args.d_model
        cfg = ModelConfig(
            num_piles=int(de.NUM_PILES),
            pile_feat_dim=int(de.PILE_FEAT_DIM),
            global_feat_dim=int(de.GLOBAL_FEAT_DIM),
            card_vocab_size=64,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_layers=args.n_layers,
            ffn_dim=ffn_dim,
        )

    raw_model = DominionTransformer(cfg).to(device)
    n_params = sum(p.numel() for p in raw_model.parameters())
    use_fused_adam = device.type == "cuda"
    optimizer = torch.optim.AdamW(raw_model.parameters(), lr=args.lr, eps=1e-5, fused=use_fused_adam)

    start_upd = 0
    total_games = 0
    total_decisions = 0
    total_truncated = 0
    prior_elapsed_sec = 0.0

    ema_model: DominionTransformer | None = None
    ema_ready = False
    if args.ema_decay > 0.0:
        ema_model = copy.deepcopy(raw_model).to(device)
        ema_model.eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)

    if args.resume:
        raw_model, payload = load_checkpoint(args.resume, device=device, model=raw_model, optimizer=optimizer)
        start_upd = int(payload.get("update", 0))
        total_games = int(payload.get("total_games", 0))
        total_decisions = int(payload.get("total_decisions", 0))
        extra = payload.get("extra", {})
        total_truncated = int(extra.get("total_truncated", 0))
        prior_elapsed_sec = float(extra.get("elapsed_sec", 0.0))
        if ema_model is not None and "ema_state_dict" in payload:
            ema_model.load_state_dict(payload["ema_state_dict"])
            ema_ready = True
        print(
            f"Resumed from {args.resume} at update={start_upd}, "
            f"games={total_games}, decisions={total_decisions}, prior_time={prior_elapsed_sec/60:.1f}m",
            flush=True,
        )

    model: nn.Module = raw_model
    if args.compile and device.type == "cuda":
        # Symbolic batch dim avoids recompilation when active learner batch size varies with OpponentPool.
        model = torch.compile(raw_model, dynamic=True)

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    replays_dir = run_dir / "replays"
    replays_dir.mkdir(parents=True, exist_ok=True)
    pool_dir = run_dir / "pool"
    metrics_path = run_dir / "metrics.jsonl"

    rng = np.random.default_rng(args.seed + start_upd + 1)
    match_rng = np.random.default_rng(args.seed + start_upd + 13)
    if device.type == "cuda":
        act_gen = torch.Generator(device=device).manual_seed(args.seed + start_upd + 7)
    else:
        act_gen = torch.Generator(device="cpu").manual_seed(args.seed + start_upd + 7)

    if args.pool_device == "auto":
        pool_dev = device if device.type == "cuda" else torch.device("cpu")
    else:
        pool_dev = torch.device(args.pool_device)

    opponent_pool: OpponentPool | None = None
    if args.past_opponent_prob > 0.0:
        pool_dir.mkdir(parents=True, exist_ok=True)
        opponent_pool = OpponentPool(max_size=args.max_pool_size, device=pool_dev)
        if args.resume:
            for snap_path in sorted(pool_dir.glob("snap_upd*.pt")):
                snap_model, _ = load_checkpoint(snap_path, device=pool_dev)
                opponent_pool.add_snapshot(snap_model, label=snap_path.stem, rng=match_rng)
            if len(opponent_pool) > 0:
                print(
                    f"Restored {len(opponent_pool)} historical opponent snapshots onto {pool_dev} from {pool_dir}",
                    flush=True,
                )

    env_base_seed = args.seed * 100_000_000 + total_games + 10_000
    env = de.VecEnv(
        num_envs=args.num_envs,
        base_seed=env_base_seed,
        max_turns_per_player=args.max_turns,
        auto_reset=True,
        rust_threads=args.rust_threads,
        random_opening_prob=args.random_opening_prob,
        kingdom=args.kingdom,
    )
    collector = PerSeatRolloutCollector(
        env,
        gamma=1.0,
        gae_lambda=args.gae_lambda,
        opponent_pool=opponent_pool,
        past_opponent_prob=args.past_opponent_prob,
        match_rng=match_rng,
        active_opponents_per_rollout=args.active_opponents_per_rollout,
    )

    session_start = time.perf_counter()
    last_eval_wall = session_start
    session_games = 0
    session_decisions = 0
    session_roll_sec = 0.0
    session_upd_sec = 0.0
    capped_replays_saved = 0
    recent_rates: List[tuple[float, float]] = []  # (dec/s, games/s) per update
    latest_eval: dict | None = None

    print(
        f"Starting PPO self-play | kingdom={args.kingdom} params={n_params/1e6:.2f}M "
        f"(d={cfg.d_model}, L={cfg.n_layers}, H={cfg.n_heads}, ffn={cfg.ffn_dim}) "
        f"device={device} precision={args.precision} compile={args.compile and device.type == 'cuda'} "
        f"envs={args.num_envs} rollout_steps={args.rollout_steps} ep={args.epochs} mb={args.minibatch_size} "
        f"lr={args.lr:.1e}->{args.lr_end if args.lr_end is not None else args.lr:.1e} "
        f"ent={args.ent_coef:.3f}->{args.ent_coef_end if args.ent_coef_end is not None else args.ent_coef:.3f} "
        f"open_ent={args.opening_ent_coef if args.opening_ent_coef is not None else args.ent_coef:.3f}->"
        f"{args.opening_ent_coef_end if args.opening_ent_coef_end is not None else (args.opening_ent_coef if args.opening_ent_coef is not None else args.ent_coef):.3f} "
        f"rand_open={args.random_opening_prob:.2f}->{args.random_opening_prob_end if args.random_opening_prob_end is not None else args.random_opening_prob:.2f} "
        f"(decay_start={args.lr_decay_start_frac:.2f}) "
        f"ema={args.ema_decay:.3f}(@{args.ema_start_upd}) "
        f"past_opp={args.past_opponent_prob:.2f} (pool_dev={pool_dev}, k={args.active_opponents_per_rollout}, snap_every={args.snapshot_every}) "
        f"updates={args.updates or 'inf'} max_min={args.max_minutes or 'inf'} max_games={args.max_games or 'inf'} run_dir={run_dir}",
        flush=True,
    )

    upd = start_upd
    session_updates = 0
    did_final_eval = False

    while True:
        if args.updates > 0 and session_updates >= args.updates:
            break
        if args.max_minutes > 0.0 and (time.perf_counter() - session_start) >= args.max_minutes * 60.0:
            break
        if args.max_games > 0 and total_games >= args.max_games:
            break

        upd += 1
        session_updates += 1

        if args.max_games > 0:
            prog = min(1.0, max(0.0, total_games / max(args.max_games, 1)))
        elif args.updates > 0:
            prog = min(1.0, max(0.0, (session_updates - 1) / max(args.updates, 1)))
        elif args.max_minutes > 0.0:
            prog = min(1.0, max(0.0, (time.perf_counter() - session_start) / (args.max_minutes * 60.0)))
        else:
            prog = 0.0

        cur_rop = _flat_then_cosine(
            args.random_opening_prob, args.random_opening_prob_end, prog, args.lr_decay_start_frac
        )
        if args.random_opening_prob_end is not None:
            env.set_random_opening_prob(cur_rop)

        t0 = time.perf_counter()
        batch = collector.collect(
            model=model,
            min_steps=args.rollout_steps,
            device=device,
            precision=args.precision,
            bootstrap_open=True,
            generator=act_gen,
        )
        t_roll = time.perf_counter() - t0

        cur_lr = _flat_then_cosine(args.lr, args.lr_end, prog, args.lr_decay_start_frac)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr
        cur_ent_coef = _flat_then_cosine(args.ent_coef, args.ent_coef_end, prog, args.lr_decay_start_frac)
        base_open_ent = args.opening_ent_coef if args.opening_ent_coef is not None else args.ent_coef
        cur_open_ent_coef: float | None
        if args.opening_ent_coef is not None or args.opening_ent_coef_end is not None:
            cur_open_ent_coef = _flat_then_cosine(
                base_open_ent, args.opening_ent_coef_end, prog, args.lr_decay_start_frac
            )
        else:
            cur_open_ent_coef = None

        t1 = time.perf_counter()
        metrics = ppo_update(
            model=model,
            optimizer=optimizer,
            batch=batch,
            device=device,
            precision=args.precision,
            epochs=args.epochs,
            minibatch_size=args.minibatch_size,
            clip_eps=args.clip_eps,
            vf_coef=args.vf_coef,
            ent_coef=cur_ent_coef,
            opening_ent_coef=cur_open_ent_coef,
            opening_turns=args.opening_turns,
            rng=rng,
        )
        t_upd = time.perf_counter() - t1

        if ema_model is not None:
            if not ema_ready and upd >= args.ema_start_upd:
                ema_model.load_state_dict(raw_model.state_dict())
                ema_ready = True
            elif ema_ready:
                with torch.no_grad():
                    d = float(args.ema_decay)
                    for ep_t, lp_t in zip(ema_model.parameters(), raw_model.parameters()):
                        ep_t.mul_(d).add_(lp_t, alpha=1.0 - d)

        if opponent_pool is not None and args.snapshot_every > 0 and (upd % args.snapshot_every == 0):
            label = f"upd{upd:05d}"
            opponent_pool.add_snapshot(raw_model, label=label, rng=match_rng)
            torch.save(
                {
                    "model_config": raw_model.cfg.to_dict(),
                    "model_state_dict": {k: v.detach().cpu() for k, v in raw_model.state_dict().items()},
                    "update": upd,
                },
                pool_dir / f"snap_{label}.pt",
            )

        # Save the first few safety-capped replays automatically for inspection.
        if batch.truncated_games > 0 and capped_replays_saved < args.max_capped_replays:
            for ep in batch.finished_episodes:
                if ep.get("truncated") and "action_log" in ep and capped_replays_saved < args.max_capped_replays:
                    rep_json = de.export_replay_json(
                        int(ep["seed"]),
                        args.max_turns,
                        f"PPO P0 (upd {upd})",
                        f"PPO P1 (upd {upd})",
                        list(ep["action_log"]),
                        kingdom=str(ep.get("board_spec", args.kingdom)),
                    )
                    out_p = replays_dir / f"capped_upd{upd:05d}_seed{ep['seed']}.json"
                    out_p.write_text(rep_json, encoding="utf-8")
                    capped_replays_saved += 1

        total_games += batch.completed_games
        total_decisions += len(batch)
        total_truncated += batch.truncated_games
        session_games += batch.completed_games
        session_decisions += len(batch)
        session_roll_sec += t_roll
        session_upd_sec += t_upd

        step_sec = max(t_roll + t_upd, 1e-6)
        step_dec_s = len(batch) / step_sec
        step_games_s = batch.completed_games / step_sec
        recent_rates.append((step_dec_s, step_games_s))

        session_elapsed = time.perf_counter() - session_start
        total_elapsed = prior_elapsed_sec + session_elapsed
        avg_dec_s = session_decisions / max(session_elapsed, 1e-6)
        avg_games_s = session_games / max(session_elapsed, 1e-6)

        pool_str = ""
        hist_wr = None
        if opponent_pool is not None:
            if batch.hist_games > 0:
                hist_wr = (batch.hist_wins + 0.5 * batch.hist_draws) / batch.hist_games
                pool_str = f" pool={len(opponent_pool)}({hist_wr*100:4.1f}%/{batch.hist_games}g)"
            else:
                pool_str = f" pool={len(opponent_pool)}"

        print(
            f"[upd {upd:5d} | {total_elapsed/60:5.1f}m] "
            f"games={total_games:6d} (trunc={total_truncated}) "
            f"dec/s={step_dec_s:7.0f} (avg {avg_dec_s:6.0f}) "
            f"g/s={step_games_s:5.1f} (avg {avg_games_s:4.1f}) "
            f"pg={metrics['policy_loss']:+.4f} vf={metrics['value_loss']:.4f} "
            f"ent={metrics['entropy']:.3f} kl={metrics['approx_kl']:.4f} "
            f"turns={batch.mean_turns:4.1f}{pool_str} (roll={t_roll:.2f}s upd={t_upd:.2f}s)",
            flush=True,
        )

        _append_jsonl(
            metrics_path,
            {
                "type": "update",
                "update": upd,
                "elapsed_sec": round(total_elapsed, 2),
                "total_games": total_games,
                "total_decisions": total_decisions,
                "total_truncated": total_truncated,
                "batch_games": batch.completed_games,
                "batch_decisions": len(batch),
                "step_dec_per_sec": round(step_dec_s, 1),
                "step_games_per_sec": round(step_games_s, 2),
                "avg_dec_per_sec": round(avg_dec_s, 1),
                "avg_games_per_sec": round(avg_games_s, 2),
                "rollout_sec": round(t_roll, 3),
                "update_sec": round(t_upd, 3),
                "mean_turns": round(batch.mean_turns, 2),
                "mean_decisions": round(batch.mean_decisions, 1),
                "lr": round(cur_lr, 7),
                "ent_coef": round(cur_ent_coef, 5),
                "opening_ent_coef": round(cur_open_ent_coef if cur_open_ent_coef is not None else cur_ent_coef, 5),
                "random_opening_prob": round(cur_rop, 4),
                "pool_size": len(opponent_pool) if opponent_pool is not None else 0,
                "hist_games": batch.hist_games,
                "hist_win_rate": round(hist_wr, 4) if hist_wr is not None else None,
                **{k: round(v, 5) for k, v in metrics.items()},
            },
        )

        hit_upd_eval = args.eval_every > 0 and (upd % args.eval_every == 0)
        hit_time_eval = (
            args.eval_every_minutes > 0.0
            and (time.perf_counter() - last_eval_wall) >= args.eval_every_minutes * 60.0
        )
        is_last = (
            (args.updates > 0 and session_updates >= args.updates)
            or (args.max_minutes > 0.0 and (time.perf_counter() - session_start) >= args.max_minutes * 60.0)
            or (args.max_games > 0 and total_games >= args.max_games)
        )

        if hit_upd_eval or hit_time_eval or is_last:
            latest_eval = _run_checkpoint_eval(
                raw_model,
                optimizer,
                upd,
                total_games,
                total_decisions,
                total_truncated,
                total_elapsed,
                run_dir,
                metrics_path,
                args,
                device,
                ema_model=ema_model,
                ema_ready=ema_ready,
            )
            last_eval_wall = time.perf_counter()
            if is_last:
                did_final_eval = True

    if not did_final_eval and session_updates > 0:
        total_elapsed = prior_elapsed_sec + (time.perf_counter() - session_start)
        latest_eval = _run_checkpoint_eval(
            raw_model,
            optimizer,
            upd,
            total_games,
            total_decisions,
            total_truncated,
            total_elapsed,
            run_dir,
            metrics_path,
            args,
            device,
            ema_model=ema_model,
            ema_ready=ema_ready,
        )

    session_elapsed = time.perf_counter() - session_start
    train_sec = max(session_roll_sec + session_upd_sec, 1e-6)
    half = len(recent_rates) // 2
    steady_dec_s = float(np.mean([r[0] for r in recent_rates[half:]])) if recent_rates else 0.0
    steady_games_s = float(np.mean([r[1] for r in recent_rates[half:]])) if recent_rates else 0.0
    hrs_per_1m = (1_000_000.0 / steady_games_s / 3600.0) if steady_games_s > 0 else float("inf")
    cap_pct = (100.0 * total_truncated / total_games) if total_games > 0 else 0.0

    print("\n=== Run Summary ===")
    print(f"Updates: {upd} (this session: {session_updates}) | Elapsed: {session_elapsed/60:.2f} min")
    print(f"Games: {total_games:,} (this session: {session_games:,}) | Truncated: {total_truncated} ({cap_pct:.2f}%)")
    print(f"Steady-state train speed: {steady_dec_s:,.0f} dec/s | {steady_games_s:.2f} games/s")
    print(f"Rollout vs Update share:  {100*session_roll_sec/train_sec:.1f}% rollout / {100*session_upd_sec/train_sec:.1f}% PPO update")
    print(f"Projected cost per 1M games (at current game length): ~{hrs_per_1m:.1f} hours")
    print(f"Metrics log: {metrics_path}")
    print(f"Latest ckpt: {run_dir / 'checkpoints' / 'latest.pt'}")
    print(f"View replays: ./target/release/dominion serve --replays-dir {replays_dir}")
    print(f"Resume cmd:   PYTHONPATH=. .venv/bin/python python/train_ppo.py --resume {run_dir / 'checkpoints' / 'latest.pt'} --run-dir {run_dir} --device {device}")


if __name__ == "__main__":
    main()
