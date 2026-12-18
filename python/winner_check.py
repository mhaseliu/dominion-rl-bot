"""Phase 3 diagnostic: supervised winner prediction on whole-game held-out validation sets.

Trains the exact DominionTransformer value head (and a trivial scoreboard baseline using only
VP lead, turn number, and Provinces remaining) on logged bot/noisy games, reports MSE and accuracy
by game stage, and discards all trained weights afterward so RL remains pure self-play.
"""

from __future__ import annotations

import argparse
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

import dominion_env as de
from python.model import DominionTransformer, ModelConfig, resolve_device


class TrivialScoreboardBaseline(nn.Module):
    """Baseline seeing ONLY (vp_lead, turn_number, provinces_left)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 32),
            nn.GELU(),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def stage_metrics(
    preds: np.ndarray, targets: np.ndarray, turns: np.ndarray
) -> Dict[str, Tuple[float, float, int]]:
    stages = [
        ("Early (T1-5)", (turns >= 1) & (turns <= 5)),
        ("Mid   (T6-10)", (turns >= 6) & (turns <= 10)),
        ("Late  (T11+)", turns >= 11),
        ("Overall", np.ones_like(turns, dtype=bool)),
    ]
    out: Dict[str, Tuple[float, float, int]] = {}
    for label, sel in stages:
        p = preds[sel]
        y = targets[sel]
        n = int(sel.sum())
        if n == 0:
            out[label] = (float("nan"), float("nan"), 0)
            continue
        mse = float(np.mean((p - y) ** 2))
        decisive = y != 0.0
        acc = float(np.mean((p[decisive] > 0.0) == (y[decisive] > 0.0))) if np.any(decisive) else float("nan")
        out[label] = (mse, acc, n)
    return out


def train_and_eval_baseline(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_val: np.ndarray,
    device: torch.device,
    epochs: int = 8,
    batch_size: int = 512,
    seed: int = 42,
) -> np.ndarray:
    torch.manual_seed(seed)
    model = TrivialScoreboardBaseline().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    rng = np.random.default_rng(seed)

    x_tr_t = torch.from_numpy(x_tr)
    y_tr_t = torch.from_numpy(y_tr)
    n = x_tr.shape[0]

    model.train()
    for _ in range(epochs):
        perm = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            xb = x_tr_t[idx].to(device)
            yb = y_tr_t[idx].to(device)
            opt.zero_grad(set_to_none=True)
            loss = ((model(xb) - yb) ** 2).mean()
            loss.backward()
            opt.step()

    model.eval()
    with torch.no_grad():
        preds = model(torch.from_numpy(x_val).to(device)).cpu().numpy()
    return preds


def train_and_eval_transformer(
    c_tr: np.ndarray,
    p_tr: np.ndarray,
    g_tr: np.ndarray,
    y_tr: np.ndarray,
    c_val: np.ndarray,
    p_val: np.ndarray,
    g_val: np.ndarray,
    device: torch.device,
    epochs: int = 8,
    batch_size: int = 256,
    seed: int = 42,
) -> np.ndarray:
    torch.manual_seed(seed)
    model = DominionTransformer(
        ModelConfig(
            num_piles=int(de.NUM_PILES),
            pile_feat_dim=int(de.PILE_FEAT_DIM),
            global_feat_dim=int(de.GLOBAL_FEAT_DIM),
        )
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(seed)

    c_tr_t = torch.from_numpy(c_tr)
    p_tr_t = torch.from_numpy(p_tr)
    g_tr_t = torch.from_numpy(g_tr)
    y_tr_t = torch.from_numpy(y_tr)
    n = p_tr.shape[0]

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n)
        losses = []
        for s in range(0, n, batch_size):
            idx = perm[s : s + batch_size]
            cb = c_tr_t[idx].to(device)
            pb = p_tr_t[idx].to(device)
            gb = g_tr_t[idx].to(device)
            yb = y_tr_t[idx].to(device)
            opt.zero_grad(set_to_none=True)
            pred = model.predict_value(pb, gb, pile_card_ids=cb)
            loss = ((pred - yb) ** 2).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            losses.append(float(loss.item()))
        if ep in (1, epochs):
            print(f"  Transformer epoch {ep:2d}/{epochs} train MSE={np.mean(losses):.4f}")

    model.eval()
    val_preds = []
    with torch.no_grad():
        for s in range(0, p_val.shape[0], 512):
            cb = torch.from_numpy(c_val[s : s + 512]).to(device)
            pb = torch.from_numpy(p_val[s : s + 512]).to(device)
            gb = torch.from_numpy(g_val[s : s + 512]).to(device)
            val_preds.append(model.predict_value(pb, gb, pile_card_ids=cb).cpu().numpy())
    # Weights are intentionally NOT saved; discarded upon function exit so RL starts from scratch.
    return np.concatenate(val_preds, axis=0)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 3 whole-game held-out winner-prediction diagnostic")
    ap.add_argument("--kingdom", type=str, default="kingdom1")
    ap.add_argument("--num-games", type=int, default=3000)
    ap.add_argument("--base-seed", type=int, default=42000)
    ap.add_argument("--noise-eps", type=float, default=0.12)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--device", type=str, default="auto")
    args = ap.parse_args()

    device = resolve_device(args.device)
    t0 = time.perf_counter()
    ds = de.generate_winner_dataset(
        num_games=args.num_games,
        base_seed=args.base_seed,
        noise_eps=args.noise_eps,
        max_samples_per_game=24,
        kingdom=args.kingdom,
    )
    t_gen = time.perf_counter() - t0

    game_ids = ds["game_id"]
    turns = ds["turn"]
    targets = ds["target"]
    cids = ds["pile_card_ids"]
    pile = ds["pile_feats"]
    glob = ds["global_feats"]
    # Trivial 3-feature scoreboard input: (VP lead, turn, Provinces left)
    trivial_x = np.stack(
        [ds["vp_lead"] / 20.0, turns.astype(np.float32) / 20.0, ds["provinces_left"] / 8.0],
        axis=1,
    ).astype(np.float32)

    # Strict whole-game train/val split (80/20 by game_id; zero game leakage)
    split_game = int(args.num_games * 0.8)
    tr_mask = game_ids < split_game
    val_mask = game_ids >= split_game
    assert len(set(game_ids[tr_mask].tolist()) & set(game_ids[val_mask].tolist())) == 0

    print(
        f"Generated {len(targets):,} positions from {args.num_games} games in {t_gen:.2f}s "
        f"(train={tr_mask.sum():,} from {split_game} games, val={val_mask.sum():,} from {args.num_games - split_game} held-out games, device={device})"
    )

    base_preds = train_and_eval_baseline(
        trivial_x[tr_mask], targets[tr_mask], trivial_x[val_mask], device=device, epochs=args.epochs
    )
    tf_preds = train_and_eval_transformer(
        cids[tr_mask],
        pile[tr_mask],
        glob[tr_mask],
        targets[tr_mask],
        cids[val_mask],
        pile[val_mask],
        glob[val_mask],
        device=device,
        epochs=args.epochs,
    )

    base_res = stage_metrics(base_preds, targets[val_mask], turns[val_mask])
    tf_res = stage_metrics(tf_preds, targets[val_mask], turns[val_mask])

    print("\nHeld-Out Whole-Game Winner Prediction (MSE ↓ / Accuracy ↑):")
    print(f"{'Stage':<15} | {'N':>6} | {'VP-Lead Baseline':^21} | {'Transformer (Full Obs)':^22} | {'Gain':^14}")
    print("-" * 88)
    for stage in ("Early (T1-5)", "Mid   (T6-10)", "Late  (T11+)", "Overall"):
        b_mse, b_acc, n = base_res[stage]
        t_mse, t_acc, _ = tf_res[stage]
        d_acc = (t_acc - b_acc) * 100.0
        d_mse = t_mse - b_mse
        print(
            f"{stage:<15} | {n:6d} | MSE {b_mse:.4f} · {b_acc*100:5.1f}% | "
            f"MSE {t_mse:.4f} · {t_acc*100:5.1f}% | {d_acc:+5.1f}% ({d_mse:+.4f})"
        )
    print("\n(Diagnostic weights discarded — RL training initializes fresh weights.)")


if __name__ == "__main__":
    main()
