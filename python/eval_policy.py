"""Batched checkpoint evaluation against frozen bots (seat-swapped pairs) and saved midgames."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

import dominion_env as de
from python.model import DominionTransformer, act_with_model, autocast_context


@dataclass
class EvalResult:
    opponent: str
    num_units: int  # pairs for ordinary matches; positions for midgames
    total_games: int
    mean_score: float
    ci95_low: float
    ci95_high: float
    wins: int
    losses: int
    draws: int
    truncated: int
    seat0_score: float
    seat1_score: float
    avg_turns: float


def _run_batched_games(
    env: de.VecEnv,
    policy_seats: np.ndarray,
    opponent_bot: str,
    model: DominionTransformer,
    device: torch.device,
    precision: str,
    deterministic: bool,
    eval_seed: int,
) -> List[dict]:
    """Run all envs in `env` (auto_reset=False) to completion with `model` playing `policy_seats`."""
    model.eval()
    n = env.num_envs
    obs = env.observe()
    gen = torch.Generator(device="cpu").manual_seed(eval_seed)
    outcomes: Dict[int, dict] = {}

    while len(outcomes) < n:
        active_mask = ~obs["is_over"]
        if not np.any(active_mask):
            break

        active_seats = obs["active_seat"]
        is_policy_turn = active_mask & (active_seats == policy_seats)
        is_bot_turn = active_mask & (active_seats != policy_seats)

        actions = np.full(n, de.ACTION_PASS, dtype=np.int64)

        if np.any(is_bot_turn):
            bot_acts = env.bot_actions(opponent_bot)
            actions[is_bot_turn] = bot_acts[is_bot_turn]

        if np.any(is_policy_turn):
            idx = np.nonzero(is_policy_turn)[0]
            with torch.no_grad(), autocast_context(device, precision):
                c_t = torch.from_numpy(obs["pile_card_ids"][idx]).to(device, non_blocking=True)
                p_t = torch.from_numpy(obs["pile_feats"][idx]).to(device, non_blocking=True)
                g_t = torch.from_numpy(obs["global_feats"][idx]).to(device, non_blocking=True)
                m_t = torch.from_numpy(obs["legal_mask"][idx]).to(device, non_blocking=True)
                act_t, _, _, _ = act_with_model(
                    model, p_t, g_t, m_t, deterministic=deterministic, generator=gen, pile_card_ids=c_t
                )
            actions[idx] = act_t.cpu().numpy().astype(np.int64)

        out = env.step(actions)
        obs = out["obs"]
        for ep in out["finished"]:
            outcomes[int(ep["env_idx"])] = ep

    return [outcomes[i] for i in range(n)]


def evaluate_vs_bot(
    model: DominionTransformer,
    opponent_bot: str,
    num_pairs: int = 100,
    base_seed: int = 8_000_000,
    max_turns_per_player: int = 100,
    device: torch.device = torch.device("cpu"),
    precision: str = "fp32",
    deterministic: bool = True,
    rust_threads: int = 0,
    kingdom: str = "kingdom1",
) -> EvalResult:
    """Evaluate `model` over `num_pairs` seat-swapped pairs with paired shuffle seeds."""
    seeds = []
    policy_seats = []
    for i in range(num_pairs):
        s = base_seed + i
        seeds.append(s)
        policy_seats.append(0)
        seeds.append(s)
        policy_seats.append(1)

    env = de.VecEnv.from_seeds(
        seeds,
        max_turns_per_player=max_turns_per_player,
        auto_reset=False,
        rust_threads=rust_threads,
        kingdom=kingdom,
    )
    p_seats = np.array(policy_seats, dtype=np.int64)
    episodes = _run_batched_games(
        env, p_seats, opponent_bot, model, device, precision, deterministic, eval_seed=base_seed ^ 0xABCDEF
    )

    pair_scores = np.zeros(num_pairs, dtype=np.float64)
    wins = losses = draws = truncated = 0
    s0_sum = s1_sum = turns_sum = 0.0

    for i in range(num_pairs):
        ep0 = episodes[2 * i]
        ep1 = episodes[2 * i + 1]
        pair_sc = []
        for seat, ep in ((0, ep0), (1, ep1)):
            turns_sum += 0.5 * (ep["turns0"] + ep["turns1"])
            if ep["truncated"]:
                truncated += 1
                sc = 0.5
            elif ep["winner"] == seat:
                wins += 1
                sc = 1.0
            elif ep["winner"] == -1:
                draws += 1
                sc = 0.5
            else:
                losses += 1
                sc = 0.0
            pair_sc.append(sc)
        pair_scores[i] = 0.5 * (pair_sc[0] + pair_sc[1])
        s0_sum += pair_sc[0]
        s1_sum += pair_sc[1]

    mean = float(pair_scores.mean())
    std = float(pair_scores.std(ddof=1)) if num_pairs > 1 else 0.0
    half_ci = 1.96 * std / np.sqrt(max(num_pairs, 1))
    total_games = 2 * num_pairs

    return EvalResult(
        opponent=opponent_bot,
        num_units=num_pairs,
        total_games=total_games,
        mean_score=mean,
        ci95_low=max(0.0, mean - half_ci),
        ci95_high=min(1.0, mean + half_ci),
        wins=wins,
        losses=losses,
        draws=draws,
        truncated=truncated,
        seat0_score=s0_sum / num_pairs,
        seat1_score=s1_sum / num_pairs,
        avg_turns=turns_sum / total_games,
    )


def evaluate_saved_midgames(
    model: DominionTransformer,
    midgames_path: str | Path = "data/saved_midgames.json",
    limit: int | None = None,
    device: torch.device = torch.device("cpu"),
    precision: str = "fp32",
    deterministic: bool = True,
    rust_threads: int = 0,
) -> EvalResult:
    """Evaluate `model` piloting the frozen partially-built engine midgame suite vs Big Money + Smithy."""
    suite = json.loads(Path(midgames_path).read_text())
    positions = suite["positions"][:limit] if limit is not None else suite["positions"]
    states_json = [json.dumps(p["state"]) for p in positions]
    policy_seats = np.array([int(p["pilot_seat"]) for p in positions], dtype=np.int64)

    env = de.VecEnv.from_states_json(states_json, auto_reset=False, rust_threads=rust_threads)
    episodes = _run_batched_games(
        env, policy_seats, "big_money_smithy", model, device, precision, deterministic, eval_seed=9_999_001
    )

    scores = np.zeros(len(positions), dtype=np.float64)
    wins = losses = draws = truncated = 0
    s0_scores, s1_scores = [], []
    turns_sum = 0.0

    for i, ep in enumerate(episodes):
        seat = int(policy_seats[i])
        turns_sum += 0.5 * (ep["turns0"] + ep["turns1"])
        if ep["truncated"]:
            truncated += 1
            sc = 0.5
        elif ep["winner"] == seat:
            wins += 1
            sc = 1.0
        elif ep["winner"] == -1:
            draws += 1
            sc = 0.5
        else:
            losses += 1
            sc = 0.0
        scores[i] = sc
        if seat == 0:
            s0_scores.append(sc)
        else:
            s1_scores.append(sc)

    n = len(scores)
    mean = float(scores.mean())
    std = float(scores.std(ddof=1)) if n > 1 else 0.0
    half_ci = 1.96 * std / np.sqrt(max(n, 1))

    return EvalResult(
        opponent="saved_midgames_vs_bms",
        num_units=n,
        total_games=n,
        mean_score=mean,
        ci95_low=max(0.0, mean - half_ci),
        ci95_high=min(1.0, mean + half_ci),
        wins=wins,
        losses=losses,
        draws=draws,
        truncated=truncated,
        seat0_score=float(np.mean(s0_scores)) if s0_scores else 0.0,
        seat1_score=float(np.mean(s1_scores)) if s1_scores else 0.0,
        avg_turns=turns_sum / max(n, 1),
    )


def record_policy_vs_bot_replay(
    model: DominionTransformer,
    opponent_bot: str,
    seed: int,
    policy_seat: int = 0,
    policy_label: str = "PPO Agent",
    max_turns_per_player: int = 100,
    device: torch.device = torch.device("cpu"),
    precision: str = "fp32",
    deterministic: bool = True,
    kingdom: str = "kingdom1",
) -> tuple[str, dict]:
    """Play a single seeded game of `model` vs a frozen bot and return (replay_json, episode_info)."""
    env = de.VecEnv.from_seeds(
        [seed],
        max_turns_per_player=max_turns_per_player,
        auto_reset=False,
        rust_threads=1,
        kingdom=kingdom,
    )
    p_seats = np.array([policy_seat], dtype=np.int64)
    episodes = _run_batched_games(
        env, p_seats, opponent_bot, model, device, precision, deterministic, eval_seed=seed ^ 0x55AA1234
    )
    actions = env.action_logs()[0]
    bot_names = {
        "big_money": "Big Money",
        "big_money_smithy": "Big Money + Smithy",
        "big_money_best": "Big Money + Best Action",
        "engine": "Chapel-Festival-Smithy Engine",
        "gardens_rush": "Workshop-Gardens Rush",
    }
    opp_label = bot_names.get(opponent_bot, opponent_bot)
    s0_name = policy_label if policy_seat == 0 else opp_label
    s1_name = opp_label if policy_seat == 0 else policy_label
    board_spec = str(episodes[0].get("board_spec", kingdom))
    replay_json = de.export_replay_json(
        seed, max_turns_per_player, s0_name, s1_name, actions, kingdom=board_spec
    )
    return replay_json, episodes[0]
