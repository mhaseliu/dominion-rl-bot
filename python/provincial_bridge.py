"""Clean bridge & benchmark harness between our PyTorch RL agent and unmodified techmatt/Provincial.

Supports:
- Exact observation translation matching Rust `src/obs.rs` (`Observation::from_state`)
- Deterministic sampling of strictly untouched `random_test` boards on the 19 shared Base 1E/2E cards
- Multi-chamber Provincial evolution (`provincial_cli evolve`)
- Seat-swapped head-to-head matches (`provincial_cli match`) inside unmodified Provincial's game engine
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

import dominion_env
from python.model import DominionTransformer, ModelConfig, act_with_model

NUM_PILES = int(dominion_env.NUM_PILES)
NUM_ACTIONS = int(dominion_env.NUM_ACTIONS)
ACTION_PASS = int(dominion_env.ACTION_PASS)
PILE_FEAT_DIM = int(dominion_env.PILE_FEAT_DIM)
GLOBAL_FEAT_DIM = int(dominion_env.GLOBAL_FEAT_DIM)
NUM_STATIC_CARD_FEATS = 23

# All 7 basic + 19 kingdom cards common to Base Set 1st Edition (Provincial) and 2nd Edition (ours).
BASIC_CARDS_RUST = ["Copper", "Silver", "Gold", "Estate", "Duchy", "Province", "Curse"]

SHARED_KINGDOM_CARDS_RUST = [
    "Chapel",
    "Cellar",
    "Moat",
    "Village",
    "Workshop",
    "Bureaucrat",
    "Gardens",
    "Militia",
    "Moneylender",
    "Remodel",
    "Smithy",
    "Throne Room",
    "Council Room",
    "Festival",
    "Laboratory",
    "Library",
    "Market",
    "Mine",
    "Witch",
]

# Canonical (cost, Card::id()) order matching src/card.rs `sample_random_board`.
RUST_CARD_META: Dict[str, Tuple[int, int, int, int]] = {
    # rust_name: (card_id, cost, initial_supply_2p, fixed_vp)
    "Copper": (0, 0, 46, 0),
    "Silver": (1, 3, 40, 0),
    "Gold": (2, 6, 30, 0),
    "Estate": (3, 2, 8, 1),
    "Duchy": (4, 5, 8, 3),
    "Province": (5, 8, 8, 6),
    "Curse": (6, 0, 10, -1),
    "Chapel": (7, 2, 10, 0),
    "Cellar": (8, 2, 10, 0),
    "Village": (12, 3, 10, 0),
    "Smithy": (14, 4, 10, 0),
    "Festival": (15, 5, 10, 0),
    "Market": (16, 5, 10, 0),
    "Workshop": (17, 3, 10, 0),
    "Gardens": (18, 4, 8, 0),
    "Moat": (19, 2, 10, 0),
    "Bureaucrat": (20, 4, 10, 0),
    "Militia": (21, 4, 10, 0),
    "Moneylender": (22, 4, 10, 0),
    "Remodel": (23, 4, 10, 0),
    "Throne Room": (24, 4, 10, 0),
    "Council Room": (26, 5, 10, 0),
    "Laboratory": (27, 5, 10, 0),
    "Library": (28, 5, 10, 0),
    "Mine": (29, 5, 10, 0),
    "Witch": (31, 5, 10, 0),
}

PROV_TO_RUST: Dict[str, str] = {name.lower(): name for name in RUST_CARD_META}
RUST_TO_PROV: Dict[str, str] = {name: name.lower() for name in RUST_CARD_META}

# PendingEffect::kind_index() mapping from src/state.rs (1-based -> global_feats index 4 + (k - 1)).
PENDING_KIND_INDEX: Dict[str, int] = {
    "chapel": 1,
    "cellar": 2,
    "workshop_gain": 6,
    "remodel_gain": 6,
    "mine_gain": 6,
    "remodel_trash": 8,
    "mine_trash": 9,
    "throne_room": 11,
    "library": 12,
    "moat": 16,
    "militia": 17,
    "bureaucrat": 18,
}


def canonical_kingdom_rust(kingdom_names: Sequence[str]) -> List[str]:
    """Canonicalizes 10 kingdom card names into Rust (cost, Card::id()) board order."""
    rust_names = []
    for raw in kingdom_names:
        key = raw.strip().lower()
        if key not in PROV_TO_RUST:
            raise ValueError(f"Card '{raw}' is not in the 19 shared Base 1E/2E kingdom cards")
        name = PROV_TO_RUST[key]
        if name in BASIC_CARDS_RUST:
            raise ValueError(f"Basic card '{name}' cannot be in kingdom list")
        rust_names.append(name)
    if len(set(rust_names)) != 10:
        raise ValueError(f"Expected 10 unique kingdom cards, got {rust_names}")
    rust_names.sort(key=lambda n: (RUST_CARD_META[n][1], RUST_CARD_META[n][0]))
    return rust_names


def sample_shared_heldout_boards(num_boards: int = 20, seed: int = 20261217) -> List[List[str]]:
    """Deterministically samples strictly untouched `random_test` boards from the 19 shared Base 1E/2E cards."""
    rng = random.Random(seed)
    boards: List[List[str]] = []
    seen: set = set()
    attempts = 0
    while len(boards) < num_boards:
        attempts += 1
        if attempts > 500_000:
            raise RuntimeError("Exhausted attempts while sampling shared held-out test boards")
        pick = canonical_kingdom_rust(rng.sample(SHARED_KINGDOM_CARDS_RUST, 10))
        spec = ",".join(pick)
        if spec in seen:
            continue
        if dominion_env.is_test_kingdom(spec):
            seen.add(spec)
            boards.append(pick)
    return boards


@dataclass
class BoardContext:
    """Precomputed exact Rust board metadata & static card features for a 17-pile board."""

    rust_names: List[str]           # length 17
    prov_names: List[str]           # length 17
    slot_of_prov: Dict[str, int]
    card_ids: np.ndarray            # (17,) int64
    static_feats: np.ndarray        # (17, 23) float32
    init_supply: np.ndarray         # (17,) float32
    fixed_vp: np.ndarray            # (17,) int32
    gardens_slot: Optional[int]
    province_slot: int

    @classmethod
    def from_kingdom(cls, kingdom_names: Sequence[str]) -> "BoardContext":
        k_rust = canonical_kingdom_rust(kingdom_names)
        spec = ",".join(k_rust)
        env = dominion_env.VecEnv.from_seeds([0], max_turns_per_player=100, auto_reset=False, rust_threads=1, kingdom=spec)
        obs = env.observe()
        card_ids = np.asarray(obs["pile_card_ids"][0], dtype=np.int64).copy()
        static_feats = np.asarray(obs["pile_feats"][0, :, :NUM_STATIC_CARD_FEATS], dtype=np.float32).copy()

        rust_names = list(dominion_env.board_card_names(spec))
        assert rust_names == BASIC_CARDS_RUST + k_rust, f"Board order mismatch: {rust_names}"
        prov_names = [RUST_TO_PROV[n] for n in rust_names]
        slot_of_prov = {p: i for i, p in enumerate(prov_names)}
        init_supply = np.array([RUST_CARD_META[n][2] for n in rust_names], dtype=np.float32)
        fixed_vp = np.array([RUST_CARD_META[n][3] for n in rust_names], dtype=np.int32)
        gardens_slot = slot_of_prov.get("gardens")
        province_slot = slot_of_prov["province"]
        return cls(
            rust_names=rust_names,
            prov_names=prov_names,
            slot_of_prov=slot_of_prov,
            card_ids=card_ids,
            static_feats=static_feats,
            init_supply=init_supply,
            fixed_vp=fixed_vp,
            gardens_slot=gardens_slot,
            province_slot=province_slot,
        )


def _counts_vec(board: BoardContext, count_map: Dict[str, int]) -> np.ndarray:
    arr = np.zeros(NUM_PILES, dtype=np.int32)
    for k, v in count_map.items():
        if v:
            arr[board.slot_of_prov[k.lower()]] = int(v)
    return arr


def _compute_vp(board: BoardContext, total_owned: np.ndarray) -> int:
    vp = int(np.dot(total_owned, board.fixed_vp))
    if board.gardens_slot is not None and total_owned[board.gardens_slot] > 0:
        total_cards = int(total_owned.sum())
        vp += int(total_owned[board.gardens_slot]) * (total_cards // 10)
    return vp


def build_obs_from_snapshot(
    board: BoardContext,
    snap: Dict[str, Any],
    *,
    chapel_remaining: Optional[int] = None,
    cellar_discarded: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """Translates a `provincial_cli` decision snapshot into the exact Rust Observation dict.

    Matches `src/obs.rs` (`Observation::from_state`) bit-for-bit on all 17x37 pile features,
    all 45 global features, and the 18-action legal mask.
    """
    seat = int(snap["seat"])
    turn_player = int(snap["turn_player"])
    phase = str(snap["phase"])
    kind = str(snap["decision_kind"])

    supply = _counts_vec(board, snap["supply"])
    trash = _counts_vec(board, snap["trash"])
    my_hand = _counts_vec(board, snap["my_hand"])
    my_draw = _counts_vec(board, snap["my_draw"])
    my_discard = _counts_vec(board, snap["my_discard"])
    my_in_play = _counts_vec(board, snap["my_in_play"])
    my_set_aside = _counts_vec(board, snap["my_set_aside"])
    opp_total_owned = _counts_vec(board, snap["opp_total_owned"])
    opp_in_play = _counts_vec(board, snap["opp_in_play"])

    my_known_0 = snap.get("my_known_0")
    my_known_1 = snap.get("my_known_1")
    known0_slot = board.slot_of_prov[my_known_0.lower()] if my_known_0 else -1
    known1_slot = board.slot_of_prov[my_known_1.lower()] if my_known_1 else -1

    opp_discard_top = snap.get("opp_discard_top")
    opp_disc_top_slot = board.slot_of_prov[opp_discard_top.lower()] if opp_discard_top else -1

    revealed = snap.get("revealed")
    revealed_slot = board.slot_of_prov[revealed.lower()] if revealed else -1

    # Total owned for self includes pending-held Library card (matching src/state.rs total_owned_by_card)
    my_total_owned = my_hand + my_draw + my_discard + my_in_play + my_set_aside
    if kind == "library" and revealed_slot >= 0:
        my_total_owned = my_total_owned.copy()
        my_total_owned[revealed_slot] += 1

    pile_feats = np.zeros((NUM_PILES, PILE_FEAT_DIM), dtype=np.float32)
    pile_feats[:, :NUM_STATIC_CARD_FEATS] = board.static_feats

    o = NUM_STATIC_CARD_FEATS
    pile_feats[:, o] = supply.astype(np.float32) / board.init_supply
    pile_feats[:, o + 1] = (supply == 0).astype(np.float32)
    pile_feats[:, o + 2] = trash.astype(np.float32) / 10.0

    pile_feats[:, o + 3] = my_hand.astype(np.float32) / 5.0
    pile_feats[:, o + 4] = my_draw.astype(np.float32) / 10.0
    pile_feats[:, o + 5] = my_discard.astype(np.float32) / 10.0
    pile_feats[:, o + 6] = my_in_play.astype(np.float32) / 5.0
    if known0_slot >= 0:
        pile_feats[known0_slot, o + 7] = 1.0
    if known1_slot >= 0:
        pile_feats[known1_slot, o + 8] = 1.0
    pile_feats[:, o + 9] = my_set_aside.astype(np.float32) / 5.0

    pile_feats[:, o + 10] = opp_total_owned.astype(np.float32) / 10.0
    pile_feats[:, o + 11] = opp_in_play.astype(np.float32) / 5.0
    if opp_disc_top_slot >= 0:
        pile_feats[opp_disc_top_slot, o + 12] = 1.0
    if revealed_slot >= 0:
        pile_feats[revealed_slot, o + 13] = 0.5  # single revealed card (rev_count / 2.0)

    g = np.zeros(GLOBAL_FEAT_DIM, dtype=np.float32)
    g[0] = 1.0  # active_turn_view is always True during a decision
    g[1] = 1.0 if turn_player == seat else 0.0

    is_pending = kind not in ("action", "buy")
    if not is_pending:
        g[2] = 1.0 if phase == "Action" else 0.0
        g[3] = 1.0 if phase == "Buy" else 0.0
    else:
        pk = PENDING_KIND_INDEX[kind]
        g[4 + (pk - 1)] = 1.0
        if kind == "chapel":
            rem = 4 if chapel_remaining is None else int(chapel_remaining)
            g[23] = float(rem) / 4.0
        elif kind == "cellar":
            disc = 0 if cellar_discarded is None else int(cellar_discarded)
            g[23] = float(disc) / 4.0
        elif kind == "militia":
            rem = max(0, int(snap["my_hand_len"]) - 3)
            g[23] = float(rem) / 4.0
        else:
            g[23] = 0.25  # 1 / 4.0

        if kind in ("workshop_gain", "remodel_gain", "mine_gain"):
            g[24] = float(snap["gain_max_cost"]) / 8.0
            if kind == "mine_gain":
                g[25] = 1.0  # treasure_only
                g[26] = 1.0  # to_hand

    g[27] = float(snap["turn_actions"]) / 5.0
    g[28] = float(snap["turn_buys"]) / 4.0
    g[29] = float(snap["turn_coins"]) / 12.0
    g[30] = 0.0  # merchant_bonus (Merchant is Base 2E only)

    g[31] = float(snap["turn_number"]) / 20.0
    g[32] = 1.0 if seat == 0 else 0.0
    g[33] = float(int((supply == 0).sum())) / 3.0
    g[34] = float(int(supply[board.province_slot])) / 8.0

    my_vp = float(_compute_vp(board, my_total_owned))
    opp_vp = float(_compute_vp(board, opp_total_owned))
    g[35] = my_vp / 30.0
    g[36] = opp_vp / 30.0
    g[37] = (my_vp - opp_vp) / 20.0

    g[38] = float(snap["my_hand_len"]) / 10.0
    g[39] = float(snap["my_draw_len"]) / 20.0
    g[40] = float(snap["my_discard_len"]) / 20.0
    g[41] = float(snap["my_set_aside_len"]) / 5.0
    g[42] = float(snap["opp_hand_len"]) / 10.0
    g[43] = float(snap["opp_draw_len"]) / 20.0
    g[44] = float(snap["opp_discard_len"]) / 20.0

    # Legal action mask (18,)
    legal_mask = np.zeros(NUM_ACTIONS, dtype=bool)
    if kind == "moat":
        legal_mask[board.slot_of_prov["moat"]] = True
        legal_mask[ACTION_PASS] = True
    elif kind == "library":
        legal_mask[revealed_slot] = True
        legal_mask[ACTION_PASS] = True
    elif kind == "chapel":
        rem = 4 if chapel_remaining is None else int(chapel_remaining)
        if rem > 0:
            legal_mask[:NUM_PILES] = my_hand > 0
        legal_mask[ACTION_PASS] = True
    elif kind == "cellar":
        legal_mask[:NUM_PILES] = my_hand > 0
        legal_mask[ACTION_PASS] = True
    elif kind == "militia":
        if int(snap["my_hand_len"]) > 3:
            legal_mask[:NUM_PILES] = my_hand > 0
    else:
        for cname in snap["choices"]:
            legal_mask[board.slot_of_prov[cname.lower()]] = True
        if int(snap["min_cards"]) == 0:
            legal_mask[ACTION_PASS] = True

    return {
        "pile_card_ids": board.card_ids.copy(),
        "pile_feats": pile_feats,
        "global_feats": g,
        "legal_mask": legal_mask,
    }


def _select_greedy_action(model: DominionTransformer, obs: Dict[str, np.ndarray], device: torch.device) -> int:
    cid = torch.from_numpy(obs["pile_card_ids"][None, :]).to(device)
    pf = torch.from_numpy(obs["pile_feats"][None, :, :]).to(device)
    gf = torch.from_numpy(obs["global_feats"][None, :]).to(device)
    lm = torch.from_numpy(obs["legal_mask"][None, :]).to(device)
    actions, _, _, _ = act_with_model(model, pf, gf, lm, deterministic=True, pile_card_ids=cid)
    return int(actions[0].item())


def decide_provincial_response(
    model: DominionTransformer,
    board: BoardContext,
    snap: Dict[str, Any],
    device: torch.device,
) -> str:
    """Queries our RL model (sequentially for Chapel/Cellar/Militia) and formats a provincial_cli reply."""
    kind = str(snap["decision_kind"])

    # Discrete yes/no prompts
    if kind == "moat":
        obs = build_obs_from_snapshot(board, snap)
        act = _select_greedy_action(model, obs, device)
        return "CHOICE 0" if act != ACTION_PASS else "CHOICE 1"

    if kind == "library":
        obs = build_obs_from_snapshot(board, snap)
        act = _select_greedy_action(model, obs, device)
        # Provincial EventLibrary: choice 0 = set aside (our PASS), choice 1 = keep in hand (our slot)
        return "CHOICE 0" if act == ACTION_PASS else "CHOICE 1"

    # Multi-card prompts simulated sequentially exactly as in src/engine.rs
    if kind == "chapel":
        cur = dict(snap)
        cur["my_hand"] = dict(snap["my_hand"])
        cur["trash"] = dict(snap["trash"])
        picked: List[str] = []
        max_picks = min(4, int(snap["max_cards"]))
        for step in range(max_picks):
            if int(cur["my_hand_len"]) <= 0:
                break
            rem = 4 - step
            obs = build_obs_from_snapshot(board, cur, chapel_remaining=rem)
            act = _select_greedy_action(model, obs, device)
            if act == ACTION_PASS:
                break
            cname = board.prov_names[act]
            assert cur["my_hand"].get(cname, 0) > 0, f"Illegal Chapel pick {cname}"
            picked.append(cname)
            cur["my_hand"][cname] -= 1
            cur["my_hand_len"] = int(cur["my_hand_len"]) - 1
            cur["trash"][cname] = cur["trash"].get(cname, 0) + 1
        return "PASS" if not picked else "CARDS " + "|".join(picked)

    if kind == "cellar":
        cur = dict(snap)
        cur["my_hand"] = dict(snap["my_hand"])
        cur["my_discard"] = dict(snap["my_discard"])
        picked = []
        max_picks = int(snap["max_cards"])
        for step in range(max_picks):
            if int(cur["my_hand_len"]) <= 0:
                break
            obs = build_obs_from_snapshot(board, cur, cellar_discarded=step)
            act = _select_greedy_action(model, obs, device)
            if act == ACTION_PASS:
                break
            cname = board.prov_names[act]
            assert cur["my_hand"].get(cname, 0) > 0, f"Illegal Cellar pick {cname}"
            picked.append(cname)
            cur["my_hand"][cname] -= 1
            cur["my_hand_len"] = int(cur["my_hand_len"]) - 1
            cur["my_discard"][cname] = cur["my_discard"].get(cname, 0) + 1
            cur["my_discard_len"] = int(cur["my_discard_len"]) + 1
        return "PASS" if not picked else "CARDS " + "|".join(picked)

    if kind == "militia":
        cur = dict(snap)
        cur["my_hand"] = dict(snap["my_hand"])
        cur["my_discard"] = dict(snap["my_discard"])
        picked = []
        need = int(snap["min_cards"])
        for _ in range(need):
            obs = build_obs_from_snapshot(board, cur)
            act = _select_greedy_action(model, obs, device)
            assert act != ACTION_PASS, "PASS chosen for mandatory Militia discard"
            cname = board.prov_names[act]
            assert cur["my_hand"].get(cname, 0) > 0, f"Illegal Militia discard {cname}"
            picked.append(cname)
            cur["my_hand"][cname] -= 1
            cur["my_hand_len"] = int(cur["my_hand_len"]) - 1
            cur["my_discard"][cname] = cur["my_discard"].get(cname, 0) + 1
            cur["my_discard_len"] = int(cur["my_discard_len"]) + 1
        return "CARDS " + "|".join(picked)

    # Single-card (or optional Pass) decisions
    obs = build_obs_from_snapshot(board, snap)
    act = _select_greedy_action(model, obs, device)
    if act == ACTION_PASS:
        assert int(snap["min_cards"]) == 0, f"PASS chosen for mandatory decision {kind}"
        return "PASS"
    return "CARDS " + board.prov_names[act]


def load_policy_model(checkpoint_path: str, which: str = "ema", device: torch.device = torch.device("cpu")) -> DominionTransformer:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = ModelConfig.from_dict(ckpt["model_config"])
    model = DominionTransformer(cfg).to(device)
    if which == "ema":
        state_dict = ckpt.get("ema_state_dict") or ckpt["model_state_dict"]
    elif which == "live":
        state_dict = ckpt["model_state_dict"]
    else:
        raise ValueError(f"which must be 'live' or 'ema', got {which}")
    model.load_state_dict(state_dict)
    model.eval()
    return model


def evolve_provincial_board(
    cli_path: str,
    data_dir: str,
    kingdom_rust: Sequence[str],
    gens: int = 32,
    chambers: int = 2,
    seed: int = 42,
    workdir: str = "/tmp/provincial_evolve_work",
) -> Dict[str, Any]:
    kingdom_prov = ",".join(RUST_TO_PROV[c] for c in canonical_kingdom_rust(kingdom_rust))
    cmd = [
        cli_path,
        "evolve",
        "--data-dir",
        data_dir,
        "--kingdom",
        kingdom_prov,
        "--gens",
        str(gens),
        "--chambers",
        str(chambers),
        "--seed",
        str(seed),
        "--workdir",
        workdir,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout.strip().splitlines()[-1])
    data["kingdom_rust"] = canonical_kingdom_rust(kingdom_rust)
    data["kingdom_prov"] = kingdom_prov
    return data


def run_match_vs_provincial(
    cli_path: str,
    data_dir: str,
    kingdom_rust: Sequence[str],
    menu: str,
    model: DominionTransformer,
    pairs: int = 100,
    seed: int = 10000,
    opponent: str = "provincial",
    device: torch.device = torch.device("cpu"),
) -> Dict[str, Any]:
    board = BoardContext.from_kingdom(kingdom_rust)
    kingdom_prov = ",".join(board.prov_names[7:])
    cmd = [
        cli_path,
        "match",
        "--data-dir",
        data_dir,
        "--kingdom",
        kingdom_prov,
        "--opponent",
        opponent,
        "--pairs",
        str(pairs),
        "--seed",
        str(seed),
    ]
    if opponent == "provincial":
        cmd.extend(["--menu", menu])

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    pair_scores: Dict[int, List[float]] = {}
    summary: Optional[Dict[str, Any]] = None
    t0 = time.perf_counter()

    try:
        with torch.inference_mode():
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                msg = json.loads(line)
                mtype = msg["type"]
                if mtype == "ready":
                    continue
                elif mtype == "decision":
                    reply = decide_provincial_response(model, board, msg, device)
                    proc.stdin.write(reply + "\n")
                    proc.stdin.flush()
                elif mtype == "game_end":
                    pidx = int(msg["pair"])
                    pair_scores.setdefault(pidx, []).append(float(msg["rl_score"]))
                elif mtype == "summary":
                    summary = msg
                    break
                else:
                    raise RuntimeError(f"Unexpected message type from provincial_cli: {mtype}")
    finally:
        proc.stdin.close()
        stderr_text = proc.stderr.read()
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"provincial_cli exited with code {ret}:\n{stderr_text}")

    assert summary is not None, "provincial_cli ended without summary"
    elapsed = time.perf_counter() - t0

    # Paired 95% confidence interval over seat-swapped pairs (mean pair score in {0, 0.25, 0.5, 0.75, 1.0})
    pmeans = np.array([sum(v) / len(v) for _, v in sorted(pair_scores.items())], dtype=np.float64)
    mean_wr = float(pmeans.mean())
    se = float(pmeans.std(ddof=1) / math.sqrt(len(pmeans))) if len(pmeans) > 1 else 0.0
    ci_lo = max(0.0, mean_wr - 1.96 * se)
    ci_hi = min(1.0, mean_wr + 1.96 * se)

    summary["pair_mean_win_rate"] = round(mean_wr, 5)
    summary["pair_ci95"] = [round(ci_lo, 5), round(ci_hi, 5)]
    summary["pair_se"] = round(se, 5)
    summary["elapsed_s"] = round(elapsed, 2)
    summary["kingdom_rust"] = board.rust_names[7:]
    summary["menu"] = menu
    summary["opponent"] = opponent
    return summary


def _evolve_worker(args: Tuple[str, str, str, str, List[str], int, int, int, str]) -> Dict[str, Any]:
    cli_path, data_dir, bid, split, kingdom_rust, gens, chambers, seed, workdir = args
    t0 = time.perf_counter()
    res = evolve_provincial_board(
        cli_path=cli_path,
        data_dir=data_dir,
        kingdom_rust=kingdom_rust,
        gens=gens,
        chambers=chambers,
        seed=seed,
        workdir=workdir,
    )
    res["id"] = bid
    res["split"] = split
    res["wall_s"] = round(time.perf_counter() - t0, 2)
    return res


def _match_worker(args: Tuple[str, str, List[str], str, str, str, int, int, str]) -> Dict[str, Any]:
    cli_path, data_dir, kingdom_rust, menu, ckpt_path, which, pairs, seed, opponent = args
    torch.set_num_threads(1)
    device = torch.device("cpu")
    model = load_policy_model(ckpt_path, which=which, device=device)
    return run_match_vs_provincial(
        cli_path=cli_path,
        data_dir=data_dir,
        kingdom_rust=kingdom_rust,
        menu=menu,
        model=model,
        pairs=pairs,
        seed=seed,
        opponent=opponent,
        device=device,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evolve and evaluate against unmodified techmatt/Provincial.")
    parser.add_argument("--cli", default="benchmarks/provincial/provincial_cli")
    parser.add_argument("--data-dir", default="/tmp/Provincial/bin")
    parser.add_argument("--checkpoint", default="runs/modal_base2e_3m_seed1/checkpoints/latest.pt")
    parser.add_argument("--out-dir", default="runs/modal_base2e_3m_seed1/provincial_bench")
    parser.add_argument("--num-boards", type=int, default=20, help="Number of untouched random_test 19-card boards")
    parser.add_argument("--board-seed", type=int, default=20261217)
    parser.add_argument("--gens", type=int, default=32)
    parser.add_argument("--chambers", type=int, default=2)
    parser.add_argument("--pairs", type=int, default=100)
    parser.add_argument("--evolve-workers", type=int, default=2)
    parser.add_argument("--match-workers", type=int, default=4)
    parser.add_argument("--skip-evolve", action="store_true", help="Reuse existing champions.json in out-dir")
    parser.add_argument("--eval-only-which", choices=["both", "live", "ema"], default="both")
    parser.add_argument("--include-big-money-check", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    champs_path = out_dir / "champions.json"

    # Fixed preset + strictly untouched random_test boards on the 19 shared Base 1E/2E cards
    attack_engine = canonical_kingdom_rust(
        ["Chapel", "Moat", "Village", "Militia", "Smithy", "Throne Room", "Festival", "Laboratory", "Market", "Witch"]
    )
    random_boards = sample_shared_heldout_boards(args.num_boards, seed=args.board_seed)

    board_specs: List[Dict[str, Any]] = [
        {"id": "attack_engine", "split": "preset", "kingdom_rust": attack_engine},
    ]
    for i, b in enumerate(random_boards):
        board_specs.append({"id": f"rand_test_{i:02d}", "split": "random_test", "kingdom_rust": b})

    # Stage 1: Evolve Provincial champions (resumable per board!)
    champions: Dict[str, Dict[str, Any]] = {}
    if champs_path.exists():
        champions = json.loads(champs_path.read_text())

    if not args.skip_evolve:
        print(
            f"=== Stage 1: Evolving Provincial champions ({len(board_specs)} boards, "
            f"{args.gens} gens x {args.chambers} chambers, workers={args.evolve_workers}) ===",
            flush=True,
        )
        pending_tasks = []
        done_count = 0
        for idx, spec in enumerate(board_specs):
            bid = spec["id"]
            if bid in champions and champions[bid].get("gens") == args.gens and champions[bid].get("chambers") == args.chambers:
                done_count += 1
                print(f"[{done_count:2d}/{len(board_specs)}] {bid}: cached ({champions[bid]['best_menu']})", flush=True)
                continue
            workdir = f"/tmp/provincial_evolve_work/{bid}"
            pending_tasks.append(
                (
                    args.cli,
                    args.data_dir,
                    bid,
                    spec["split"],
                    spec["kingdom_rust"],
                    args.gens,
                    args.chambers,
                    args.board_seed + idx * 101,
                    workdir,
                )
            )

        if pending_tasks:
            t_stage1 = time.perf_counter()
            if args.evolve_workers <= 1:
                for task in pending_tasks:
                    res = _evolve_worker(task)
                    bid = res["id"]
                    champions[bid] = res
                    champs_path.write_text(json.dumps(champions, indent=2) + "\n")
                    done_count += 1
                    print(
                        f"[{done_count:2d}/{len(board_specs)}] {bid} ({res['wall_s']:.1f}s, "
                        f"vs BM={res['vs_big_money_win_rate']*100:.1f}%): {res['best_menu']}",
                        flush=True,
                    )
            else:
                with concurrent.futures.ProcessPoolExecutor(max_workers=args.evolve_workers) as pool:
                    futs = [pool.submit(_evolve_worker, task) for task in pending_tasks]
                    for fut in concurrent.futures.as_completed(futs):
                        res = fut.result()
                        bid = res["id"]
                        champions[bid] = res
                        champs_path.write_text(json.dumps(champions, indent=2) + "\n")
                        done_count += 1
                        print(
                            f"[{done_count:2d}/{len(board_specs)}] {bid} ({res['wall_s']:.1f}s, "
                            f"vs BM={res['vs_big_money_win_rate']*100:.1f}%, "
                            f"total={time.perf_counter() - t_stage1:.0f}s): {res['best_menu']}",
                            flush=True,
                        )

    # Stage 2: Head-to-head matches inside unmodified Provincial
    which_list = ["live", "ema"] if args.eval_only_which == "both" else [args.eval_only_which]
    results: Dict[str, Any] = {
        "checkpoint": args.checkpoint,
        "gens": args.gens,
        "chambers": args.chambers,
        "pairs_per_board": args.pairs,
        "board_seed": args.board_seed,
        "boards": {},
    }

    for which in which_list:
        print(f"\n=== Stage 2: Running {args.pairs}-pair matches ({which.upper()} vs Provincial) ===", flush=True)
        tasks = []
        for idx, spec in enumerate(board_specs):
            bid = spec["id"]
            champ = champions[bid]
            tasks.append(
                (
                    args.cli,
                    args.data_dir,
                    spec["kingdom_rust"],
                    champ["best_menu"],
                    args.checkpoint,
                    which,
                    args.pairs,
                    50_000 + idx * 10_000,
                    "provincial",
                )
            )

        board_outputs: List[Dict[str, Any]] = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.match_workers) as pool:
            for spec, out in zip(board_specs, pool.map(_match_worker, tasks)):
                bid = spec["id"]
                out["id"] = bid
                out["split"] = spec["split"]
                board_outputs.append(out)
                results["boards"].setdefault(bid, {"split": spec["split"], "kingdom_rust": spec["kingdom_rust"], "provincial_menu": champions[bid]["best_menu"]})
                results["boards"][bid][which] = out
                print(
                    f"  {bid:14s} [{which:4s}] WR={out['pair_mean_win_rate']*100:5.1f}% "
                    f"[{out['pair_ci95'][0]*100:5.1f}%, {out['pair_ci95'][1]*100:5.1f}%] "
                    f"(W/D/L={out['wins']}/{out['draws']}/{out['losses']}, trunc={out['truncations']}, "
                    f"turns={out['mean_turns']:.1f}, {out['elapsed_s']:.1f}s)",
                    flush=True,
                )

        # Aggregate across the strictly untouched random_test boards (treating board as unit of replication!)
        rt_wrs = np.array([o["pair_mean_win_rate"] for o in board_outputs if o["split"] == "random_test"], dtype=np.float64)
        mean_rt = float(rt_wrs.mean())
        se_rt = float(rt_wrs.std(ddof=1) / math.sqrt(len(rt_wrs))) if len(rt_wrs) > 1 else 0.0
        boards_won = int((rt_wrs > 0.5).sum())
        boards_tied = int((rt_wrs == 0.5).sum())
        boards_lost = int((rt_wrs < 0.5).sum())
        total_trunc = int(sum(o["truncations"] for o in board_outputs))
        results[f"random_test_summary_{which}"] = {
            "num_boards": int(len(rt_wrs)),
            "games_per_board": args.pairs * 2,
            "total_games": int(len(rt_wrs) * args.pairs * 2),
            "mean_win_rate": round(mean_rt, 5),
            "board_std": round(float(rt_wrs.std(ddof=1)), 5) if len(rt_wrs) > 1 else 0.0,
            "board_se": round(se_rt, 5),
            "board_ci95": [round(max(0.0, mean_rt - 1.96 * se_rt), 5), round(min(1.0, mean_rt + 1.96 * se_rt), 5)],
            "median_win_rate": round(float(np.median(rt_wrs)), 5),
            "min_win_rate": round(float(rt_wrs.min()), 5),
            "max_win_rate": round(float(rt_wrs.max()), 5),
            "boards_won_tied_lost": [boards_won, boards_tied, boards_lost],
            "total_truncations": total_trunc,
        }
        print(
            f"--> RANDOM_TEST ({len(rt_wrs)} boards, {which.upper()}): "
            f"mean={mean_rt*100:.2f}% ± {1.96*se_rt*100:.2f}% (95% CI across boards), "
            f"median={float(np.median(rt_wrs))*100:.1f}%, "
            f"boards W/T/L={boards_won}/{boards_tied}/{boards_lost}, trunc={total_trunc}",
            flush=True,
        )

    if args.include_big_money_check:
        print(f"\n=== Optional Sanity Check: EMA vs Provincial BigMoney ({args.pairs} pairs on attack_engine + first 5 rand_test) ===", flush=True)
        bm_specs = board_specs[:6]
        bm_tasks = [
            (args.cli, args.data_dir, s["kingdom_rust"], "", args.checkpoint, "ema", args.pairs, 90_000 + i * 1000, "big_money")
            for i, s in enumerate(bm_specs)
        ]
        bm_out = {}
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.match_workers) as pool:
            for s, out in zip(bm_specs, pool.map(_match_worker, bm_tasks)):
                bm_out[s["id"]] = out
                print(f"  {s['id']:14s} [ema vs ProvBM] WR={out['pair_mean_win_rate']*100:5.1f}%", flush=True)
        results["provincial_big_money_check"] = bm_out

    out_json = out_dir / "results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nSaved full results to {out_json}", flush=True)


if __name__ == "__main__":
    main()
