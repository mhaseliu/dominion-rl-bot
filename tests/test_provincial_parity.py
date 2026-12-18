"""Strict parity & integration tests for the techmatt/Provincial benchmark bridge.

Verifies:
1. Bit-for-bit observation parity (max_abs_diff == 0.0 on all 17x37 pile features and all 45 global
   features) between Rust `Observation::from_state` and `python.provincial_bridge.build_obs_from_snapshot`
   across real game traces covering ALL 19 shared Base 1E/2E cards and every pending decision type.
2. Disjointness of sampled shared 19-card held-out test boards (`is_test_kingdom == True`).
3. End-to-end execution of C++ `provincial_cli` (`evolve` with 2 chambers, plus `match` on boards
   covering all 19 shared cards and Big Money sanity check).
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest
import torch

import dominion_env
from python.provincial_bridge import (
    ACTION_PASS,
    NUM_PILES,
    BoardContext,
    build_obs_from_snapshot,
    canonical_kingdom_rust,
    evolve_provincial_board,
    load_policy_model,
    run_match_vs_provincial,
    sample_shared_heldout_boards,
)

CLI_PATH = "benchmarks/provincial/provincial_cli"
DATA_DIR = "/tmp/Provincial/bin"
CKPT_PATH = "runs/modal_base2e_3m_seed1/checkpoints/latest.pt"


def _slots_to_prov_counts(board: BoardContext, slots: List[int]) -> Dict[str, int]:
    c: Dict[str, int] = {}
    for s in slots:
        name = board.prov_names[s]
        c[name] = c.get(name, 0) + 1
    return c


def _parse_pending_from_frame(
    board: BoardContext, frame: Dict[str, Any]
) -> Tuple[str, int, Optional[str], Optional[int], Optional[int], int]:
    """Extracts (decision_kind, gain_max_cost, revealed_prov, chapel_rem, cellar_disc, min_cards) from ReplayFrame."""
    label = frame["pending_label"]
    if label is None:
        return ("action" if frame["phase"] == "Action" else "buy"), 0, None, None, None, 0

    m = re.match(r"Chapel: trash up to (\d+) more card\(s\)", label)
    if m:
        return "chapel", 0, None, int(m.group(1)), None, 0

    m = re.match(r"Cellar: discard cards \((\d+) discarded so far\)", label)
    if m:
        return "cellar", 0, None, None, int(m.group(1)), 0

    m = re.match(r"Gain a (Supply card|Treasure) costing up to \$(\d+) to (discard|hand)", label)
    if m:
        kind_s, cost_s, dst_s = m.group(1), int(m.group(2)), m.group(3)
        if kind_s == "Treasure" and dst_s == "hand":
            return "mine_gain", cost_s, None, None, None, 1
        elif cost_s == 4:
            return "workshop_gain", cost_s, None, None, None, 1
        else:
            return "remodel_gain", cost_s, None, None, None, 1

    if label.startswith("Remodel: trash"):
        return "remodel_trash", 0, None, None, None, 1
    if label.startswith("Mine: trash"):
        return "mine_trash", 0, None, None, None, 0  # Base 2E optional in Rust
    if label.startswith("Throne Room: choose"):
        return "throne_room", 0, None, None, None, 0  # Base 2E optional in Rust

    m = re.match(r"Library: keep (.+) in hand or Pass to set aside", label)
    if m:
        return "library", 0, m.group(1).lower(), None, None, 0

    m = re.match(r"Moat: reveal Moat to block (.+) or Pass", label)
    if m:
        return "moat", 0, m.group(1).lower(), None, None, 0

    if label.startswith("Militia: discard"):
        seat = int(frame["active_seat"])
        need = max(0, len(frame["players"][seat]["hand"]) - 3)
        return "militia", 0, None, None, None, need

    if label.startswith("Bureaucrat: put a Victory"):
        return "bureaucrat", 0, None, None, None, 1

    raise AssertionError(f"Unexpected pending_label in 19-card shared game: {label!r}")


def _replay_frame_to_snapshot(
    board: BoardContext, frame: Dict[str, Any]
) -> Tuple[Dict[str, Any], Optional[int], Optional[int]]:
    """Converts a Rust ReplayFrame into the exact JSON snapshot dict emitted by `provincial_cli`."""
    seat = int(frame["active_seat"])
    opp = 1 - seat
    me = frame["players"][seat]
    op = frame["players"][opp]

    kind, gain_max_cost, revealed_prov, chapel_rem, cellar_disc, min_cards = _parse_pending_from_frame(board, frame)

    supply_map = {board.prov_names[i]: int(frame["supply"][i]) for i in range(NUM_PILES)}
    trash_map = _slots_to_prov_counts(board, frame["trash"])
    my_hand_map = _slots_to_prov_counts(board, me["hand"])
    my_draw_map = _slots_to_prov_counts(board, me["draw"])
    my_discard_map = _slots_to_prov_counts(board, me["discard"])
    my_in_play_map = _slots_to_prov_counts(board, me["in_play"])

    # Recover set_aside for self from total_owned - (hand + draw + discard + in_play) - held(Library)
    my_known_zones = Counter(me["hand"]) + Counter(me["draw"]) + Counter(me["discard"]) + Counter(me["in_play"])
    my_set_aside_map: Dict[str, int] = {}
    my_set_aside_len = 0
    for slot in range(NUM_PILES):
        diff = int(me["total_owned"][slot]) - int(my_known_zones[slot])
        if kind == "library" and revealed_prov == board.prov_names[slot]:
            diff -= 1
        assert diff >= 0, f"Negative set_aside diff for slot {slot}: {diff}"
        if diff > 0:
            my_set_aside_map[board.prov_names[slot]] = diff
            my_set_aside_len += diff

    opp_total_map = {board.prov_names[i]: int(op["total_owned"][i]) for i in range(NUM_PILES) if op["total_owned"][i] > 0}
    opp_in_play_map = _slots_to_prov_counts(board, op["in_play"])
    opp_discard_top = board.prov_names[op["discard_top"]] if op["discard_top"] is not None else None

    kt = int(me["known_top_count"])
    draw_list = me["draw"]
    my_known_0 = board.prov_names[draw_list[-1]] if kt >= 1 and len(draw_list) >= 1 else None
    my_known_1 = board.prov_names[draw_list[-2]] if kt >= 2 and len(draw_list) >= 2 else None

    # Choices derived from frame legal_mask slots
    choices = [board.prov_names[i] for i in range(NUM_PILES) if frame["legal_mask"][i]]

    snap = {
        "type": "decision",
        "seat": seat,
        "turn_player": int(frame["turn_player"]),
        "phase": str(frame["phase"]),
        "turn_number": int(frame["turn_number"]),
        "turn_actions": int(frame["actions"]),
        "turn_buys": int(frame["buys"]),
        "turn_coins": int(frame["coins"]),
        "supply": supply_map,
        "trash": trash_map,
        "my_hand": my_hand_map,
        "my_draw": my_draw_map,
        "my_discard": my_discard_map,
        "my_in_play": my_in_play_map,
        "my_set_aside": my_set_aside_map,
        "my_known_0": my_known_0,
        "my_known_1": my_known_1,
        "my_hand_len": len(me["hand"]),
        "my_draw_len": len(me["draw"]),
        "my_discard_len": len(me["discard"]),
        "my_set_aside_len": my_set_aside_len,
        "opp_total_owned": opp_total_map,
        "opp_in_play": opp_in_play_map,
        "opp_discard_top": opp_discard_top,
        "opp_hand_len": len(op["hand"]),
        "opp_draw_len": len(op["draw"]),
        "opp_discard_len": len(op["discard"]),
        "decision_kind": kind,
        "decision_type": "discrete" if kind in ("moat", "library") else "cards",
        "min_cards": min_cards,
        "max_cards": 1,
        "gain_max_cost": gain_max_cost,
        "revealed": revealed_prov,
        "choices": choices,
    }
    return snap, chapel_rem, cellar_disc


def test_bit_for_bit_observation_parity_all_19_shared_cards() -> None:
    """Plays real games in Rust covering ALL 19 shared Base 1E/2E cards and asserts max_abs_diff == 0.0."""
    boards = [
        # Board A: attack_engine (10 cards)
        ["Chapel", "Moat", "Village", "Militia", "Smithy", "Throne Room", "Festival", "Laboratory", "Market", "Witch"],
        # Board B: remaining 9 shared cards + Village
        ["Cellar", "Workshop", "Bureaucrat", "Gardens", "Moneylender", "Remodel", "Council Room", "Library", "Mine", "Village"],
    ]

    rng = np.random.default_rng(12345)
    seen_kinds = set()
    seen_known_top = False
    seen_set_aside = False
    total_steps_checked = 0

    for b_idx, raw_kingdom in enumerate(boards):
        kingdom = canonical_kingdom_rust(raw_kingdom)
        spec = ",".join(kingdom)
        board = BoardContext.from_kingdom(kingdom)

        # Play 6 games per board with biased random policy that buys & plays Kingdom cards aggressively
        for g_idx in range(6):
            seed = 1000 + b_idx * 100 + g_idx
            env = dominion_env.VecEnv.from_seeds([seed], max_turns_per_player=40, auto_reset=False, rust_threads=1, kingdom=spec)
            obs = env.observe()
            rust_obs_history = []
            actions_taken: List[int] = []

            for _ in range(300):
                rust_obs_history.append(
                    {
                        "pile_card_ids": obs["pile_card_ids"][0].copy(),
                        "pile_feats": obs["pile_feats"][0].copy(),
                        "global_feats": obs["global_feats"][0].copy(),
                        "legal_mask": obs["legal_mask"][0].copy(),
                    }
                )
                mask = obs["legal_mask"][0]
                legal_idxs = np.flatnonzero(mask)
                # Prefer kingdom cards (slots 7..16) during Action/Buy to trigger every card effect,
                # while keeping 50% PASS rate on Library so `set_aside` is also exercised!
                kingdom_legal = [int(i) for i in legal_idxs if 7 <= i < 17]
                is_library = bool(obs["global_feats"][0, 15] > 0.5)
                if is_library and ACTION_PASS in legal_idxs:
                    act = ACTION_PASS if rng.random() < 0.7 else int(legal_idxs[0])
                elif kingdom_legal and rng.random() < 0.70:
                    act = int(rng.choice(kingdom_legal))
                else:
                    act = int(rng.choice(legal_idxs))

                actions_taken.append(act)
                step_out = env.step(np.array([act], dtype=np.int64))
                obs = step_out["obs"]
                if bool(obs["is_over"][0]):
                    break

            replay = json.loads(
                dominion_env.export_replay_json(seed, 40, "P0", "P1", actions_taken, spec)
            )
            frames = [f for f in replay["frames"] if f["chosen_action"] is not None]
            assert len(frames) == len(rust_obs_history)

            for step_i, (frame, rust_obs) in enumerate(zip(frames, rust_obs_history)):
                # Skip MoneylenderTrash pending step (in Base 1E Provincial Moneylender auto-trashes)
                if frame["pending_label"] and frame["pending_label"].startswith("Moneylender"):
                    continue

                snap, chapel_rem, cellar_disc = _replay_frame_to_snapshot(board, frame)
                seen_kinds.add(snap["decision_kind"])
                if snap["my_known_0"] is not None:
                    seen_known_top = True
                if snap["my_set_aside_len"] > 0:
                    seen_set_aside = True

                bridge_obs = build_obs_from_snapshot(
                    board, snap, chapel_remaining=chapel_rem, cellar_discarded=cellar_disc
                )

                assert np.array_equal(bridge_obs["pile_card_ids"], rust_obs["pile_card_ids"]), (
                    f"pile_card_ids mismatch at board={b_idx} game={g_idx} step={step_i}"
                )
                pile_diff = float(np.max(np.abs(bridge_obs["pile_feats"] - rust_obs["pile_feats"])))
                glob_diff = float(np.max(np.abs(bridge_obs["global_feats"] - rust_obs["global_feats"])))
                assert pile_diff == 0.0, (
                    f"pile_feats mismatch (max_diff={pile_diff}) at board={b_idx} game={g_idx} step={step_i} "
                    f"kind={snap['decision_kind']} label={frame['pending_label']}"
                )
                assert glob_diff == 0.0, (
                    f"global_feats mismatch (max_diff={glob_diff}) at board={b_idx} game={g_idx} step={step_i} "
                    f"kind={snap['decision_kind']} label={frame['pending_label']}\n"
                    f"diff idx={np.flatnonzero(bridge_obs['global_feats'] != rust_obs['global_feats'])}\n"
                    f"bridge={bridge_obs['global_feats']}\nrust={rust_obs['global_feats']}"
                )
                assert np.array_equal(bridge_obs["legal_mask"], rust_obs["legal_mask"]), (
                    f"legal_mask mismatch at board={b_idx} game={g_idx} step={step_i} kind={snap['decision_kind']}"
                )
                total_steps_checked += 1

    print(
        f"\nParity checked {total_steps_checked} real decisions across all 19 shared cards: "
        f"max_abs_diff == 0.0! seen_kinds={sorted(seen_kinds)}, "
        f"seen_known_top={seen_known_top}, seen_set_aside={seen_set_aside}"
    )
    # Ensure we actually exercised the tricky card decision types!
    required = {
        "action",
        "buy",
        "chapel",
        "cellar",
        "workshop_gain",
        "remodel_trash",
        "remodel_gain",
        "mine_trash",
        "mine_gain",
        "throne_room",
        "library",
        "moat",
        "militia",
        "bureaucrat",
    }
    missing = required - seen_kinds
    assert not missing, f"Parity test did not exercise pending kinds: {missing}"
    assert seen_known_top, "Parity test did not exercise Bureaucrat known_top"


def test_shared_heldout_board_sampler_disjoint() -> None:
    boards = sample_shared_heldout_boards(20, seed=20261217)
    assert len(boards) == 20
    specs = [",".join(b) for b in boards]
    assert len(set(specs)) == 20
    for spec in specs:
        assert dominion_env.is_test_kingdom(spec), f"Sampled board not in untouched random_test split: {spec}"


@pytest.mark.skipif(not Path(CLI_PATH).exists() or not Path(DATA_DIR).exists(), reason="provincial_cli not built")
def test_provincial_cli_end_to_end_and_big_money_sanity() -> None:
    # 1. Verify 2-chamber evolution works and parses inter-chamber winner cleanly
    evo = evolve_provincial_board(
        cli_path=CLI_PATH,
        data_dir=DATA_DIR,
        kingdom_rust=["Chapel", "Moat", "Village", "Militia", "Smithy", "Throne Room", "Festival", "Laboratory", "Market", "Witch"],
        gens=4,
        chambers=2,
        seed=77,
        workdir="/tmp/prov_test_2c_4g",
    )
    assert len(evo["chamber_leaders"]) == 2
    assert evo["vs_big_money_win_rate"] > 0.70

    # 2. Verify our 3.23M EMA agent plays cleanly across ALL 19 shared cards inside unmodified Provincial
    if not Path(CKPT_PATH).exists():
        pytest.skip("Modal checkpoint not present locally")

    model = load_policy_model(CKPT_PATH, which="ema", device=torch.device("cpu"))

    # Board B covers Cellar, Workshop, Bureaucrat, Gardens, Moneylender, Remodel, Council Room, Library, Mine, Village
    res_b = run_match_vs_provincial(
        cli_path=CLI_PATH,
        data_dir=DATA_DIR,
        kingdom_rust=["Cellar", "Workshop", "Bureaucrat", "Gardens", "Moneylender", "Remodel", "Council Room", "Library", "Mine", "Village"],
        menu="e2-d4-p8-gold@99|council room@2|library@1|remodel@1|bureaucrat@1|mine@1|workshop@1|cellar@1|silver@99",
        model=model,
        pairs=10,
        seed=3000,
        opponent="provincial",
    )
    assert res_b["games"] == 20
    assert res_b["truncations"] == 0

    # Sanity check: EMA vs Provincial's BigMoney on attack_engine inside Provincial's engine
    # (On our Rust engine this was 99.6%; inside Provincial it should also be overwhelmingly high!)
    res_bm = run_match_vs_provincial(
        cli_path=CLI_PATH,
        data_dir=DATA_DIR,
        kingdom_rust=["Chapel", "Moat", "Village", "Militia", "Smithy", "Throne Room", "Festival", "Laboratory", "Market", "Witch"],
        menu="",
        model=model,
        pairs=25,
        seed=4000,
        opponent="big_money",
    )
    print(f"\nEnd-to-end sanity check (EMA vs Provincial BigMoney on attack_engine, 25 pairs): {res_bm['pair_mean_win_rate']*100:.1f}%")
    assert res_bm["games"] == 50
    assert res_bm["truncations"] == 0
    assert res_bm["pair_mean_win_rate"] >= 0.90, f"Unexpectedly low win rate vs BigMoney in Provincial: {res_bm}"
