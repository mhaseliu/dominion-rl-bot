"""Phase 3 pipeline correctness tests: Rust parity, masking, Alice/Bob buffer flush, and truncation bootstrap."""

from __future__ import annotations

import numpy as np
import pytest
import torch

import dominion_env as de
from python.model import DominionTransformer, ModelConfig, masked_policy_stats
from python.rollout import PerSeatRolloutCollector
from python.train_ppo import load_checkpoint, ppo_update, save_checkpoint


def test_pyo3_bit_exact_parity_with_rust():
    """Stepping VecEnv through full bot games matches standalone Rust replay bit-for-bit."""
    seeds = [42, 43, 1001, 5100001]
    env = de.VecEnv.from_seeds(seeds, max_turns_per_player=100, auto_reset=False)

    while True:
        obs = env.observe()
        if np.all(obs["is_over"]):
            break
        acts = env.bot_actions("engine")
        env.step(acts)

    final_obs = env.observe()
    logs = env.action_logs()
    for i, seed in enumerate(seeds):
        assert len(logs[i]) > 10
        rust_res = de.replay_in_rust(seed, 100, logs[i])
        assert rust_res["is_over"] is True
        assert rust_res["active_seat"] == int(final_obs["active_seat"][i])
        np.testing.assert_array_equal(final_obs["pile_feats"][i], rust_res["pile_feats"])
        np.testing.assert_array_equal(final_obs["global_feats"][i], rust_res["global_feats"])
        np.testing.assert_array_equal(final_obs["legal_mask"][i], rust_res["legal_mask"])

    # Illegal action must be rejected cleanly by Rust.
    env_single = de.VecEnv(1, base_seed=7, auto_reset=False)
    obs0 = env_single.observe()
    illegal = int(np.nonzero(~obs0["legal_mask"][0])[0][0])
    with pytest.raises(ValueError):
        env_single.step(np.array([illegal], dtype=np.int64))


def test_transformer_masking_zero_prob_and_zero_grad():
    """Illegal actions receive exact 0.0 probability and exact 0.0 gradient, with NaN-free entropy."""
    torch.manual_seed(0)
    model = DominionTransformer(ModelConfig())
    pile = torch.randn(4, de.NUM_PILES, de.PILE_FEAT_DIM)
    glob = torch.randn(4, de.GLOBAL_FEAT_DIM)
    # Include both single-legal-move rows (entropy == 0) and multi-legal-move rows.
    mask = torch.zeros(4, de.NUM_ACTIONS, dtype=torch.bool)
    mask[0, 17] = True
    mask[1, [0, 3, 17]] = True
    mask[2, [7, 14, 15, 16, 17]] = True
    mask[3, 5] = True

    raw_logits, value = model(pile, glob)
    raw_logits.retain_grad()
    probs, log_probs, entropy = masked_policy_stats(raw_logits, mask)

    assert torch.isfinite(probs).all()
    assert torch.isfinite(entropy).all()
    assert torch.isfinite(value).all()
    # Exact 0.0 on illegal actions and sum == 1.0 on legal actions.
    assert (probs[~mask] == 0.0).all()
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(4), atol=1e-6, rtol=0.0)
    # Single legal action has exact 0.0 entropy.
    assert entropy[0].item() == pytest.approx(0.0, abs=1e-6)
    assert entropy[3].item() == pytest.approx(0.0, abs=1e-6)

    # Verify zero gradient flows into illegal logits from policy + entropy loss.
    chosen = torch.tensor([17, 3, 15, 5], dtype=torch.long)
    chosen_lp = log_probs.gather(-1, chosen.unsqueeze(-1)).squeeze(-1)
    loss = -chosen_lp.mean() - 0.01 * entropy.mean()
    loss.backward()
    assert (raw_logits.grad[~mask] == 0.0).all()


def test_buffer_flush_alice_buys_last_province_and_loses():
    """Plan Phase 3 required gate:
    Bob (Seat 1) takes his last decision (passes Buy), then Alice (Seat 0) buys the last Province
    and still loses on VP (6 vs 15). Both seats' final transitions must enter the PPO batch
    EXACTLY ONCE, with Alice receiving -1.0 and Bob receiving +1.0.
    """
    state_json = de.make_last_province_loss_case()
    env = de.VecEnv.from_states_json([state_json], auto_reset=False)
    collector = PerSeatRolloutCollector(env, gamma=1.0, gae_lambda=0.95)

    # Deterministic scripted policy for this 2-decision test:
    # Step 1: Bob (Seat 1) passes Buy (ACTION_PASS=17).
    # Step 2: Alice (Seat 0) buys the last Province (Card::Province=5) and loses!
    step_calls = []

    def scripted_policy(obs):
        seat = int(obs["active_seat"][0])
        if seat == 1:
            act = de.ACTION_PASS
            val = 0.25
        else:
            act = 5  # Province
            val = -0.10
        assert obs["legal_mask"][0, act], f"Expected action {act} to be legal for seat {seat}"
        step_calls.append((seat, act))
        return (
            np.array([act], dtype=np.int64),
            np.array([-0.5], dtype=np.float32),
            np.array([val], dtype=np.float32),
            np.array([0.4], dtype=np.float32),
        )

    batch = collector.collect(
        model=None,
        min_steps=10,
        bootstrap_open=False,
        stop_after_games=1,
        policy_fn=scripted_policy,
    )

    assert step_calls == [(1, de.ACTION_PASS), (0, 5)]
    assert batch.completed_games == 1
    assert batch.natural_games == 1
    assert batch.truncated_games == 0
    assert len(batch) == 2, f"Expected exactly 2 transitions (1 Alice, 1 Bob), got {len(batch)}"

    alice_idx = np.nonzero(batch.seats == 0)[0]
    bob_idx = np.nonzero(batch.seats == 1)[0]
    assert len(alice_idx) == 1, "Alice's final transition must appear exactly once"
    assert len(bob_idx) == 1, "Bob's final transition must appear exactly once"

    ai, bi = int(alice_idx[0]), int(bob_idx[0])
    # Alice bought last Province (5) and lost -> reward = -1, return = -1, done = True
    assert batch.actions[ai] == 5
    assert batch.rewards[ai] == pytest.approx(-1.0)
    assert batch.returns[ai] == pytest.approx(-1.0)
    assert bool(batch.dones[ai]) is True

    # Bob never acted again after passing (17), yet wins -> reward = +1, return = +1, done = True
    assert batch.actions[bi] == de.ACTION_PASS
    assert batch.rewards[bi] == pytest.approx(+1.0)
    assert batch.returns[bi] == pytest.approx(+1.0)
    assert bool(batch.dones[bi]) is True

    # Buffers must be completely empty after flush (no stale data for next episode).
    assert collector.buffers[0][0] == []
    assert collector.buffers[0][1] == []


def test_truncation_bootstraps_critic_and_stays_separate_from_draws():
    """Safety-capped games must NOT emit 0.0 draw rewards; both seats must bootstrap V(s_cap)."""
    env = de.VecEnv(1, base_seed=555, max_turns_per_player=2, auto_reset=False)
    collector = PerSeatRolloutCollector(env, gamma=1.0, gae_lambda=1.0)

    def pass_policy(obs):
        return (
            np.array([de.ACTION_PASS], dtype=np.int64),
            np.array([-0.2], dtype=np.float32),
            np.array([0.1], dtype=np.float32),
            np.array([0.5], dtype=np.float32),
        )

    # Return distinct non-zero critic estimates for Seat 0 (+0.65) and Seat 1 (-0.35) at cutoff!
    # Seat identity is encoded in global_feats[:, de.GLOBAL_SEAT0_IDX] (1.0 for seat 0, 0.0 for seat 1).
    def mock_value_fn(pile_feats, global_feats):
        is_seat0 = global_feats[:, int(de.GLOBAL_SEAT0_IDX)] > 0.5
        return np.where(is_seat0, 0.65, -0.35).astype(np.float32)

    batch = collector.collect(
        model=None,
        min_steps=100,
        bootstrap_open=False,
        stop_after_games=1,
        policy_fn=pass_policy,
        value_fn=mock_value_fn,
    )

    assert batch.completed_games == 1
    assert batch.truncated_games == 1
    assert batch.natural_games == 0
    assert batch.natural_draws == 0
    assert not np.any(batch.dones), "Truncated steps must not set natural done=True"
    assert np.all(batch.rewards == 0.0)

    s0_idx = np.nonzero(batch.seats == 0)[0]
    s1_idx = np.nonzero(batch.seats == 1)[0]
    assert len(s0_idx) == 2 and len(s1_idx) == 2  # 2 turns per player
    # With gamma=1, lambda=1, every step's return target equals the bootstrapped V(s_cap)!
    np.testing.assert_allclose(batch.returns[s0_idx], 0.65, atol=1e-5)
    np.testing.assert_allclose(batch.returns[s1_idx], -0.35, atol=1e-5)


def test_multi_game_per_seat_credit_integrity_and_ppo_step(tmp_path):
    """Run 8 parallel games under a real Transformer, verify zero-sum terminal credit, PPO step, and checkpoint parity."""
    torch.manual_seed(123)
    model = DominionTransformer(ModelConfig())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    env = de.VecEnv(8, base_seed=2025, max_turns_per_player=100, auto_reset=True)
    collector = PerSeatRolloutCollector(env, gamma=1.0, gae_lambda=0.95)
    batch = collector.collect(
        model=model,
        min_steps=1024,
        device=torch.device("cpu"),
        bootstrap_open=True,
        stop_after_games=8,
    )

    assert batch.completed_games >= 8
    assert len(batch) > 0
    # Every natural terminal transition pair (Seat 0 + Seat 1) sums to 0.0 total reward.
    nat_term_mask = batch.dones
    assert int(nat_term_mask.sum()) == 2 * batch.natural_games
    assert float(batch.rewards[nat_term_mask].sum()) == pytest.approx(0.0, abs=1e-5)

    metrics = ppo_update(model, opt, batch, device=torch.device("cpu"), epochs=2, minibatch_size=128)
    for k, v in metrics.items():
        assert np.isfinite(v), f"Non-finite metric {k}={v}"

    # Checkpoint save & reload exact parity
    ckpt_file = tmp_path / "test_ckpt.pt"
    save_checkpoint(ckpt_file, model, opt, update=1, total_games=batch.completed_games, total_decisions=len(batch))
    reloaded, payload = load_checkpoint(ckpt_file, device=torch.device("cpu"))
    assert payload["update"] == 1

    model.eval()
    reloaded.eval()
    p_t = torch.from_numpy(batch.pile_feats[:8])
    g_t = torch.from_numpy(batch.global_feats[:8])
    with torch.no_grad():
        l1, v1 = model(p_t, g_t)
        l2, v2 = reloaded(p_t, g_t)
    torch.testing.assert_close(l1, l2, atol=0.0, rtol=0.0)
    torch.testing.assert_close(v1, v2, atol=0.0, rtol=0.0)

    # Verify optimizer state resumes in-place and subsequent PPO updates actually modify model weights.
    with pytest.raises(ValueError):
        load_checkpoint(ckpt_file, device=torch.device("cpu"), optimizer=torch.optim.AdamW(reloaded.parameters(), lr=3e-4))

    resumed_model = DominionTransformer(ModelConfig())
    opt2 = torch.optim.AdamW(resumed_model.parameters(), lr=3e-4)
    resumed_model, payload2 = load_checkpoint(ckpt_file, device=torch.device("cpu"), model=resumed_model, optimizer=opt2)
    assert payload2["total_decisions"] == len(batch)
    before_weights = [p.detach().clone() for p in resumed_model.parameters()]
    m2 = ppo_update(resumed_model, opt2, batch, device=torch.device("cpu"), epochs=1, minibatch_size=128)
    assert all(np.isfinite(v) for v in m2.values())
    max_delta = max((p - b).abs().max().item() for p, b in zip(resumed_model.parameters(), before_weights))
    assert max_delta > 0.0, "Resumed optimizer must actually update resumed_model parameters"


def test_zero_sum_in_distribution_bootstrap_and_no_opp_resource_leak():
    """Verify non-acting seat observations zero out turn resources, and rollout-boundary / truncation
    bootstraps with a real model use exact zero-sum in-distribution critic values (+V_act / -V_act).
    """
    torch.manual_seed(99)
    model = DominionTransformer(ModelConfig())

    # 1. Non-acting seat must NOT receive the active seat's phase/pending/resources in global_feats[0] and [2..31].
    env = de.VecEnv(4, base_seed=777, max_turns_per_player=100, auto_reset=False)
    obs_act = env.observe()
    obs_s0 = env.observe_seat(0)
    obs_s1 = env.observe_seat(1)
    for i in range(4):
        non_act = obs_s1 if int(obs_act["active_seat"][i]) == 0 else obs_s0
        assert non_act["global_feats"][i, int(de.GLOBAL_ACTIVE_VIEW_IDX)] == 0.0
        np.testing.assert_array_equal(non_act["global_feats"][i, 2:31], np.zeros(29, dtype=np.float32))

    # 2. Rollout-boundary bootstrap with gamma=1, lambda=1 must produce exact zero-sum targets
    #    for the acting and non-acting seat in every open game.
    collector = PerSeatRolloutCollector(env, gamma=1.0, gae_lambda=1.0)
    batch = collector.collect(model=model, min_steps=24, device=torch.device("cpu"), bootstrap_open=True)
    assert batch.completed_games == 0
    for i in range(4):
        s0_rets = batch.returns[(batch.env_indices == i) & (batch.seats == 0)]
        s1_rets = batch.returns[(batch.env_indices == i) & (batch.seats == 1)]
        assert len(s0_rets) > 0 and len(s1_rets) > 0
        assert float(s0_rets[-1] + s1_rets[-1]) == pytest.approx(0.0, abs=1e-5)

    # 3. Safety-cap truncation with a real model must expose a clean start-of-turn state for Seat 0
    #    (g[0]=1, phase=Action, coins=0) and zero-sum bootstrap returns across both seats.
    env_cap = de.VecEnv(1, base_seed=555, max_turns_per_player=2, auto_reset=False)
    cap_collector = PerSeatRolloutCollector(env_cap, gamma=1.0, gae_lambda=1.0)

    def pass_policy(obs):
        return (
            np.array([de.ACTION_PASS], dtype=np.int64),
            np.array([-0.2], dtype=np.float32),
            np.array([0.0], dtype=np.float32),
            np.array([0.0], dtype=np.float32),
        )

    cap_batch = cap_collector.collect(
        model=model, min_steps=100, bootstrap_open=False, stop_after_games=1, policy_fn=pass_policy
    )
    assert cap_batch.truncated_games == 1
    s0_ret = cap_batch.returns[cap_batch.seats == 0]
    s1_ret = cap_batch.returns[cap_batch.seats == 1]
    assert float(s0_ret[-1] + s1_ret[-1]) == pytest.approx(0.0, abs=1e-5)
    # Check cutoff obs directly on the finished truncated state
    cutoff_s0 = env_cap.observe_seat(0)["global_feats"][0]
    assert cutoff_s0[int(de.GLOBAL_ACTIVE_VIEW_IDX)] == pytest.approx(1.0)  # active_turn_view for Seat 0
    assert cutoff_s0[int(de.GLOBAL_IS_MY_TURN_IDX)] == pytest.approx(1.0)   # Seat 0's turn
    assert cutoff_s0[2] == pytest.approx(1.0)                               # clean Action phase (not stale Buy phase)
    assert cutoff_s0[int(de.GLOBAL_COINS_IDX)] == pytest.approx(0.0)        # clean $0 coins


def test_policy_replay_export_matches_gui_schema():
    """Exported policy-vs-bot replay JSON matches the schema expected by web/index.html."""
    import json
    from python.eval_policy import record_policy_vs_bot_replay

    torch.manual_seed(7)
    model = DominionTransformer(ModelConfig())
    rep_json, ep = record_policy_vs_bot_replay(
        model, "big_money", seed=42, policy_seat=0, policy_label="PPO Test", max_turns_per_player=50
    )
    data = json.loads(rep_json)
    assert data["seed"] == 42
    assert data["seat_names"] == ["PPO Test", "Big Money"]
    assert len(data["card_names"]) == 17
    assert len(data["card_costs"]) == 17
    assert len(data["card_types"]) == 17
    assert len(data["frames"]) == len(data["action_log"]) + 1
    assert data["outcome"] is not None
    assert ep["decisions"] == len(data["action_log"])


def test_exploring_starts_and_opening_entropy_weighting():
    """Exploring-starts VecEnv mixes Turn 1 and Turn 3 starts cleanly without putting forced
    opening buys into the PPO batch, and opening_ent_coef runs cleanly in ppo_update.
    """
    torch.manual_seed(11)
    model = DominionTransformer(ModelConfig())
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)

    env = de.VecEnv(64, base_seed=3000, max_turns_per_player=100, auto_reset=False, random_opening_prob=0.5)
    obs = env.observe()
    t1_count = int((obs["turn_number"] == 1).sum())
    t3_count = int((obs["turn_number"] == 3).sum())
    assert t1_count + t3_count == 64
    assert 15 <= t1_count <= 49 and 15 <= t3_count <= 49

    # Verify forced opening steps never appear in a pure exploring-starts batch (all transitions >= Turn 3).
    env_exp = de.VecEnv(16, base_seed=4000, max_turns_per_player=100, auto_reset=True, random_opening_prob=1.0)
    collector = PerSeatRolloutCollector(env_exp, gamma=1.0, gae_lambda=0.95)
    batch = collector.collect(model=model, min_steps=256, device=torch.device("cpu"), bootstrap_open=True)
    assert len(batch) == len(batch.turn_numbers)
    assert int(batch.turn_numbers.min()) >= 3

    # Verify mixed batch with opening_ent_coef updates cleanly with finite losses.
    env_mix = de.VecEnv(16, base_seed=5000, max_turns_per_player=100, auto_reset=True, random_opening_prob=0.5)
    mix_batch = PerSeatRolloutCollector(env_mix).collect(model=model, min_steps=256, device=torch.device("cpu"))
    assert int(mix_batch.turn_numbers.min()) == 1
    metrics = ppo_update(
        model, opt, mix_batch, device=torch.device("cpu"),
        epochs=2, minibatch_size=128, ent_coef=0.01, opening_ent_coef=0.05, opening_turns=2
    )
    assert all(np.isfinite(v) for v in metrics.values())


def test_opponent_pool_strictly_on_policy_and_reservoir():
    """Frozen opponent moves must never leak into the PPO batch, snapshot clones stay detached,
    and reservoir sampling caps pool size cleanly.
    """
    from python.rollout import OpponentPool

    torch.manual_seed(21)
    live = DominionTransformer(ModelConfig())
    opp_src = DominionTransformer(ModelConfig())
    # Give live and opp_src clearly distinct weights so log_probs identify which model produced them.
    with torch.no_grad():
        for p in opp_src.parameters():
            p.add_(0.25)

    rng = np.random.default_rng(123)
    pool = OpponentPool(max_size=3, device=torch.device("cpu"))
    pool.add_snapshot(opp_src, label="opp0", rng=rng)
    snap_w_before = next(pool.models[0].parameters()).clone()
    with torch.no_grad():
        for p in opp_src.parameters():
            p.zero_()
    assert torch.equal(snap_w_before, next(pool.models[0].parameters()))

    # 1. With past_opponent_prob=1.0 on non-resetting envs, ONLY each env's learner seat enters batch,
    #    and every buffered log_prob matches `live` (never the frozen opponent).
    env = de.VecEnv(8, base_seed=6000, max_turns_per_player=100, auto_reset=False)
    collector = PerSeatRolloutCollector(
        env, gamma=1.0, gae_lambda=0.95, opponent_pool=pool, past_opponent_prob=1.0, match_rng=rng
    )
    learner_seats = list(collector.env_learner_seat)
    assert all(s in (0, 1) for s in learner_seats)

    batch = collector.collect(
        model=live, min_steps=500, device=torch.device("cpu"), bootstrap_open=True, stop_after_games=8
    )
    assert batch.completed_games == 8
    assert batch.hist_games == batch.natural_games
    assert batch.hist_wins + batch.hist_losses + batch.hist_draws == batch.hist_games
    assert len(batch) > 0
    for i in range(8):
        seats_i = set(batch.seats[batch.env_indices == i].tolist())
        assert seats_i == {learner_seats[i]}, f"Env {i} leaked opponent seat: {seats_i} vs {learner_seats[i]}"

    live.eval()
    with torch.no_grad():
        re_lp, _, _ = live.evaluate_actions(
            torch.from_numpy(batch.pile_feats),
            torch.from_numpy(batch.global_feats),
            torch.from_numpy(batch.legal_mask),
            torch.from_numpy(batch.actions),
            pile_card_ids=torch.from_numpy(batch.pile_card_ids),
        )
    assert float((re_lp - torch.from_numpy(batch.log_probs)).abs().max().item()) < 1e-5

    # 2. Reservoir cap holds max_size=3 across 10 insertions, and 80/20 mixed update stays finite.
    for k in range(1, 10):
        pool.add_snapshot(live, label=f"upd{k}", rng=rng)
    assert len(pool) == 3 and pool.total_added == 10

    env_mix = de.VecEnv(16, base_seed=7000, max_turns_per_player=100, auto_reset=True, random_opening_prob=0.5)
    c_mix = PerSeatRolloutCollector(
        env_mix, gamma=1.0, gae_lambda=0.95, opponent_pool=pool, past_opponent_prob=0.2, match_rng=rng
    )
    b_mix = c_mix.collect(model=live, min_steps=256, device=torch.device("cpu"), bootstrap_open=True)
    opt = torch.optim.AdamW(live.parameters(), lr=3e-4)
    metrics = ppo_update(
        live, opt, b_mix, device=torch.device("cpu"),
        epochs=2, minibatch_size=128, ent_coef=0.01, opening_ent_coef=0.05, opening_turns=2
    )
    assert all(np.isfinite(v) for v in metrics.values())


def test_transformer_card_id_permutation_invariance_and_kingdom2_pipeline():
    """Verify exact permutation equivariance over kingdom slots and end-to-end Kingdom 2 rollout/eval/replay."""
    import json
    from python.eval_policy import evaluate_vs_bot, record_policy_vs_bot_replay

    torch.manual_seed(77)
    cfg = ModelConfig(
        num_piles=int(de.NUM_PILES),
        pile_feat_dim=int(de.PILE_FEAT_DIM),
        global_feat_dim=int(de.GLOBAL_FEAT_DIM),
        card_vocab_size=64,
    )
    model = DominionTransformer(cfg)
    model.eval()

    # 1. Permuting the 10 kingdom slots (7..17) in both pile_feats and pile_card_ids must give
    #    identical value predictions and identically permuted logits.
    env_k2 = de.VecEnv(8, base_seed=9100, auto_reset=False, kingdom="kingdom2")
    names = env_k2.card_names()
    assert "Workshop" in names and "Gardens" in names
    assert "Chapel" not in names and "Festival" not in names

    obs = env_k2.observe()
    pf = torch.from_numpy(obs["pile_feats"])
    gf = torch.from_numpy(obs["global_feats"])
    cid = torch.from_numpy(obs["pile_card_ids"])
    assert 17 in cid[0].tolist() and 18 in cid[0].tolist()

    perm = list(range(7)) + [16, 15, 14, 13, 12, 11, 10, 9, 8, 7]
    perm_t = torch.tensor(perm, dtype=torch.long)
    with torch.no_grad():
        logits_a, val_a = model(pf, gf, pile_card_ids=cid)
        logits_b, val_b = model(pf[:, perm_t, :], gf, pile_card_ids=cid[:, perm_t])

    assert float((val_a - val_b).abs().max().item()) < 1e-5
    assert float((logits_a[:, :17][:, perm_t] - logits_b[:, :17]).abs().max().item()) < 1e-5
    assert float((logits_a[:, 17] - logits_b[:, 17]).abs().max().item()) < 1e-5

    # 2. End-to-end Kingdom 2 rollout + PPO update + greedy eval vs gardens_rush + replay export.
    env_train = de.VecEnv(16, base_seed=9200, auto_reset=True, random_opening_prob=0.5, kingdom="kingdom2")
    batch = PerSeatRolloutCollector(env_train).collect(model=model, min_steps=256, device=torch.device("cpu"))
    assert batch.pile_card_ids.shape == (len(batch), 17)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    metrics = ppo_update(model, opt, batch, device=torch.device("cpu"), epochs=2, minibatch_size=128)
    assert all(np.isfinite(v) for v in metrics.values())

    ev = evaluate_vs_bot(model, "gardens_rush", num_pairs=4, base_seed=9300, kingdom="kingdom2")
    assert ev.total_games == 8
    rep_json, _ = record_policy_vs_bot_replay(model, "gardens_rush", seed=9400, kingdom="kingdom2")
    rep = json.loads(rep_json)
    assert "Workshop" in rep["card_names"] and "Gardens" in rep["card_names"]
    assert rep["seat_names"][1] == "Workshop-Gardens Rush"


def test_joint_multi_kingdom_vecenv_cosine_lr_and_ema_smoke(tmp_path):
    """Verify mixed kingdom1+kingdom2 VecEnv balances 50/50 boards, collects mixed pile_card_ids,
    and runs end-to-end training with cosine LR decay and EMA shadow-weight evaluation.
    """
    import json
    import subprocess
    import sys

    env = de.VecEnv(16, base_seed=100, auto_reset=False, kingdom="kingdom1+kingdom2")
    obs = env.observe()
    cids = obs["pile_card_ids"]
    has_chapel = [7 in row.tolist() for row in cids]
    has_gardens = [18 in row.tolist() for row in cids]
    assert sum(has_chapel) == 8 and sum(has_gardens) == 8
    assert all(c != g for c, g in zip(has_chapel, has_gardens))

    run_dir = tmp_path / "joint_smoke"
    cmd = [
        sys.executable,
        "python/train_ppo.py",
        "--kingdom", "kingdom1+kingdom2",
        "--seed", "3",
        "--device", "cpu",
        "--num-envs", "8",
        "--rollout-steps", "128",
        "--minibatch-size", "64",
        "--updates", "2",
        "--lr", "3e-4",
        "--lr-end", "5e-5",
        "--ema-decay", "0.95",
        "--ema-start-upd", "1",
        "--past-opponent-prob", "0.2",
        "--snapshot-every", "1",
        "--random-opening-prob", "0.5",
        "--opening-ent-coef", "0.05",
        "--eval-every", "2",
        "--eval-every-minutes", "0",
        "--eval-pairs", "2",
        "--no-save-replays",
        "--run-dir", str(run_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "ema  vs k1/engine" in res.stdout
    assert "ema  vs k2/gardens_rush" in res.stdout

    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    upds = [r for r in rows if r["type"] == "update"]
    evals = [r for r in rows if r["type"] == "eval"]
    assert len(upds) == 2 and upds[1]["lr"] < upds[0]["lr"]
    assert len(evals) == 1
    ev = evals[0]
    for key in ("k1/big_money", "k1/big_money_smithy", "k1/engine", "k2/big_money", "k2/big_money_smithy", "k2/gardens_rush"):
        assert key in ev["scores"] and key in ev["ema_scores"]
    assert "k1" in ev["turn1_openings"] and "k2" in ev["turn1_openings"]


def test_attack_interrupt_credit_and_random_26_card_smoke(tmp_path):
    """Verify per-seat credit when Militia interrupts the opponent's turn (`active_seat != turn_player`),
    verify disjoint train/test 26-card splits, and run an end-to-end random_train scaled PPO smoke test.
    """
    import json
    import subprocess
    import sys

    # 1. Militia interrupt credit: Seat 0 plays Militia -> Seat 1 discards 2 cards -> Seat 0 buys last Province & wins!
    state_json = de.make_militia_interrupt_case()
    env = de.VecEnv.from_states_json([state_json], auto_reset=False)
    collector = PerSeatRolloutCollector(env, gamma=1.0, gae_lambda=1.0)
    names = env.card_names()
    militia_slot = names.index("Militia")
    estate_slot = names.index("Estate")
    prov_slot = names.index("Province")

    trace = []

    def scripted_militia(obs):
        seat = int(obs["active_seat"][0])
        is_my_turn = float(obs["global_feats"][0, int(de.GLOBAL_IS_MY_TURN_IDX)])
        mask = obs["legal_mask"][0]
        if seat == 0:
            assert is_my_turn == 1.0
            in_action_phase = float(obs["global_feats"][0, 2]) > 0.5
            act = militia_slot if in_action_phase else prov_slot
        else:
            # Defending against Seat 0's Militia: active_seat == 1 while turn_player == 0!
            assert is_my_turn == 0.0
            act = estate_slot
        trace.append((seat, act))
        return (
            np.array([act], dtype=np.int64),
            np.array([-0.5], dtype=np.float32),
            np.array([0.0], dtype=np.float32),
            np.array([0.2], dtype=np.float32),
        )

    batch = collector.collect(
        model=None, min_steps=10, bootstrap_open=False, stop_after_games=1, policy_fn=scripted_militia
    )
    assert trace == [(0, militia_slot), (1, estate_slot), (1, estate_slot), (0, prov_slot)]
    assert batch.completed_games == 1 and batch.natural_games == 1
    assert len(batch) == 4
    s0 = np.nonzero(batch.seats == 0)[0]
    s1 = np.nonzero(batch.seats == 1)[0]
    assert len(s0) == 2 and len(s1) == 2
    np.testing.assert_allclose(batch.returns[s0], +1.0, atol=1e-5)
    np.testing.assert_allclose(batch.returns[s1], -1.0, atol=1e-5)
    assert bool(batch.dones[s0[-1]]) is True and bool(batch.dones[s1[-1]]) is True
    assert batch.rewards[s0[-1]] == pytest.approx(+1.0)
    assert batch.rewards[s1[-1]] == pytest.approx(-1.0)

    # 2. Disjoint random_train vs random_test splits exposed cleanly to Python.
    train_specs = de.sample_kingdom_specs("train", 30, 0)
    test_specs = de.sample_kingdom_specs("test", 30, 0)
    assert all(not de.is_test_kingdom(k) for k in train_specs)
    assert all(de.is_test_kingdom(k) for k in test_specs)
    assert set(train_specs).isdisjoint(set(test_specs))

    # 3. End-to-end random_train scaled Transformer + flat-then-cosine LR + GPU-style batched pool smoke test.
    run_dir = tmp_path / "rand26_smoke"
    cmd = [
        sys.executable,
        "python/train_ppo.py",
        "--kingdom", "random_train",
        "--seed", "5",
        "--d-model", "192",
        "--n-heads", "4",
        "--n-layers", "3",
        "--device", "cpu",
        "--num-envs", "8",
        "--rollout-steps", "128",
        "--minibatch-size", "64",
        "--updates", "3",
        "--lr", "3e-4",
        "--lr-end", "5e-5",
        "--lr-decay-start-frac", "0.5",
        "--ema-decay", "0.95",
        "--ema-start-upd", "2",
        "--past-opponent-prob", "0.2",
        "--snapshot-every", "1",
        "--active-opponents-per-rollout", "2",
        "--random-opening-prob", "0.5",
        "--opening-ent-coef", "0.05",
        "--eval-every", "3",
        "--eval-every-minutes", "0",
        "--eval-pairs", "2",
        "--no-save-replays",
        "--run-dir", str(run_dir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    assert "vs rand_dev/big_money_best" in res.stdout
    assert "vs fg/big_money_best" in res.stdout

    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    upds = [r for r in rows if r["type"] == "update"]
    evals = [r for r in rows if r["type"] == "eval"]
    assert len(upds) == 3
    # Flat-then-cosine schedule: updates 1 & 2 stay flat at 3e-4 (prog 0.0, 0.33 <= 0.5), update 3 decays!
    assert upds[0]["lr"] == pytest.approx(3e-4, rel=1e-4)
    assert upds[1]["lr"] == pytest.approx(3e-4, rel=1e-4)
    assert upds[2]["lr"] < upds[1]["lr"]
    assert len(evals) == 1
    for key in ("k1/engine", "k2/gardens_rush", "fg/big_money_best", "fc/big_money_best", "rand_dev/big_money_best"):
        assert key in evals[0]["scores"] and key in evals[0]["ema_scores"]
    assert "buy_probs_26" in evals[0] and len(evals[0]["buy_probs_26"]) > 0


def test_exploration_annealing_and_max_games_schedule(tmp_path: Path) -> None:
    import json
    import subprocess
    import sys
    from python.train_ppo import _flat_then_cosine

    # Unit check of flat-then-cosine schedule helper
    assert _flat_then_cosine(0.02, 0.005, 0.0, 0.5) == pytest.approx(0.02)
    assert _flat_then_cosine(0.02, 0.005, 0.5, 0.5) == pytest.approx(0.02)
    assert _flat_then_cosine(0.02, 0.005, 0.75, 0.5) == pytest.approx(0.0125)
    assert _flat_then_cosine(0.02, 0.005, 1.0, 0.5) == pytest.approx(0.005)
    assert _flat_then_cosine(0.02, None, 0.9, 0.5) == pytest.approx(0.02)

    # Unit check of live VecEnv random_opening_prob setter
    env = de.VecEnv(num_envs=4, base_seed=1, random_opening_prob=0.4, kingdom="random_train")
    assert env.random_opening_prob == pytest.approx(0.4)
    env.set_random_opening_prob(0.05)
    assert env.random_opening_prob == pytest.approx(0.05)
    with pytest.raises(ValueError):
        env.set_random_opening_prob(1.5)

    # End-to-end CLI check with --max-games + full joint cosine annealing
    run_dir = tmp_path / "anneal_smoke"
    cmd = [
        sys.executable,
        "python/train_ppo.py",
        "--kingdom", "random_train",
        "--seed", "9",
        "--d-model", "64",
        "--n-heads", "4",
        "--n-layers", "2",
        "--device", "cpu",
        "--num-envs", "8",
        "--rollout-steps", "512",
        "--epochs", "2",
        "--minibatch-size", "128",
        "--max-games", "20",
        "--lr", "2e-4",
        "--lr-end", "2e-5",
        "--ent-coef", "0.02",
        "--ent-coef-end", "0.005",
        "--opening-ent-coef", "0.05",
        "--opening-ent-coef-end", "0.008",
        "--random-opening-prob", "0.40",
        "--random-opening-prob-end", "0.05",
        "--lr-decay-start-frac", "0.25",
        "--eval-every", "0",
        "--eval-every-minutes", "0",
        "--eval-pairs", "2",
        "--no-save-replays",
        "--run-dir", str(run_dir),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    upds = [r for r in rows if r["type"] == "update"]
    evals = [r for r in rows if r["type"] == "eval"]
    assert len(upds) >= 2
    assert upds[-1]["total_games"] >= 20
    assert upds[0]["lr"] == pytest.approx(2e-4, rel=1e-4)
    assert upds[0]["ent_coef"] == pytest.approx(0.02, rel=1e-4)
    assert upds[0]["opening_ent_coef"] == pytest.approx(0.05, rel=1e-4)
    assert upds[0]["random_opening_prob"] == pytest.approx(0.40, rel=1e-4)
    assert upds[-1]["lr"] < upds[0]["lr"]
    assert upds[-1]["ent_coef"] < upds[0]["ent_coef"]
    assert upds[-1]["opening_ent_coef"] < upds[0]["opening_ent_coef"]
    assert upds[-1]["random_opening_prob"] < upds[0]["random_opening_prob"]
    assert len(evals) == 1
    assert "fc/big_money_best" in evals[0]["scores"]
    assert "buy_probs_26" in evals[0]
