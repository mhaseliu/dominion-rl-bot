"""Per-seat trajectory collector with vectorized NumPy slab, GPU OpponentPool, and strict truncation separation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch

import dominion_env as de
from python.model import DominionTransformer, ModelConfig, act_with_model, autocast_context, unwrap_model


@dataclass
class PendingStep:
    pile_card_ids: np.ndarray  # [17] int64
    pile_feats: np.ndarray     # [17, PILE_FEAT_DIM] float32
    global_feats: np.ndarray   # [GLOBAL_FEAT_DIM] float32
    legal_mask: np.ndarray     # [18] bool
    action: int
    log_prob: float
    value: float
    seat: int
    env_idx: int
    turn_number: int = 1


@dataclass
class RolloutBatch:
    pile_feats: np.ndarray    # [M, 17, PILE_FEAT_DIM] float32
    global_feats: np.ndarray  # [M, GLOBAL_FEAT_DIM] float32
    legal_mask: np.ndarray    # [M, 18] bool
    actions: np.ndarray       # [M] int64
    log_probs: np.ndarray     # [M] float32
    values: np.ndarray        # [M] float32
    rewards: np.ndarray       # [M] float32 (non-zero only on natural terminal steps)
    dones: np.ndarray         # [M] bool (True only on natural terminal steps)
    advantages: np.ndarray    # [M] float32
    returns: np.ndarray       # [M] float32
    seats: np.ndarray         # [M] int64
    env_indices: np.ndarray   # [M] int64
    pile_card_ids: np.ndarray = field(default_factory=lambda: np.zeros((0, 17), dtype=np.int64))
    turn_numbers: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.int32))
    # Telemetry
    completed_games: int = 0
    natural_games: int = 0
    natural_draws: int = 0
    truncated_games: int = 0
    mean_entropy: float = 0.0
    mean_turns: float = 0.0
    mean_decisions: float = 0.0
    hist_games: int = 0
    hist_wins: int = 0
    hist_losses: int = 0
    hist_draws: int = 0
    finished_episodes: List[dict] = field(default_factory=list)

    def __len__(self) -> int:
        return int(self.actions.shape[0])


def flush_seat_trajectory(
    traj: List[PendingStep],
    terminal_reward: float,
    natural_terminal: bool,
    bootstrap_value: float,
    gamma: float,
    gae_lambda: float,
) -> Tuple[List[PendingStep], np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-seat rewards, done flags, GAE advantages, and returns for one seat's sequence."""
    n = len(traj)
    rewards = np.zeros(n, dtype=np.float32)
    dones = np.zeros(n, dtype=bool)
    advantages = np.zeros(n, dtype=np.float32)
    returns = np.zeros(n, dtype=np.float32)

    if n == 0:
        return traj, rewards, dones, advantages, returns

    if natural_terminal:
        rewards[n - 1] = float(terminal_reward)
        dones[n - 1] = True
        final_next_val = 0.0
    else:
        rewards[n - 1] = 0.0
        dones[n - 1] = False
        final_next_val = float(bootstrap_value)

    gae = 0.0
    for k in range(n - 1, -1, -1):
        v_k = traj[k].value
        next_v = final_next_val if k == n - 1 else traj[k + 1].value
        delta = rewards[k] + gamma * next_v - v_k
        gae = delta + gamma * gae_lambda * gae
        advantages[k] = gae
        returns[k] = gae + v_k

    return traj, rewards, dones, advantages, returns


def _flush_indices_gae(
    idxs: List[int],
    buf_vals: np.ndarray,
    buf_rews: np.ndarray,
    buf_dones: np.ndarray,
    buf_advs: np.ndarray,
    buf_rets: np.ndarray,
    buf_flushed: np.ndarray,
    terminal_reward: float,
    natural_terminal: bool,
    bootstrap_value: float,
    gamma: float,
    gae_lambda: float,
) -> None:
    """In-place GAE flush over flat slab row indices for one seat's trajectory."""
    n = len(idxs)
    if n == 0:
        return

    last_idx = idxs[n - 1]
    if natural_terminal:
        buf_rews[last_idx] = float(terminal_reward)
        buf_dones[last_idx] = True
        next_v = 0.0
    else:
        buf_rews[last_idx] = 0.0
        buf_dones[last_idx] = False
        next_v = float(bootstrap_value)

    gl = gamma * gae_lambda
    gae = 0.0
    for k in range(n - 1, -1, -1):
        row = idxs[k]
        v_k = float(buf_vals[row])
        r_k = float(buf_rews[row])
        delta = r_k + gamma * next_v - v_k
        gae = delta + gl * gae
        buf_advs[row] = gae
        buf_rets[row] = gae + v_k
        buf_flushed[row] = True
        next_v = v_k


class OpponentPool:
    """Frozen historical self-play snapshots with reservoir sampling.

    Can reside directly on GPU (`device=torch.device("cuda")`) so past-opponent rollout
    inference runs in batched bf16/fp32 without CPU roundtrips.
    """

    def __init__(self, max_size: int = 32, device: torch.device = torch.device("cpu")):
        self.max_size = max(1, int(max_size))
        self.device = device
        self.models: List[DominionTransformer] = []
        self.labels: List[str] = []
        self.total_added: int = 0

    def __len__(self) -> int:
        return len(self.models)

    def add_snapshot(
        self,
        model: DominionTransformer,
        label: str,
        rng: Optional[np.random.Generator] = None,
    ) -> bool:
        """Clone `model` into a frozen eval snapshot on `self.device` and insert into the pool."""
        raw = unwrap_model(model)
        snap = DominionTransformer(ModelConfig.from_dict(raw.cfg.to_dict())).to(self.device)
        state = {k: v.detach().to(self.device).clone() for k, v in raw.state_dict().items()}
        snap.load_state_dict(state)
        snap.eval()
        for p in snap.parameters():
            p.requires_grad_(False)

        self.total_added += 1
        if len(self.models) < self.max_size:
            self.models.append(snap)
            self.labels.append(label)
            return True
        # Algorithm R reservoir sampling preserves uniform coverage over training history.
        rng = rng or np.random.default_rng()
        j = int(rng.integers(0, self.total_added))
        if j < self.max_size:
            self.models[j] = snap
            self.labels[j] = label
            return True
        return False

    def sample(self, rng: np.random.Generator) -> DominionTransformer:
        assert self.models, "Cannot sample from an empty OpponentPool"
        idx = int(rng.integers(0, len(self.models)))
        return self.models[idx]

    def sample_k(self, k: int, rng: np.random.Generator) -> List[DominionTransformer]:
        """Sample up to `k` distinct snapshots uniformly without replacement."""
        assert self.models, "Cannot sample from an empty OpponentPool"
        m = len(self.models)
        if k <= 0 or k >= m:
            return list(self.models)
        chosen = rng.choice(m, size=k, replace=False)
        return [self.models[int(i)] for i in chosen]


class _SlabBuffer:
    """Resizable contiguous NumPy slab storing rollout transitions with zero per-step mallocs."""

    def __init__(self, capacity: int):
        cap = max(256, int(capacity))
        self.capacity = cap
        self.cursor = 0
        self.pile_card_ids = np.empty((cap, de.NUM_PILES), dtype=np.int64)
        self.pile_feats = np.empty((cap, de.NUM_PILES, de.PILE_FEAT_DIM), dtype=np.float32)
        self.global_feats = np.empty((cap, de.GLOBAL_FEAT_DIM), dtype=np.float32)
        self.legal_mask = np.empty((cap, de.NUM_ACTIONS), dtype=bool)
        self.actions = np.empty(cap, dtype=np.int64)
        self.log_probs = np.empty(cap, dtype=np.float32)
        self.values = np.empty(cap, dtype=np.float32)
        self.seats = np.empty(cap, dtype=np.int64)
        self.env_indices = np.empty(cap, dtype=np.int64)
        self.turn_numbers = np.empty(cap, dtype=np.int32)
        self.rewards = np.zeros(cap, dtype=np.float32)
        self.dones = np.zeros(cap, dtype=bool)
        self.advantages = np.zeros(cap, dtype=np.float32)
        self.returns = np.zeros(cap, dtype=np.float32)
        self.flushed = np.zeros(cap, dtype=bool)

    def ensure(self, extra: int) -> None:
        needed = self.cursor + extra
        if needed <= self.capacity:
            return
        new_cap = self.capacity
        while new_cap < needed:
            new_cap *= 2
        cur = self.cursor

        def _grow(arr: np.ndarray, zero: bool = False) -> np.ndarray:
            out = np.zeros((new_cap,) + arr.shape[1:], dtype=arr.dtype) if zero else np.empty((new_cap,) + arr.shape[1:], dtype=arr.dtype)
            if cur > 0:
                out[:cur] = arr[:cur]
            return out

        self.pile_card_ids = _grow(self.pile_card_ids)
        self.pile_feats = _grow(self.pile_feats)
        self.global_feats = _grow(self.global_feats)
        self.legal_mask = _grow(self.legal_mask)
        self.actions = _grow(self.actions)
        self.log_probs = _grow(self.log_probs)
        self.values = _grow(self.values)
        self.seats = _grow(self.seats)
        self.env_indices = _grow(self.env_indices)
        self.turn_numbers = _grow(self.turn_numbers)
        self.rewards = _grow(self.rewards, zero=True)
        self.dones = _grow(self.dones, zero=True)
        self.advantages = _grow(self.advantages, zero=True)
        self.returns = _grow(self.returns, zero=True)
        self.flushed = _grow(self.flushed, zero=True)
        self.capacity = new_cap


class PerSeatRolloutCollector:
    """Collects two-player self-play transitions into strictly separated per-seat trajectories.

    Uses a contiguous preallocated NumPy slab and batched GPU OpponentPool inference
    (`active_opponents_per_rollout` distinct snapshots per rollout batch) to minimize Python overhead.
    """

    def __init__(
        self,
        env: de.VecEnv,
        gamma: float = 1.0,
        gae_lambda: float = 0.95,
        opponent_pool: Optional[OpponentPool] = None,
        past_opponent_prob: float = 0.0,
        match_rng: Optional[np.random.Generator] = None,
        active_opponents_per_rollout: int = 2,
        pool_refresh_every: int = 8,
    ):
        self.env = env
        self.num_envs = env.num_envs
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.opponent_pool = opponent_pool
        self.past_opponent_prob = float(past_opponent_prob)
        self.match_rng = match_rng or np.random.default_rng()
        self.active_opponents_per_rollout = max(1, int(active_opponents_per_rollout))
        self.pool_refresh_every = max(1, int(pool_refresh_every))
        self._collect_calls = 0

        # Per-env per-seat open trajectory row indices into the active slab (empty when flushed).
        self.buffers: List[List[List[int]]] = [[[], []] for _ in range(self.num_envs)]
        # Optional carry-over slab when `bootstrap_open=False` leaves unflushed trajectories across calls.
        self._carry_slab: Optional[_SlabBuffer] = None

        # Per-env opponent assignment (None / -1 means current policy plays both seats).
        self.env_opp_model: List[Optional[DominionTransformer]] = [None] * self.num_envs
        self.env_opp_id = np.full(self.num_envs, -1, dtype=np.int64)
        self.env_learner_seat: List[int] = [-1] * self.num_envs
        self.env_learner_seat_arr = np.full(self.num_envs, -1, dtype=np.int64)
        self._active_pool: List[DominionTransformer] = []
        self._opp_by_id: Dict[int, DominionTransformer] = {}

        self._refresh_active_pool()
        for i in range(self.num_envs):
            self._assign_matchup(i)
        self._obs = self.env.observe()

    def _refresh_active_pool(self) -> None:
        if self.opponent_pool is not None and len(self.opponent_pool) > 0 and self.past_opponent_prob > 0.0:
            self._active_pool = self.opponent_pool.sample_k(
                self.active_opponents_per_rollout, self.match_rng
            )
        else:
            self._active_pool = []

    def _assign_matchup(self, env_idx: int) -> None:
        if self._active_pool and float(self.match_rng.random()) < self.past_opponent_prob:
            opp_m = self._active_pool[int(self.match_rng.integers(0, len(self._active_pool)))]
            oid = id(opp_m)
            ls = int(self.match_rng.integers(0, 2))
            self.env_opp_model[env_idx] = opp_m
            self.env_opp_id[env_idx] = oid
            self.env_learner_seat[env_idx] = ls
            self.env_learner_seat_arr[env_idx] = ls
            self._opp_by_id[oid] = opp_m
        else:
            self.env_opp_model[env_idx] = None
            self.env_opp_id[env_idx] = -1
            self.env_learner_seat[env_idx] = -1
            self.env_learner_seat_arr[env_idx] = -1

    def reset_buffers(self) -> None:
        self.buffers = [[[], []] for _ in range(self.num_envs)]
        self._carry_slab = None
        self._opp_by_id.clear()
        self._refresh_active_pool()
        for i in range(self.num_envs):
            self._assign_matchup(i)
        self._obs = self.env.observe()

    def _eval_values(
        self,
        pile_arr: np.ndarray,
        glob_arr: np.ndarray,
        model: Optional[DominionTransformer],
        device: torch.device,
        precision: str,
        value_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
        pile_card_ids: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        if value_fn is not None:
            return np.asarray(value_fn(pile_arr, glob_arr), dtype=np.float32)
        assert model is not None
        with torch.no_grad(), autocast_context(device, precision):
            p_t = torch.from_numpy(pile_arr).to(device, non_blocking=True)
            g_t = torch.from_numpy(glob_arr).to(device, non_blocking=True)
            c_t = (
                torch.from_numpy(pile_card_ids).to(device, non_blocking=True)
                if pile_card_ids is not None
                else None
            )
            _, vals_t = model(p_t, g_t, pile_card_ids=c_t)
            vals = vals_t.float().cpu().numpy()
        return vals

    def collect(
        self,
        model: Optional[DominionTransformer],
        min_steps: int,
        device: torch.device = torch.device("cpu"),
        precision: str = "fp32",
        bootstrap_open: bool = True,
        stop_after_games: Optional[int] = None,
        policy_fn: Optional[
            Callable[[Dict[str, np.ndarray]], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
        ] = None,
        value_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
        generator: Optional[torch.Generator] = None,
    ) -> RolloutBatch:
        """Step environments until `min_steps` learner decisions (or `stop_after_games` completed games)
        are collected, flushing completed per-seat trajectories into a flat PPO RolloutBatch.
        """
        if model is not None:
            model.eval()

        # Refresh active opponent subset every `pool_refresh_every` rollouts (or as soon as pool becomes non-empty)
        # so open episodes don't accumulate many distinct tiny opponent batches simultaneously.
        if (
            not self._active_pool
            or (self._collect_calls % self.pool_refresh_every == 0)
            or (
                self.opponent_pool is not None
                and len(self._active_pool) < min(self.active_opponents_per_rollout, len(self.opponent_pool))
            )
        ):
            self._refresh_active_pool()
        self._collect_calls += 1
        # Keep only opponent IDs still referenced by an open env or the new active pool.
        live_ids = {int(oid) for oid in self.env_opp_id if oid >= 0}
        for m in self._active_pool:
            self._opp_by_id[id(m)] = m
            live_ids.add(id(m))
        for stale in [k for k in self._opp_by_id if k not in live_ids]:
            del self._opp_by_id[stale]

        init_cap = max(min_steps + self.num_envs * 4, 2048)
        if self._carry_slab is not None and self._carry_slab.cursor > 0:
            slab = self._carry_slab
            slab.ensure(min_steps + self.num_envs * 2)
            self._carry_slab = None
        else:
            slab = _SlabBuffer(init_cap)

        total_collected_steps = 0
        completed_games = 0
        natural_games = 0
        natural_draws = 0
        truncated_games = 0
        hist_games = 0
        hist_wins = 0
        hist_losses = 0
        hist_draws = 0
        entropy_sum = 0.0
        entropy_cnt = 0
        finished_episodes: List[dict] = []

        all_env_indices = np.arange(self.num_envs, dtype=np.int64)

        def _commit_traj(
            env_idx: int,
            seat: int,
            terminal_reward: float,
            natural_terminal: bool,
            bootstrap_value: float,
        ) -> None:
            idxs = self.buffers[env_idx][seat]
            if not idxs:
                return
            _flush_indices_gae(
                idxs=idxs,
                buf_vals=slab.values,
                buf_rews=slab.rewards,
                buf_dones=slab.dones,
                buf_advs=slab.advantages,
                buf_rets=slab.returns,
                buf_flushed=slab.flushed,
                terminal_reward=terminal_reward,
                natural_terminal=natural_terminal,
                bootstrap_value=bootstrap_value,
                gamma=self.gamma,
                gae_lambda=self.gae_lambda,
            )
            self.buffers[env_idx][seat] = []

        while True:
            if stop_after_games is not None:
                if completed_games >= stop_after_games:
                    break
            elif total_collected_steps >= min_steps:
                break

            obs = self._obs
            active_mask = ~obs["is_over"]
            if not np.any(active_mask):
                break

            active_seats = obs["active_seat"]
            turn_nums = obs["turn_number"]

            # Vectorized learner vs. frozen-opponent partition (no Python loop over num_envs).
            has_any_opp = bool(np.any(self.env_opp_id >= 0))
            if not has_any_opp:
                all_active = bool(np.all(active_mask))
                is_learner = active_mask
                opp_idx = np.empty(0, dtype=np.int64)
            else:
                all_active = False
                is_learner = active_mask & (
                    (self.env_opp_id < 0) | (active_seats == self.env_learner_seat_arr)
                )
                opp_idx = np.flatnonzero(active_mask & (~is_learner))

            actions = np.zeros(self.num_envs, dtype=np.int64)
            log_probs = np.zeros(self.num_envs, dtype=np.float32)
            values = np.zeros(self.num_envs, dtype=np.float32)
            entropies = np.zeros(self.num_envs, dtype=np.float32)

            if policy_fn is not None:
                a_all, lp_all, v_all, e_all = policy_fn(obs)
                actions = np.asarray(a_all, dtype=np.int64).copy()
                log_probs = np.asarray(lp_all, dtype=np.float32)
                values = np.asarray(v_all, dtype=np.float32)
                entropies = np.asarray(e_all, dtype=np.float32)
                l_idx = all_env_indices if all_active else np.flatnonzero(is_learner)
            elif all_active:
                assert model is not None
                with torch.no_grad(), autocast_context(device, precision):
                    c_t = torch.from_numpy(obs["pile_card_ids"]).to(device, non_blocking=True)
                    p_t = torch.from_numpy(obs["pile_feats"]).to(device, non_blocking=True)
                    g_t = torch.from_numpy(obs["global_feats"]).to(device, non_blocking=True)
                    m_t = torch.from_numpy(obs["legal_mask"]).to(device, non_blocking=True)
                    act_t, lp_t, val_t, ent_t = act_with_model(
                        model, p_t, g_t, m_t, deterministic=False, generator=generator, pile_card_ids=c_t
                    )
                actions = act_t.cpu().numpy().astype(np.int64)
                log_probs = lp_t.cpu().numpy().astype(np.float32)
                values = val_t.cpu().numpy().astype(np.float32)
                entropies = ent_t.cpu().numpy().astype(np.float32)
                l_idx = all_env_indices
            else:
                l_idx = np.flatnonzero(is_learner)
                if l_idx.size > 0:
                    assert model is not None
                    with torch.no_grad(), autocast_context(device, precision):
                        c_t = torch.from_numpy(obs["pile_card_ids"][l_idx]).to(device, non_blocking=True)
                        p_t = torch.from_numpy(obs["pile_feats"][l_idx]).to(device, non_blocking=True)
                        g_t = torch.from_numpy(obs["global_feats"][l_idx]).to(device, non_blocking=True)
                        m_t = torch.from_numpy(obs["legal_mask"][l_idx]).to(device, non_blocking=True)
                        act_t, lp_t, val_t, ent_t = act_with_model(
                            model, p_t, g_t, m_t, deterministic=False, generator=generator, pile_card_ids=c_t
                        )
                    actions[l_idx] = act_t.cpu().numpy().astype(np.int64)
                    log_probs[l_idx] = lp_t.cpu().numpy().astype(np.float32)
                    values[l_idx] = val_t.cpu().numpy().astype(np.float32)
                    entropies[l_idx] = ent_t.cpu().numpy().astype(np.float32)

            # Frozen past-opponent moves (batched by distinct active snapshot, usually 1-2 GPU calls).
            if opp_idx.size > 0:
                opp_ids_step = self.env_opp_id[opp_idx]
                for oid in np.unique(opp_ids_step):
                    sub_idx = opp_idx[opp_ids_step == oid]
                    opp_m = self._opp_by_id[int(oid)]
                    opp_dev = next(opp_m.parameters()).device
                    with torch.no_grad(), autocast_context(opp_dev, precision):
                        c_t = torch.from_numpy(obs["pile_card_ids"][sub_idx]).to(opp_dev, non_blocking=True)
                        p_t = torch.from_numpy(obs["pile_feats"][sub_idx]).to(opp_dev, non_blocking=True)
                        g_t = torch.from_numpy(obs["global_feats"][sub_idx]).to(opp_dev, non_blocking=True)
                        m_t = torch.from_numpy(obs["legal_mask"][sub_idx]).to(opp_dev, non_blocking=True)
                        act_t, _, _, _ = act_with_model(
                            opp_m, p_t, g_t, m_t, deterministic=False, generator=generator, pile_card_ids=c_t
                        )
                    actions[sub_idx] = act_t.cpu().numpy().astype(np.int64)

            # Vectorized zero-copy write of learner transitions into contiguous slab.
            k = int(l_idx.size)
            if k > 0:
                slab.ensure(k)
                start = slab.cursor
                end = start + k
                if all_active:
                    slab.pile_card_ids[start:end] = obs["pile_card_ids"]
                    slab.pile_feats[start:end] = obs["pile_feats"]
                    slab.global_feats[start:end] = obs["global_feats"]
                    slab.legal_mask[start:end] = obs["legal_mask"]
                    slab.actions[start:end] = actions
                    slab.log_probs[start:end] = log_probs
                    slab.values[start:end] = values
                    slab.seats[start:end] = active_seats
                    slab.env_indices[start:end] = all_env_indices
                    slab.turn_numbers[start:end] = turn_nums
                    entropy_sum += float(entropies.sum())
                else:
                    slab.pile_card_ids[start:end] = obs["pile_card_ids"][l_idx]
                    slab.pile_feats[start:end] = obs["pile_feats"][l_idx]
                    slab.global_feats[start:end] = obs["global_feats"][l_idx]
                    slab.legal_mask[start:end] = obs["legal_mask"][l_idx]
                    slab.actions[start:end] = actions[l_idx]
                    slab.log_probs[start:end] = log_probs[l_idx]
                    slab.values[start:end] = values[l_idx]
                    slab.seats[start:end] = active_seats[l_idx]
                    slab.env_indices[start:end] = l_idx
                    slab.turn_numbers[start:end] = turn_nums[l_idx]
                    entropy_sum += float(entropies[l_idx].sum())

                # Append scalar integer row indices to each (env, seat) trajectory list.
                buffers = self.buffers
                seats_list = slab.seats[start:end].tolist()
                envs_list = slab.env_indices[start:end].tolist()
                for offset, (ei, si) in enumerate(zip(envs_list, seats_list)):
                    buffers[ei][si].append(start + offset)

                slab.cursor = end
                total_collected_steps += k
                entropy_cnt += k

            step_out = self.env.step(actions)
            self._obs = step_out["obs"]

            nat_done = step_out["natural_done"]
            term_rewards = step_out["terminal_rewards"]

            # 1. Flush natural endings (only loop over the few envs that actually finished this step).
            done_envs = np.flatnonzero(nat_done)
            for i_np in done_envs:
                i = int(i_np)
                r0 = float(term_rewards[i, 0])
                r1 = float(term_rewards[i, 1])
                if self.env_opp_id[i] >= 0:
                    ls = self.env_learner_seat[i]
                    assert not self.buffers[i][1 - ls], "Frozen opponent seat leaked into rollout buffer"
                    r_l = r0 if ls == 0 else r1
                    _commit_traj(i, ls, r_l, natural_terminal=True, bootstrap_value=0.0)
                    hist_games += 1
                    if r_l > 0.0:
                        hist_wins += 1
                    elif r_l < 0.0:
                        hist_losses += 1
                    else:
                        hist_draws += 1
                else:
                    _commit_traj(i, 0, r0, natural_terminal=True, bootstrap_value=0.0)
                    _commit_traj(i, 1, r1, natural_terminal=True, bootstrap_value=0.0)
                completed_games += 1
                natural_games += 1
                if r0 == 0.0 and r1 == 0.0:
                    natural_draws += 1
                self._assign_matchup(i)

            # 2. Flush safety-cap truncations: bootstrap learner seat(s) from V(s_cap), NEVER reward=0 draw.
            trunc_list = step_out["trunc_obs"]
            if trunc_list:
                if value_fn is not None:
                    t_piles = []
                    t_globs = []
                    t_meta = []
                    for td in trunc_list:
                        idx = int(td["env_idx"])
                        t_piles.append(td["seat0_pile_feats"])
                        t_globs.append(td["seat0_global_feats"])
                        t_meta.append((idx, 0))
                        t_piles.append(td["seat1_pile_feats"])
                        t_globs.append(td["seat1_global_feats"])
                        t_meta.append((idx, 1))
                    boot_vals = self._eval_values(
                        np.stack(t_piles, axis=0),
                        np.stack(t_globs, axis=0),
                        model=model,
                        device=device,
                        precision=precision,
                        value_fn=value_fn,
                    )
                    for m_k, (idx, seat) in enumerate(t_meta):
                        _commit_traj(idx, seat, 0.0, natural_terminal=False, bootstrap_value=float(boot_vals[m_k]))
                else:
                    t_cids = [td["seat0_pile_card_ids"] for td in trunc_list]
                    t_piles = [td["seat0_pile_feats"] for td in trunc_list]
                    t_globs = [td["seat0_global_feats"] for td in trunc_list]
                    boot_v0 = self._eval_values(
                        np.stack(t_piles, axis=0),
                        np.stack(t_globs, axis=0),
                        model=model,
                        device=device,
                        precision=precision,
                        value_fn=None,
                        pile_card_ids=np.stack(t_cids, axis=0),
                    )
                    for m_k, td in enumerate(trunc_list):
                        idx = int(td["env_idx"])
                        v0 = float(boot_v0[m_k])
                        _commit_traj(idx, 0, 0.0, natural_terminal=False, bootstrap_value=v0)
                        _commit_traj(idx, 1, 0.0, natural_terminal=False, bootstrap_value=-v0)
                for td in trunc_list:
                    self._assign_matchup(int(td["env_idx"]))
                n_trunc = len(trunc_list)
                completed_games += n_trunc
                truncated_games += n_trunc

            if step_out["finished"]:
                finished_episodes.extend(step_out["finished"])

        # 3. Bootstrap any still-open trajectories at the rollout boundary so PPO stays strictly on-policy.
        if bootstrap_open:
            obs_cur = self._obs
            open_envs = [
                i
                for i in range(self.num_envs)
                if not obs_cur["is_over"][i] and (self.buffers[i][0] or self.buffers[i][1])
            ]
            if open_envs:
                idx_arr = np.array(open_envs, dtype=np.int64)
                act_vals = self._eval_values(
                    obs_cur["pile_feats"][idx_arr],
                    obs_cur["global_feats"][idx_arr],
                    model=model,
                    device=device,
                    precision=precision,
                    value_fn=value_fn,
                    pile_card_ids=obs_cur["pile_card_ids"][idx_arr],
                )
                for m_k, i in enumerate(open_envs):
                    act_seat = int(obs_cur["active_seat"][i])
                    v_act = float(act_vals[m_k])
                    if self.buffers[i][act_seat]:
                        _commit_traj(i, act_seat, 0.0, natural_terminal=False, bootstrap_value=v_act)
                    if self.buffers[i][1 - act_seat]:
                        _commit_traj(i, 1 - act_seat, 0.0, natural_terminal=False, bootstrap_value=-v_act)

        cur = slab.cursor
        if cur == 0 or not np.any(slab.flushed[:cur]):
            if not bootstrap_open and cur > 0:
                self._carry_slab = slab
            return RolloutBatch(
                pile_feats=np.zeros((0, de.NUM_PILES, de.PILE_FEAT_DIM), dtype=np.float32),
                global_feats=np.zeros((0, de.GLOBAL_FEAT_DIM), dtype=np.float32),
                legal_mask=np.zeros((0, de.NUM_ACTIONS), dtype=bool),
                actions=np.zeros((0,), dtype=np.int64),
                log_probs=np.zeros((0,), dtype=np.float32),
                values=np.zeros((0,), dtype=np.float32),
                rewards=np.zeros((0,), dtype=np.float32),
                dones=np.zeros((0,), dtype=bool),
                advantages=np.zeros((0,), dtype=np.float32),
                returns=np.zeros((0,), dtype=np.float32),
                seats=np.zeros((0,), dtype=np.int64),
                env_indices=np.zeros((0,), dtype=np.int64),
            )

        mean_turns = (
            float(np.mean([0.5 * (ep["turns0"] + ep["turns1"]) for ep in finished_episodes]))
            if finished_episodes
            else 0.0
        )
        mean_decisions = (
            float(np.mean([ep["decisions"] for ep in finished_episodes]))
            if finished_episodes
            else 0.0
        )

        # Fast path (100% of training when bootstrap_open=True): zero-copy slice of contiguous slab!
        if bool(np.all(slab.flushed[:cur])):
            return RolloutBatch(
                pile_feats=slab.pile_feats[:cur],
                global_feats=slab.global_feats[:cur],
                legal_mask=slab.legal_mask[:cur],
                actions=slab.actions[:cur],
                log_probs=slab.log_probs[:cur],
                values=slab.values[:cur],
                rewards=slab.rewards[:cur],
                dones=slab.dones[:cur],
                advantages=slab.advantages[:cur],
                returns=slab.returns[:cur],
                seats=slab.seats[:cur],
                env_indices=slab.env_indices[:cur],
                pile_card_ids=slab.pile_card_ids[:cur],
                turn_numbers=slab.turn_numbers[:cur],
                completed_games=completed_games,
                natural_games=natural_games,
                natural_draws=natural_draws,
                truncated_games=truncated_games,
                mean_entropy=(entropy_sum / entropy_cnt) if entropy_cnt > 0 else 0.0,
                mean_turns=mean_turns,
                mean_decisions=mean_decisions,
                hist_games=hist_games,
                hist_wins=hist_wins,
                hist_losses=hist_losses,
                hist_draws=hist_draws,
                finished_episodes=finished_episodes,
            )

        # Partial-flush path (`bootstrap_open=False`): extract flushed rows & compact carry-over open rows.
        flushed_idx = np.flatnonzero(slab.flushed[:cur])
        open_idx = np.flatnonzero(~slab.flushed[:cur])
        if open_idx.size > 0:
            carry = _SlabBuffer(max(int(open_idx.size) * 2, 256))
            n_open = int(open_idx.size)
            carry.pile_card_ids[:n_open] = slab.pile_card_ids[open_idx]
            carry.pile_feats[:n_open] = slab.pile_feats[open_idx]
            carry.global_feats[:n_open] = slab.global_feats[open_idx]
            carry.legal_mask[:n_open] = slab.legal_mask[open_idx]
            carry.actions[:n_open] = slab.actions[open_idx]
            carry.log_probs[:n_open] = slab.log_probs[open_idx]
            carry.values[:n_open] = slab.values[open_idx]
            carry.seats[:n_open] = slab.seats[open_idx]
            carry.env_indices[:n_open] = slab.env_indices[open_idx]
            carry.turn_numbers[:n_open] = slab.turn_numbers[open_idx]
            carry.cursor = n_open
            remap = {int(old): new for new, old in enumerate(open_idx.tolist())}
            for ei in range(self.num_envs):
                for si in range(2):
                    if self.buffers[ei][si]:
                        self.buffers[ei][si] = [remap[old] for old in self.buffers[ei][si]]
            self._carry_slab = carry

        return RolloutBatch(
            pile_feats=slab.pile_feats[flushed_idx],
            global_feats=slab.global_feats[flushed_idx],
            legal_mask=slab.legal_mask[flushed_idx],
            actions=slab.actions[flushed_idx],
            log_probs=slab.log_probs[flushed_idx],
            values=slab.values[flushed_idx],
            rewards=slab.rewards[flushed_idx],
            dones=slab.dones[flushed_idx],
            advantages=slab.advantages[flushed_idx],
            returns=slab.returns[flushed_idx],
            seats=slab.seats[flushed_idx],
            env_indices=slab.env_indices[flushed_idx],
            pile_card_ids=slab.pile_card_ids[flushed_idx],
            turn_numbers=slab.turn_numbers[flushed_idx],
            completed_games=completed_games,
            natural_games=natural_games,
            natural_draws=natural_draws,
            truncated_games=truncated_games,
            mean_entropy=(entropy_sum / entropy_cnt) if entropy_cnt > 0 else 0.0,
            mean_turns=mean_turns,
            mean_decisions=mean_decisions,
            hist_games=hist_games,
            hist_wins=hist_wins,
            hist_losses=hist_losses,
            hist_draws=hist_draws,
            finished_episodes=finished_episodes,
        )
