use std::sync::Arc;

use dominion::bots::BotKind;
use dominion::card::{
    board_from_name, is_heldout_test_kingdom, make_board, sample_random_board, validate_board,
    Card, KingdomSplit, ACTION_PASS, NUM_ACTIONS, NUM_CARD_TYPES, NUM_KINGDOM_PILES, NUM_PILES,
};
use dominion::obs::{
    Observation, GLOBAL_ACTIVE_VIEW_IDX, GLOBAL_COINS_IDX, GLOBAL_FEAT_DIM, GLOBAL_IS_MY_TURN_IDX,
    GLOBAL_PROV_IDX, GLOBAL_SEAT0_IDX, GLOBAL_TURN_IDX, GLOBAL_VP_DIFF_IDX, PILE_FEAT_DIM,
};
use dominion::replay::record_replay_from_actions_on_board;
use dominion::state::{GameOutcome, GameState, Phase, Winner, DEFAULT_MAX_TURNS_PER_PLAYER};
use numpy::ndarray::{Array1, Array2, Array3};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rand_chacha::rand_core::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use rayon::prelude::*;
use rayon::{ThreadPool, ThreadPoolBuilder};

fn parse_single_kingdom(kingdom: &str) -> PyResult<[Card; NUM_PILES]> {
    if let Some(board) = board_from_name(kingdom) {
        return Ok(board);
    }
    let parts: Vec<&str> = kingdom
        .split(',')
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .collect();
    if parts.len() == NUM_KINGDOM_PILES {
        let mut kc = [Card::Chapel; NUM_KINGDOM_PILES];
        for (i, name) in parts.iter().enumerate() {
            kc[i] = Card::from_name(name).ok_or_else(|| {
                PyValueError::new_err(format!("Unknown card name '{}' in kingdom spec", name))
            })?;
        }
        let board = make_board(kc);
        validate_board(&board).map_err(PyValueError::new_err)?;
        return Ok(board);
    }
    Err(PyValueError::new_err(format!(
        "Unknown kingdom '{}'. Expected 'kingdom1', 'kingdom2', 'kingdom1+kingdom2', or 10 comma-separated card names.",
        kingdom
    )))
}

#[derive(Clone)]
enum BoardSource {
    Fixed(Vec<[Card; NUM_PILES]>),
    Random(KingdomSplit),
}

impl BoardSource {
    #[inline]
    fn board_for_seed(&self, seed: u64) -> [Card; NUM_PILES] {
        match self {
            BoardSource::Fixed(boards) => boards[(seed as usize) % boards.len()],
            BoardSource::Random(split) => sample_random_board(seed, *split),
        }
    }

    fn primary_board(&self) -> [Card; NUM_PILES] {
        match self {
            BoardSource::Fixed(boards) => boards[0],
            BoardSource::Random(split) => sample_random_board(0, *split),
        }
    }
}

fn parse_kingdom_source(kingdom: &str) -> PyResult<BoardSource> {
    let trimmed = kingdom.trim();
    match trimmed.to_ascii_lowercase().as_str() {
        "random_train" | "train" | "base2e_train" => {
            return Ok(BoardSource::Random(KingdomSplit::Train))
        }
        "random_test" | "test" | "base2e_test" | "heldout_test" => {
            return Ok(BoardSource::Random(KingdomSplit::Test))
        }
        "random" | "random_any" | "base2e" => return Ok(BoardSource::Random(KingdomSplit::Any)),
        "joint" | "both" => {
            return Ok(BoardSource::Fixed(vec![
                board_from_name("kingdom1").unwrap(),
                board_from_name("kingdom2").unwrap(),
            ]))
        }
        _ => {}
    }
    if trimmed.contains('+') || trimmed.contains(';') {
        let sep = if trimmed.contains(';') { ';' } else { '+' };
        let mut boards = Vec::new();
        for part in trimmed.split(sep) {
            let p = part.trim();
            if !p.is_empty() {
                boards.push(parse_single_kingdom(p)?);
            }
        }
        if boards.is_empty() {
            return Err(PyValueError::new_err("Empty kingdom list"));
        }
        return Ok(BoardSource::Fixed(boards));
    }
    Ok(BoardSource::Fixed(vec![parse_single_kingdom(trimmed)?]))
}

fn kingdom_spec_from_board(board: &[Card; NUM_PILES]) -> String {
    board[7..]
        .iter()
        .map(|c| c.name())
        .collect::<Vec<_>>()
        .join(",")
}

fn build_pool(rust_threads: usize) -> PyResult<Option<Arc<ThreadPool>>> {
    if rust_threads == 0 {
        return Ok(None);
    }
    let pool = ThreadPoolBuilder::new()
        .num_threads(rust_threads)
        .build()
        .map_err(|e| PyValueError::new_err(format!("Failed to build rayon pool: {}", e)))?;
    Ok(Some(Arc::new(pool)))
}

fn run_in_pool<R: Send>(pool: &Option<Arc<ThreadPool>>, f: impl FnOnce() -> R + Send) -> R {
    if let Some(p) = pool {
        p.install(f)
    } else {
        f()
    }
}

struct StepOutcome {
    done: bool,
    natural_done: bool,
    truncated: bool,
    rewards: [f32; 2],
    trunc_obs: Option<(Observation, Observation)>,
    info: Option<FinishedEpisodeInfo>,
}

struct FinishedEpisodeInfo {
    env_idx: usize,
    seed: u64,
    truncated: bool,
    winner: i8, // 0, 1, -1 (draw), -2 (truncated)
    vp: [i32; 2],
    turns_taken: [u16; 2],
    decisions: u32,
    empty_piles: u8,
    provinces_left: u8,
    board_spec: String,
    trunc_action_log: Option<Vec<u8>>,
}

fn should_use_random_opening(seed: u64, prob: f64) -> bool {
    if prob <= 0.0 {
        return false;
    }
    if prob >= 1.0 {
        return true;
    }
    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0xA1B2_C3D4_E5F6_0123);
    let u = (rng.next_u64() as f64) / (u64::MAX as f64);
    u < prob
}

fn new_env_state(
    board: [Card; NUM_PILES],
    seed: u64,
    max_turns_per_player: u16,
    random_opening_prob: f64,
) -> GameState {
    if should_use_random_opening(seed, random_opening_prob) {
        GameState::new_with_board_random_opening(board, seed, max_turns_per_player)
    } else {
        GameState::new_with_board(board, seed, max_turns_per_player)
    }
}

#[pyclass(name = "VecEnv")]
pub struct PyVecEnv {
    envs: Vec<GameState>,
    board_source: BoardSource,
    max_turns_per_player: u16,
    next_seed: u64,
    auto_reset: bool,
    random_opening_prob: f64,
    pool: Option<Arc<ThreadPool>>,
}

#[pymethods]
impl PyVecEnv {
    #[new]
    #[pyo3(signature = (num_envs, base_seed=0, max_turns_per_player=DEFAULT_MAX_TURNS_PER_PLAYER, auto_reset=true, rust_threads=0, random_opening_prob=0.0, kingdom="kingdom1"))]
    fn new(
        num_envs: usize,
        base_seed: u64,
        max_turns_per_player: u16,
        auto_reset: bool,
        rust_threads: usize,
        random_opening_prob: f64,
        kingdom: &str,
    ) -> PyResult<Self> {
        if num_envs == 0 {
            return Err(PyValueError::new_err("num_envs must be >= 1"));
        }
        if !(0.0..=1.0).contains(&random_opening_prob) {
            return Err(PyValueError::new_err(
                "random_opening_prob must be in [0.0, 1.0]",
            ));
        }
        let board_source = parse_kingdom_source(kingdom)?;
        let pool = build_pool(rust_threads)?;
        let envs: Vec<GameState> = run_in_pool(&pool, || {
            (0..num_envs)
                .into_par_iter()
                .map(|i| {
                    let s = base_seed + i as u64;
                    let board = board_source.board_for_seed(s);
                    new_env_state(board, s, max_turns_per_player, random_opening_prob)
                })
                .collect()
        });
        Ok(Self {
            envs,
            board_source,
            max_turns_per_player,
            next_seed: base_seed + num_envs as u64,
            auto_reset,
            random_opening_prob,
            pool,
        })
    }

    /// Construct a VecEnv initialized from explicit seeds (one per environment).
    #[staticmethod]
    #[pyo3(signature = (seeds, max_turns_per_player=DEFAULT_MAX_TURNS_PER_PLAYER, auto_reset=false, rust_threads=0, kingdom="kingdom1"))]
    fn from_seeds(
        seeds: Vec<u64>,
        max_turns_per_player: u16,
        auto_reset: bool,
        rust_threads: usize,
        kingdom: &str,
    ) -> PyResult<Self> {
        if seeds.is_empty() {
            return Err(PyValueError::new_err("seeds must be non-empty"));
        }
        let board_source = parse_kingdom_source(kingdom)?;
        let pool = build_pool(rust_threads)?;
        let max_seed = seeds.iter().copied().max().unwrap_or(0);
        let envs: Vec<GameState> = run_in_pool(&pool, || {
            seeds
                .par_iter()
                .map(|&s| {
                    let board = board_source.board_for_seed(s);
                    GameState::new_with_board(board, s, max_turns_per_player)
                })
                .collect()
        });
        Ok(Self {
            envs,
            board_source,
            max_turns_per_player,
            next_seed: max_seed.wrapping_add(1),
            auto_reset,
            random_opening_prob: 0.0,
            pool,
        })
    }

    /// Construct a VecEnv from serialized Rust GameState JSON strings (saved midgames & unit tests).
    #[staticmethod]
    #[pyo3(signature = (states_json, auto_reset=false, rust_threads=0))]
    fn from_states_json(
        states_json: Vec<String>,
        auto_reset: bool,
        rust_threads: usize,
    ) -> PyResult<Self> {
        if states_json.is_empty() {
            return Err(PyValueError::new_err("states_json must be non-empty"));
        }
        let pool = build_pool(rust_threads)?;
        let mut envs = Vec::with_capacity(states_json.len());
        let mut max_seed = 0u64;
        for (idx, raw) in states_json.iter().enumerate() {
            let st: GameState = serde_json::from_str(raw).map_err(|e| {
                PyValueError::new_err(format!("Invalid GameState JSON at index {}: {}", idx, e))
            })?;
            max_seed = max_seed.max(st.seed);
            envs.push(st);
        }
        let board_source = BoardSource::Fixed(vec![envs[0].board]);
        let max_turns = envs[0].max_turns_per_player;
        Ok(Self {
            envs,
            board_source,
            max_turns_per_player: max_turns,
            next_seed: max_seed.wrapping_add(1),
            auto_reset,
            random_opening_prob: 0.0,
            pool,
        })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.envs.len()
    }

    #[getter]
    fn random_opening_prob(&self) -> f64 {
        self.random_opening_prob
    }

    /// Update the probability that newly auto-reset games use Turn 1-2 random exploring starts.
    fn set_random_opening_prob(&mut self, prob: f64) -> PyResult<()> {
        if !(0.0..=1.0).contains(&prob) {
            return Err(PyValueError::new_err(
                "random_opening_prob must be in [0.0, 1.0]",
            ));
        }
        self.random_opening_prob = prob;
        Ok(())
    }

    /// Names of the 17 active supply piles on the primary board (slots 0..17).
    fn card_names(&self) -> Vec<String> {
        self.board_source
            .primary_board()
            .iter()
            .map(|c| c.name().to_string())
            .collect()
    }

    /// Returns a dict of contiguous NumPy arrays describing each env's active seat observation.
    fn observe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let n = self.envs.len();
        let obs_list: Vec<(Observation, u16, bool)> = py.allow_threads(|| {
            run_in_pool(&self.pool, || {
                self.envs
                    .par_iter()
                    .map(|st| {
                        let seat = st.active_seat;
                        (Observation::from_state(st, seat), st.turn_number, st.is_over())
                    })
                    .collect()
            })
        });

        let mut card_ids = Array2::<i64>::zeros((n, NUM_PILES));
        let mut pile = Array3::<f32>::zeros((n, NUM_PILES, PILE_FEAT_DIM));
        let mut glob = Array2::<f32>::zeros((n, GLOBAL_FEAT_DIM));
        let mut mask = Array2::<bool>::from_elem((n, NUM_ACTIONS), false);
        let mut seats = Array1::<i64>::zeros(n);
        let mut turns = Array1::<i32>::zeros(n);
        let mut is_over = Array1::<bool>::from_elem(n, false);

        for (i, (obs, turn, over)) in obs_list.into_iter().enumerate() {
            for p in 0..NUM_PILES {
                card_ids[[i, p]] = obs.card_ids[p] as i64;
                for f in 0..PILE_FEAT_DIM {
                    pile[[i, p, f]] = obs.pile_feats[p][f];
                }
            }
            for f in 0..GLOBAL_FEAT_DIM {
                glob[[i, f]] = obs.global_feats[f];
            }
            for a in 0..NUM_ACTIONS {
                mask[[i, a]] = obs.legal_mask[a];
            }
            seats[i] = obs.seat as i64;
            turns[i] = turn as i32;
            is_over[i] = over;
        }

        let d = PyDict::new(py);
        d.set_item("pile_card_ids", card_ids.into_pyarray(py))?;
        d.set_item("pile_feats", pile.into_pyarray(py))?;
        d.set_item("global_feats", glob.into_pyarray(py))?;
        d.set_item("legal_mask", mask.into_pyarray(py))?;
        d.set_item("active_seat", seats.into_pyarray(py))?;
        d.set_item("turn_number", turns.into_pyarray(py))?;
        d.set_item("is_over", is_over.into_pyarray(py))?;
        Ok(d)
    }

    /// Observe all environments from a specific fixed seat (0 or 1).
    fn observe_seat<'py>(&self, py: Python<'py>, seat: usize) -> PyResult<Bound<'py, PyDict>> {
        if seat > 1 {
            return Err(PyValueError::new_err("seat must be 0 or 1"));
        }
        let n = self.envs.len();
        let obs_list: Vec<Observation> = py.allow_threads(|| {
            run_in_pool(&self.pool, || {
                self.envs
                    .par_iter()
                    .map(|st| Observation::from_state(st, seat))
                    .collect()
            })
        });

        let mut card_ids = Array2::<i64>::zeros((n, NUM_PILES));
        let mut pile = Array3::<f32>::zeros((n, NUM_PILES, PILE_FEAT_DIM));
        let mut glob = Array2::<f32>::zeros((n, GLOBAL_FEAT_DIM));
        let mut mask = Array2::<bool>::from_elem((n, NUM_ACTIONS), false);
        for (i, obs) in obs_list.into_iter().enumerate() {
            for p in 0..NUM_PILES {
                card_ids[[i, p]] = obs.card_ids[p] as i64;
                for f in 0..PILE_FEAT_DIM {
                    pile[[i, p, f]] = obs.pile_feats[p][f];
                }
            }
            for f in 0..GLOBAL_FEAT_DIM {
                glob[[i, f]] = obs.global_feats[f];
            }
            for a in 0..NUM_ACTIONS {
                mask[[i, a]] = obs.legal_mask[a];
            }
        }
        let d = PyDict::new(py);
        d.set_item("pile_card_ids", card_ids.into_pyarray(py))?;
        d.set_item("pile_feats", pile.into_pyarray(py))?;
        d.set_item("global_feats", glob.into_pyarray(py))?;
        d.set_item("legal_mask", mask.into_pyarray(py))?;
        Ok(d)
    }

    /// Step all non-finished environments in parallel.
    fn step<'py>(
        &mut self,
        py: Python<'py>,
        actions: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let act_slice = actions.as_slice()?;
        let n = self.envs.len();
        if act_slice.len() != n {
            return Err(PyValueError::new_err(format!(
                "actions length {} != num_envs {}",
                act_slice.len(),
                n
            )));
        }

        let results: Result<Vec<StepOutcome>, String> = py.allow_threads(|| {
            run_in_pool(&self.pool, || {
                self.envs
                    .par_iter_mut()
                    .enumerate()
                    .map(|(i, st)| {
                        if st.is_over() {
                            return Ok(StepOutcome {
                                done: false,
                                natural_done: false,
                                truncated: false,
                                rewards: [0.0, 0.0],
                                trunc_obs: None,
                                info: None,
                            });
                        }
                        let a = act_slice[i];
                        if a < 0 || (a as usize) >= NUM_ACTIONS {
                            return Err(format!("Env {} invalid action {}", i, a));
                        }
                        st.step(a as usize)
                            .map_err(|e| format!("Env {} step error: {}", i, e))?;

                        if let Some(outcome) = st.outcome {
                            match outcome {
                                GameOutcome::Natural {
                                    winner,
                                    vp,
                                    turns_taken,
                                } => {
                                    let r0 = outcome.terminal_reward(0).unwrap();
                                    let r1 = outcome.terminal_reward(1).unwrap();
                                    let w_code = match winner {
                                        Winner::Seat(0) => 0,
                                        Winner::Seat(1) => 1,
                                        Winner::Draw => -1,
                                        _ => -1,
                                    };
                                    Ok(StepOutcome {
                                        done: true,
                                        natural_done: true,
                                        truncated: false,
                                        rewards: [r0, r1],
                                        trunc_obs: None,
                                        info: Some(FinishedEpisodeInfo {
                                            env_idx: i,
                                            seed: st.seed,
                                            truncated: false,
                                            winner: w_code,
                                            vp,
                                            turns_taken,
                                            decisions: st.decision_count,
                                            empty_piles: st.empty_supply_piles(),
                                            provinces_left: st.supply_of(Card::Province),
                                            board_spec: kingdom_spec_from_board(&st.board),
                                            trunc_action_log: None,
                                        }),
                                    })
                                }
                                GameOutcome::Truncated { vp, turns_taken } => {
                                    let obs0 = Observation::from_state(st, 0);
                                    let obs1 = Observation::from_state(st, 1);
                                    Ok(StepOutcome {
                                        done: true,
                                        natural_done: false,
                                        truncated: true,
                                        rewards: [0.0, 0.0],
                                        trunc_obs: Some((obs0, obs1)),
                                        info: Some(FinishedEpisodeInfo {
                                            env_idx: i,
                                            seed: st.seed,
                                            truncated: true,
                                            winner: -2,
                                            vp,
                                            turns_taken,
                                            decisions: st.decision_count,
                                            empty_piles: st.empty_supply_piles(),
                                            provinces_left: st.supply_of(Card::Province),
                                            board_spec: kingdom_spec_from_board(&st.board),
                                            trunc_action_log: Some(st.action_log.clone()),
                                        }),
                                    })
                                }
                            }
                        } else {
                            Ok(StepOutcome {
                                done: false,
                                natural_done: false,
                                truncated: false,
                                rewards: [0.0, 0.0],
                                trunc_obs: None,
                                info: None,
                            })
                        }
                    })
                    .collect()
            })
        });

        let outcomes = results.map_err(PyValueError::new_err)?;

        if self.auto_reset {
            let mut to_reset: Vec<(usize, u64)> = Vec::new();
            for (i, o) in outcomes.iter().enumerate() {
                if o.done {
                    let s = self.next_seed;
                    self.next_seed = self.next_seed.wrapping_add(1);
                    to_reset.push((i, s));
                }
            }
            if !to_reset.is_empty() {
                let board_source = self.board_source.clone();
                let cap = self.max_turns_per_player;
                let rop = self.random_opening_prob;
                let fresh: Vec<(usize, GameState)> = py.allow_threads(|| {
                    run_in_pool(&self.pool, || {
                        to_reset
                            .par_iter()
                            .map(|&(idx, s)| {
                                let board = board_source.board_for_seed(s);
                                (idx, new_env_state(board, s, cap, rop))
                            })
                            .collect()
                    })
                });
                for (idx, st) in fresh {
                    self.envs[idx] = st;
                }
            }
        }

        let mut done_arr = Array1::<bool>::from_elem(n, false);
        let mut nat_arr = Array1::<bool>::from_elem(n, false);
        let mut trunc_arr = Array1::<bool>::from_elem(n, false);
        let mut rew_arr = Array2::<f32>::zeros((n, 2));

        let trunc_list = PyList::empty(py);
        let finished_list = PyList::empty(py);

        for (i, o) in outcomes.into_iter().enumerate() {
            done_arr[i] = o.done;
            nat_arr[i] = o.natural_done;
            trunc_arr[i] = o.truncated;
            rew_arr[[i, 0]] = o.rewards[0];
            rew_arr[[i, 1]] = o.rewards[1];

            if let Some((obs0, obs1)) = o.trunc_obs {
                let td = PyDict::new(py);
                td.set_item("env_idx", i)?;
                let mut cid0 = Array1::<i64>::zeros(NUM_PILES);
                let mut cid1 = Array1::<i64>::zeros(NUM_PILES);
                let mut p0 = Array2::<f32>::zeros((NUM_PILES, PILE_FEAT_DIM));
                let mut g0 = Array1::<f32>::zeros(GLOBAL_FEAT_DIM);
                let mut p1 = Array2::<f32>::zeros((NUM_PILES, PILE_FEAT_DIM));
                let mut g1 = Array1::<f32>::zeros(GLOBAL_FEAT_DIM);
                for p in 0..NUM_PILES {
                    cid0[p] = obs0.card_ids[p] as i64;
                    cid1[p] = obs1.card_ids[p] as i64;
                    for f in 0..PILE_FEAT_DIM {
                        p0[[p, f]] = obs0.pile_feats[p][f];
                        p1[[p, f]] = obs1.pile_feats[p][f];
                    }
                }
                for f in 0..GLOBAL_FEAT_DIM {
                    g0[f] = obs0.global_feats[f];
                    g1[f] = obs1.global_feats[f];
                }
                td.set_item("seat0_pile_card_ids", cid0.into_pyarray(py))?;
                td.set_item("seat0_pile_feats", p0.into_pyarray(py))?;
                td.set_item("seat0_global_feats", g0.into_pyarray(py))?;
                td.set_item("seat1_pile_card_ids", cid1.into_pyarray(py))?;
                td.set_item("seat1_pile_feats", p1.into_pyarray(py))?;
                td.set_item("seat1_global_feats", g1.into_pyarray(py))?;
                trunc_list.append(td)?;
            }

            if let Some(info) = o.info {
                let fd = PyDict::new(py);
                fd.set_item("env_idx", info.env_idx)?;
                fd.set_item("seed", info.seed)?;
                fd.set_item("truncated", info.truncated)?;
                fd.set_item("winner", info.winner)?;
                fd.set_item("vp0", info.vp[0])?;
                fd.set_item("vp1", info.vp[1])?;
                fd.set_item("turns0", info.turns_taken[0])?;
                fd.set_item("turns1", info.turns_taken[1])?;
                fd.set_item("decisions", info.decisions)?;
                fd.set_item("empty_piles", info.empty_piles)?;
                fd.set_item("provinces_left", info.provinces_left)?;
                fd.set_item("board_spec", info.board_spec)?;
                if let Some(log) = info.trunc_action_log {
                    fd.set_item("action_log", log)?;
                }
                finished_list.append(fd)?;
            }
        }

        let obs = self.observe(py)?;
        let out = PyDict::new(py);
        out.set_item("obs", obs)?;
        out.set_item("done", done_arr.into_pyarray(py))?;
        out.set_item("natural_done", nat_arr.into_pyarray(py))?;
        out.set_item("truncated", trunc_arr.into_pyarray(py))?;
        out.set_item("terminal_rewards", rew_arr.into_pyarray(py))?;
        out.set_item("trunc_obs", trunc_list)?;
        out.set_item("finished", finished_list)?;
        Ok(out)
    }

    /// Query one of the frozen scripted bots (`big_money`, `big_money_smithy`, `engine`, `gardens_rush`).
    fn bot_actions<'py>(&self, py: Python<'py>, bot_name: &str) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let bot = BotKind::from_str(bot_name)
            .ok_or_else(|| PyValueError::new_err(format!("Unknown bot: {}", bot_name)))?;
        let acts: Vec<i64> = py.allow_threads(|| {
            run_in_pool(&self.pool, || {
                self.envs
                    .par_iter()
                    .map(|st| {
                        if st.is_over() {
                            ACTION_PASS as i64
                        } else {
                            bot.choose_action(st) as i64
                        }
                    })
                    .collect()
            })
        });
        Ok(Array1::from_vec(acts).into_pyarray(py))
    }

    /// Return exact action logs for every env (for replay parity checks).
    fn action_logs(&self) -> Vec<Vec<u8>> {
        self.envs.iter().map(|st| st.action_log.clone()).collect()
    }
}

#[pyfunction]
fn board_card_names(kingdom: &str) -> PyResult<Vec<String>> {
    let board = parse_single_kingdom(kingdom)?;
    Ok(board.iter().map(|c| c.name().to_string()).collect())
}

#[pyfunction]
fn make_last_province_loss_case() -> PyResult<String> {
    let mut st = GameState::new_with_cap(999_001, DEFAULT_MAX_TURNS_PER_PLAYER);
    let prov_slot = st.slot_of(Card::Province).unwrap();
    st.supply[prov_slot] = 1;
    st.turn_player = 1;
    st.active_seat = 1;
    st.phase = Phase::Buy;
    st.actions = 0;
    st.buys = 1;
    st.coins = 0;
    st.turns_taken = [1, 0];
    st.turn_number = 1;

    st.players[1].hand = vec![
        Card::Province,
        Card::Province,
        Card::Estate,
        Card::Estate,
        Card::Estate,
    ];
    st.players[1].draw = vec![Card::Copper; 5];
    st.players[1].discard.clear();
    st.players[1].in_play.clear();

    st.players[0].hand = vec![
        Card::Gold,
        Card::Gold,
        Card::Copper,
        Card::Copper,
        Card::Copper,
    ];
    st.players[0].draw = vec![Card::Copper; 5];
    st.players[0].discard.clear();
    st.players[0].in_play.clear();

    serde_json::to_string(&st)
        .map_err(|e| PyValueError::new_err(format!("Serialization error: {}", e)))
}

#[pyfunction]
fn make_militia_interrupt_case() -> PyResult<String> {
    // Seat 0 holds Militia + Gold + 3 Coppers; Seat 1 holds 5 cards (2 Estates, 3 Coppers) and is behind on VP.
    // Playing Militia interrupts Seat 0's turn to force 2 discards from Seat 1 (`active_seat=1 != turn_player=0`),
    // then returns to Seat 0 who can buy the last Province and win.
    let board = board_from_name("first_game").unwrap();
    let mut st = GameState::new_with_board(board, 999_002, DEFAULT_MAX_TURNS_PER_PLAYER);
    let prov_slot = st.slot_of(Card::Province).unwrap();
    st.supply[prov_slot] = 1;
    st.turn_player = 0;
    st.active_seat = 0;
    st.phase = Phase::Action;
    st.actions = 1;
    st.buys = 1;
    st.coins = 0;
    st.turns_taken = [1, 1];
    st.turn_number = 2;

    st.players[0].hand = vec![
        Card::Militia,
        Card::Gold,
        Card::Copper,
        Card::Copper,
        Card::Copper,
    ];
    st.players[0].draw = vec![Card::Estate, Card::Estate, Card::Estate, Card::Copper, Card::Copper];
    st.players[0].discard.clear();
    st.players[0].in_play.clear();

    st.players[1].hand = vec![
        Card::Estate,
        Card::Estate,
        Card::Copper,
        Card::Copper,
        Card::Copper,
    ];
    st.players[1].draw = vec![Card::Copper; 5];
    st.players[1].discard.clear();
    st.players[1].in_play.clear();

    serde_json::to_string(&st)
        .map_err(|e| PyValueError::new_err(format!("Serialization error: {}", e)))
}

#[pyfunction]
#[pyo3(signature = (split="test", count=16, base_seed=0))]
fn sample_kingdom_specs(split: &str, count: usize, base_seed: u64) -> PyResult<Vec<String>> {
    let ks = match split.trim().to_ascii_lowercase().as_str() {
        "train" | "random_train" => KingdomSplit::Train,
        "test" | "random_test" => KingdomSplit::Test,
        "any" | "random" => KingdomSplit::Any,
        _ => {
            return Err(PyValueError::new_err(format!(
                "Unknown split '{}', expected 'train', 'test', or 'any'",
                split
            )))
        }
    };
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let b = sample_random_board(base_seed + i as u64, ks);
        out.push(kingdom_spec_from_board(&b));
    }
    Ok(out)
}

#[pyfunction]
fn is_test_kingdom(kingdom: &str) -> PyResult<bool> {
    let board = parse_single_kingdom(kingdom)?;
    Ok(is_heldout_test_kingdom(&board))
}

#[pyfunction]
#[pyo3(signature = (seed, max_turns_per_player, actions, kingdom="kingdom1"))]
fn replay_in_rust<'py>(
    py: Python<'py>,
    seed: u64,
    max_turns_per_player: u16,
    actions: Vec<u8>,
    kingdom: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let board = parse_single_kingdom(kingdom)?;
    let st = GameState::replay_with_board(board, seed, max_turns_per_player, &actions)
        .map_err(PyValueError::new_err)?;
    let obs = Observation::from_state(&st, st.active_seat);
    let mut card_ids = Array1::<i64>::zeros(NUM_PILES);
    let mut pile = Array2::<f32>::zeros((NUM_PILES, PILE_FEAT_DIM));
    let mut glob = Array1::<f32>::zeros(GLOBAL_FEAT_DIM);
    let mut mask = Array1::<bool>::from_elem(NUM_ACTIONS, false);
    for p in 0..NUM_PILES {
        card_ids[p] = obs.card_ids[p] as i64;
        for f in 0..PILE_FEAT_DIM {
            pile[[p, f]] = obs.pile_feats[p][f];
        }
    }
    for f in 0..GLOBAL_FEAT_DIM {
        glob[f] = obs.global_feats[f];
    }
    for a in 0..NUM_ACTIONS {
        mask[a] = obs.legal_mask[a];
    }
    let d = PyDict::new(py);
    d.set_item("pile_card_ids", card_ids.into_pyarray(py))?;
    d.set_item("pile_feats", pile.into_pyarray(py))?;
    d.set_item("global_feats", glob.into_pyarray(py))?;
    d.set_item("legal_mask", mask.into_pyarray(py))?;
    d.set_item("active_seat", st.active_seat)?;
    d.set_item("is_over", st.is_over())?;
    d.set_item("vp0", st.player_vp(0))?;
    d.set_item("vp1", st.player_vp(1))?;
    d.set_item("decisions", st.decision_count)?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (num_games=2500, base_seed=42000, noise_eps=0.12, max_samples_per_game=24, rust_threads=0, kingdom="kingdom1"))]
fn generate_winner_dataset<'py>(
    py: Python<'py>,
    num_games: usize,
    base_seed: u64,
    noise_eps: f64,
    max_samples_per_game: usize,
    rust_threads: usize,
    kingdom: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let board_source = parse_kingdom_source(kingdom)?;
    let pool = build_pool(rust_threads)?;

    struct SampleRow {
        game_id: i32,
        turn: i32,
        vp_lead: f32,
        provinces_left: f32,
        outcome: f32,
        obs: Observation,
    }

    let rows: Vec<SampleRow> = py.allow_threads(|| {
        run_in_pool(&pool, || {
            (0..num_games)
                .into_par_iter()
                .flat_map(|g| {
                    let seed = base_seed + g as u64;
                    let board = board_source.board_for_seed(seed);
                    let primary_bot = if board.contains(&Card::Gardens) && board.contains(&Card::Workshop) {
                        BotKind::GardensRush
                    } else if board.contains(&Card::Chapel) && board.contains(&Card::Festival) {
                        BotKind::Engine
                    } else {
                        BotKind::BigMoneyBest
                    };
                    let secondary_bot = if board.contains(&Card::Smithy) {
                        BotKind::BigMoneySmithy
                    } else {
                        BotKind::BigMoneyBest
                    };
                    let bots = [primary_bot, secondary_bot, BotKind::BigMoney];
                    let s0 = bots[(g / 3) % 3];
                    let s1 = bots[g % 3];
                    let mut rng = ChaCha8Rng::seed_from_u64(seed ^ 0x517C_C1B7_2722_0A95);
                    let mut st = GameState::new_with_board(board, seed, DEFAULT_MAX_TURNS_PER_PLAYER);

                    let mut captured: Vec<(Observation, i32, f32, f32, usize)> = Vec::new();
                    while !st.is_over() {
                        let seat = st.active_seat;
                        let obs = Observation::from_state(&st, seat);
                        let my_vp = st.player_vp(seat);
                        let opp_vp = st.player_vp(1 - seat);
                        let prov = st.supply_of(Card::Province) as f32;
                        captured.push((
                            obs,
                            st.turn_number as i32,
                            (my_vp - opp_vp) as f32,
                            prov,
                            seat,
                        ));

                        let u = (rng.next_u64() as f64) / (u64::MAX as f64);
                        let action = if u < noise_eps {
                            let mask = st.legal_action_mask();
                            let legal: Vec<usize> = (0..NUM_ACTIONS).filter(|&a| mask[a]).collect();
                            legal[(rng.next_u64() as usize) % legal.len()]
                        } else {
                            let b = if seat == 0 { s0 } else { s1 };
                            b.choose_action(&st)
                        };
                        st.step(action).expect("Legal action");
                    }

                    let Some(outcome) = st.outcome else {
                        return Vec::new();
                    };
                    if outcome.is_truncated() {
                        return Vec::new();
                    }

                    let total = captured.len();
                    let stride = if total <= max_samples_per_game {
                        1
                    } else {
                        (total + max_samples_per_game - 1) / max_samples_per_game
                    };

                    let mut out = Vec::new();
                    for (idx, (obs, turn, vp_lead, prov, seat)) in captured.into_iter().enumerate() {
                        if idx % stride != 0 {
                            continue;
                        }
                        if let Some(r) = outcome.terminal_reward(seat) {
                            out.push(SampleRow {
                                game_id: g as i32,
                                turn,
                                vp_lead,
                                provinces_left: prov,
                                outcome: r,
                                obs,
                            });
                        }
                    }
                    out
                })
                .collect()
        })
    });

    let m = rows.len();
    let mut card_ids = Array2::<i64>::zeros((m, NUM_PILES));
    let mut pile = Array3::<f32>::zeros((m, NUM_PILES, PILE_FEAT_DIM));
    let mut glob = Array2::<f32>::zeros((m, GLOBAL_FEAT_DIM));
    let mut game_ids = Array1::<i32>::zeros(m);
    let mut turns = Array1::<i32>::zeros(m);
    let mut vp_leads = Array1::<f32>::zeros(m);
    let mut provs = Array1::<f32>::zeros(m);
    let mut targets = Array1::<f32>::zeros(m);

    for (i, row) in rows.into_iter().enumerate() {
        for p in 0..NUM_PILES {
            card_ids[[i, p]] = row.obs.card_ids[p] as i64;
            for f in 0..PILE_FEAT_DIM {
                pile[[i, p, f]] = row.obs.pile_feats[p][f];
            }
        }
        for f in 0..GLOBAL_FEAT_DIM {
            glob[[i, f]] = row.obs.global_feats[f];
        }
        game_ids[i] = row.game_id;
        turns[i] = row.turn;
        vp_leads[i] = row.vp_lead;
        provs[i] = row.provinces_left;
        targets[i] = row.outcome;
    }

    let d = PyDict::new(py);
    d.set_item("pile_card_ids", card_ids.into_pyarray(py))?;
    d.set_item("pile_feats", pile.into_pyarray(py))?;
    d.set_item("global_feats", glob.into_pyarray(py))?;
    d.set_item("game_id", game_ids.into_pyarray(py))?;
    d.set_item("turn", turns.into_pyarray(py))?;
    d.set_item("vp_lead", vp_leads.into_pyarray(py))?;
    d.set_item("provinces_left", provs.into_pyarray(py))?;
    d.set_item("target", targets.into_pyarray(py))?;
    Ok(d)
}

#[pyfunction]
#[pyo3(signature = (seed, max_turns_per_player, seat0_name, seat1_name, actions, kingdom="kingdom1"))]
fn export_replay_json(
    seed: u64,
    max_turns_per_player: u16,
    seat0_name: String,
    seat1_name: String,
    actions: Vec<u8>,
    kingdom: &str,
) -> PyResult<String> {
    let board = parse_single_kingdom(kingdom)?;
    let replay = record_replay_from_actions_on_board(
        board,
        seed,
        max_turns_per_player,
        [seat0_name, seat1_name],
        &actions,
    )
    .map_err(PyValueError::new_err)?;
    serde_json::to_string_pretty(&replay)
        .map_err(|e| PyValueError::new_err(format!("Failed to serialize replay: {}", e)))
}

#[pymodule]
fn dominion_env(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("NUM_PILES", NUM_PILES)?;
    m.add("NUM_ACTIONS", NUM_ACTIONS)?;
    m.add("ACTION_PASS", ACTION_PASS)?;
    m.add("NUM_CARD_TYPES", NUM_CARD_TYPES)?;
    m.add("PILE_FEAT_DIM", PILE_FEAT_DIM)?;
    m.add("GLOBAL_FEAT_DIM", GLOBAL_FEAT_DIM)?;
    m.add("GLOBAL_ACTIVE_VIEW_IDX", GLOBAL_ACTIVE_VIEW_IDX)?;
    m.add("GLOBAL_IS_MY_TURN_IDX", GLOBAL_IS_MY_TURN_IDX)?;
    m.add("GLOBAL_COINS_IDX", GLOBAL_COINS_IDX)?;
    m.add("GLOBAL_TURN_IDX", GLOBAL_TURN_IDX)?;
    m.add("GLOBAL_SEAT0_IDX", GLOBAL_SEAT0_IDX)?;
    m.add("GLOBAL_PROV_IDX", GLOBAL_PROV_IDX)?;
    m.add("GLOBAL_VP_DIFF_IDX", GLOBAL_VP_DIFF_IDX)?;
    m.add_class::<PyVecEnv>()?;
    m.add_function(wrap_pyfunction!(board_card_names, m)?)?;
    m.add_function(wrap_pyfunction!(make_last_province_loss_case, m)?)?;
    m.add_function(wrap_pyfunction!(make_militia_interrupt_case, m)?)?;
    m.add_function(wrap_pyfunction!(sample_kingdom_specs, m)?)?;
    m.add_function(wrap_pyfunction!(is_test_kingdom, m)?)?;
    m.add_function(wrap_pyfunction!(replay_in_rust, m)?)?;
    m.add_function(wrap_pyfunction!(export_replay_json, m)?)?;
    m.add_function(wrap_pyfunction!(generate_winner_dataset, m)?)?;
    Ok(())
}
