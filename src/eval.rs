use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::bots::BotKind;
use crate::card::{Card, KINGDOM_1_BOARD, NUM_PILES};
use crate::state::{GameOutcome, GameState, Winner, DEFAULT_MAX_TURNS_PER_PLAYER};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MatchSummary {
    pub bot_a: String,
    pub bot_b: String,
    pub num_pairs: usize,
    pub base_seed: u64,
    pub total_games: usize,
    pub natural_games: usize,
    pub truncated_games: usize,
    pub a_wins: usize,
    pub b_wins: usize,
    pub draws: usize,
    pub a_score_as_seat0: f64,
    pub a_score_as_seat1: f64,
    pub mean_pair_score: f64,
    pub pair_std: f64,
    pub ci95_low: f64,
    pub ci95_high: f64,
    pub avg_turns_per_player: f64,
    pub avg_decisions: f64,
    pub avg_a_vp: f64,
    pub avg_b_vp: f64,
}

#[derive(Debug, Clone)]
struct SingleGameResult {
    a_score: f64,
    truncated: bool,
    a_win: bool,
    b_win: bool,
    draw: bool,
    turns: f64,
    decisions: u32,
    a_vp: i32,
    b_vp: i32,
}

pub fn play_bot_game(
    seat0: BotKind,
    seat1: BotKind,
    seed: u64,
    max_turns: u16,
) -> GameState {
    play_bot_game_on_board(KINGDOM_1_BOARD, seat0, seat1, seed, max_turns)
}

pub fn play_bot_game_on_board(
    board: [Card; NUM_PILES],
    seat0: BotKind,
    seat1: BotKind,
    seed: u64,
    max_turns: u16,
) -> GameState {
    let mut state = GameState::new_with_board(board, seed, max_turns);
    while !state.is_over() {
        let bot = if state.active_seat == 0 { seat0 } else { seat1 };
        let action = bot.choose_action(&state);
        state.step(action).expect("Bot chose illegal action");
    }
    state
}

fn eval_single_game(
    board: [Card; NUM_PILES],
    bot_a: BotKind,
    bot_b: BotKind,
    a_seat: usize,
    seed: u64,
) -> SingleGameResult {
    let (s0, s1) = if a_seat == 0 {
        (bot_a, bot_b)
    } else {
        (bot_b, bot_a)
    };
    let state = play_bot_game_on_board(board, s0, s1, seed, DEFAULT_MAX_TURNS_PER_PLAYER);
    let outcome = state.outcome.expect("Game must finish");
    match outcome {
        GameOutcome::Natural {
            winner,
            vp,
            turns_taken,
        } => {
            let (a_win, b_win, draw, a_score) = match winner {
                Winner::Seat(w) if w == a_seat => (true, false, false, 1.0),
                Winner::Seat(_) => (false, true, false, 0.0),
                Winner::Draw => (false, false, true, 0.5),
            };
            SingleGameResult {
                a_score,
                truncated: false,
                a_win,
                b_win,
                draw,
                turns: (turns_taken[0] as f64 + turns_taken[1] as f64) * 0.5,
                decisions: state.decision_count,
                a_vp: vp[a_seat],
                b_vp: vp[1 - a_seat],
            }
        }
        GameOutcome::Truncated { vp, turns_taken } => SingleGameResult {
            a_score: 0.5,
            truncated: true,
            a_win: false,
            b_win: false,
            draw: false,
            turns: (turns_taken[0] as f64 + turns_taken[1] as f64) * 0.5,
            decisions: state.decision_count,
            a_vp: vp[a_seat],
            b_vp: vp[1 - a_seat],
        },
    }
}

/// Runs `num_pairs` seat-swapped pairs with paired shuffle seeds (Bot A vs. Bot B).
/// Uncertainty (95% CI) is computed over the `num_pairs` pair scores.
pub fn run_paired_match(
    bot_a: BotKind,
    bot_b: BotKind,
    num_pairs: usize,
    base_seed: u64,
) -> MatchSummary {
    run_paired_match_on_board(KINGDOM_1_BOARD, bot_a, bot_b, num_pairs, base_seed)
}

pub fn run_paired_match_on_board(
    board: [Card; NUM_PILES],
    bot_a: BotKind,
    bot_b: BotKind,
    num_pairs: usize,
    base_seed: u64,
) -> MatchSummary {
    let pair_results: Vec<(SingleGameResult, SingleGameResult)> = (0..num_pairs)
        .into_par_iter()
        .map(|i| {
            let seed = base_seed + i as u64;
            let g0 = eval_single_game(board, bot_a, bot_b, 0, seed);
            let g1 = eval_single_game(board, bot_a, bot_b, 1, seed);
            (g0, g1)
        })
        .collect();

    let mut pair_scores = Vec::with_capacity(num_pairs);
    let mut a_wins = 0usize;
    let mut b_wins = 0usize;
    let mut draws = 0usize;
    let mut truncated_games = 0usize;
    let mut s0_sum = 0.0f64;
    let mut s1_sum = 0.0f64;
    let mut turn_sum = 0.0f64;
    let mut dec_sum = 0u64;
    let mut a_vp_sum = 0i64;
    let mut b_vp_sum = 0i64;

    for (g0, g1) in &pair_results {
        pair_scores.push(0.5 * (g0.a_score + g1.a_score));
        s0_sum += g0.a_score;
        s1_sum += g1.a_score;
        for g in [g0, g1] {
            if g.truncated {
                truncated_games += 1;
            }
            if g.a_win {
                a_wins += 1;
            }
            if g.b_win {
                b_wins += 1;
            }
            if g.draw {
                draws += 1;
            }
            turn_sum += g.turns;
            dec_sum += g.decisions as u64;
            a_vp_sum += g.a_vp as i64;
            b_vp_sum += g.b_vp as i64;
        }
    }

    let n = num_pairs as f64;
    let total_games = num_pairs * 2;
    let mean = pair_scores.iter().sum::<f64>() / n;
    let var = if num_pairs > 1 {
        pair_scores
            .iter()
            .map(|&x| (x - mean).powi(2))
            .sum::<f64>()
            / (n - 1.0)
    } else {
        0.0
    };
    let std = var.sqrt();
    let half_ci = 1.96 * std / n.sqrt();

    MatchSummary {
        bot_a: bot_a.display_name().to_string(),
        bot_b: bot_b.display_name().to_string(),
        num_pairs,
        base_seed,
        total_games,
        natural_games: total_games - truncated_games,
        truncated_games,
        a_wins,
        b_wins,
        draws,
        a_score_as_seat0: s0_sum / n,
        a_score_as_seat1: s1_sum / n,
        mean_pair_score: mean,
        pair_std: std,
        ci95_low: (mean - half_ci).max(0.0),
        ci95_high: (mean + half_ci).min(1.0),
        avg_turns_per_player: turn_sum / total_games as f64,
        avg_decisions: dec_sum as f64 / total_games as f64,
        avg_a_vp: a_vp_sum as f64 / total_games as f64,
        avg_b_vp: b_vp_sum as f64 / total_games as f64,
    }
}

/// A frozen legal midgame position where the engine is partially built.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SavedMidgame {
    pub id: usize,
    pub source_seed: u64,
    pub pilot_seat: usize,
    pub turn_number: u16,
    pub state: GameState,
    pub pilot_script_score: f64,
    pub pilot_script_truncated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MidgameSuite {
    pub description: String,
    pub opponent: String,
    pub pilot_bot: String,
    pub count: usize,
    pub pilot_mean_score: f64,
    pub pilot_ci95_low: f64,
    pub pilot_ci95_high: f64,
    pub truncated_count: usize,
    pub positions: Vec<SavedMidgame>,
}

fn is_partially_built_engine_position(state: &GameState, engine_seat: usize) -> bool {
    if state.is_over() || state.active_seat != engine_seat || !state.pending.is_empty() {
        return false;
    }
    let turn = state.turns_taken[engine_seat];
    if !(5..=9).contains(&turn) {
        return false;
    }
    if state.supply_of(Card::Province) < 5 {
        return false;
    }
    let owned = state.players[engine_seat].total_owned_by_card();
    let junk = owned[Card::Copper.id()] + owned[Card::Estate.id()];
    let festivals = owned[Card::Festival.id()];
    let villages = owned[Card::Village.id()];
    let smithies = owned[Card::Smithy.id()];
    let markets = owned[Card::Market.id()];
    let chapels = owned[Card::Chapel.id()];

    // Engine is genuinely underway: has Chapel, trashed at least 4 starting junk cards,
    // owns at least 1 Smithy and 1 Festival/Village (plus at least 1 Festival/Market or 3+ engine pieces).
    chapels >= 1
        && junk <= 6
        && smithies >= 1
        && (festivals + villages) >= 1
        && (festivals >= 1 || markets >= 1 || (festivals + villages + smithies) >= 3)
}

/// Generates `count` frozen legal midgame positions (half with pilot as Seat 0, half as Seat 1)
/// from seeds completely disjoint from calibration, and records the scripted EngineBot's
/// baseline completion score against Big Money + Smithy from those exact states.
pub fn generate_saved_midgame_suite(count: usize, start_seed: u64) -> MidgameSuite {
    let mut positions = Vec::with_capacity(count);
    let mut seed = start_seed;
    let half = count / 2;

    while positions.len() < count {
        let pilot_seat = if positions.len() < half { 0 } else { 1 };
        let (s0, s1) = if pilot_seat == 0 {
            (BotKind::Engine, BotKind::BigMoneySmithy)
        } else {
            (BotKind::BigMoneySmithy, BotKind::Engine)
        };

        let mut state = GameState::new_with_cap(seed, DEFAULT_MAX_TURNS_PER_PLAYER);
        let mut captured: Option<GameState> = None;

        while !state.is_over() {
            if captured.is_none()
                && state.phase == crate::state::Phase::Action
                && is_partially_built_engine_position(&state, pilot_seat)
            {
                // Pick the start of the engine seat's turn (first decision in Action phase).
                captured = Some(state.clone());
            }
            let bot = if state.active_seat == 0 { s0 } else { s1 };
            let action = bot.choose_action(&state);
            state.step(action).expect("Legal move");
        }

        if let Some(mid_state) = captured {
            let outcome = state.outcome.expect("Finished");
            let (score, truncated) = match outcome.match_score(pilot_seat) {
                Some(sc) => (sc, false),
                None => (0.5, true),
            };
            positions.push(SavedMidgame {
                id: positions.len(),
                source_seed: seed,
                pilot_seat,
                turn_number: mid_state.turn_number,
                state: mid_state,
                pilot_script_score: score,
                pilot_script_truncated: truncated,
            });
        }
        seed += 1;
    }

    let n = positions.len() as f64;
    let mean = positions.iter().map(|p| p.pilot_script_score).sum::<f64>() / n;
    let var = if positions.len() > 1 {
        positions
            .iter()
            .map(|p| (p.pilot_script_score - mean).powi(2))
            .sum::<f64>()
            / (n - 1.0)
    } else {
        0.0
    };
    let half_ci = 1.96 * var.sqrt() / n.sqrt();
    let truncated_count = positions.iter().filter(|p| p.pilot_script_truncated).count();

    MidgameSuite {
        description: "Frozen legal midgame positions where the Chapel-Village-Smithy-Market engine is partially built (Turns 6-10, Provinces >= 5, junk <= 6, Chapel+Village+Smithy owned).".to_string(),
        opponent: BotKind::BigMoneySmithy.display_name().to_string(),
        pilot_bot: BotKind::Engine.display_name().to_string(),
        count: positions.len(),
        pilot_mean_score: mean,
        pilot_ci95_low: (mean - half_ci).max(0.0),
        pilot_ci95_high: (mean + half_ci).min(1.0),
        truncated_count,
        positions,
    }
}

/// Evaluates any BotKind finishing all frozen saved midgames against Big Money + Smithy.
pub fn eval_bot_on_midgames(suite: &MidgameSuite, pilot: BotKind) -> (f64, f64, f64) {
    let scores: Vec<f64> = suite
        .positions
        .par_iter()
        .map(|pos| {
            let mut st = pos.state.clone();
            while !st.is_over() {
                let bot = if st.active_seat == pos.pilot_seat {
                    pilot
                } else {
                    BotKind::BigMoneySmithy
                };
                let a = bot.choose_action(&st);
                st.step(a).expect("Legal move");
            }
            st.outcome
                .and_then(|o| o.match_score(pos.pilot_seat))
                .unwrap_or(0.5)
        })
        .collect();

    let n = scores.len() as f64;
    let mean = scores.iter().sum::<f64>() / n;
    let var = if scores.len() > 1 {
        scores.iter().map(|&s| (s - mean).powi(2)).sum::<f64>() / (n - 1.0)
    } else {
        0.0
    };
    let half_ci = 1.96 * var.sqrt() / n.sqrt();
    (mean, (mean - half_ci).max(0.0), (mean + half_ci).min(1.0))
}
