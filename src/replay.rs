use serde::{Deserialize, Serialize};

use crate::bots::BotKind;
use crate::card::{Card, ACTION_PASS, KINGDOM_1_BOARD, NUM_ACTIONS, NUM_PILES};
use crate::state::{GameOutcome, GameState, PendingEffect, Phase, DEFAULT_MAX_TURNS_PER_PLAYER};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlayerFrameView {
    pub hand: Vec<usize>,
    pub draw: Vec<usize>,
    pub discard: Vec<usize>,
    pub in_play: Vec<usize>,
    pub known_top_count: usize,
    pub discard_top: Option<usize>,
    pub total_owned: [u8; NUM_PILES],
    pub vp: i32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayFrame {
    pub step: usize,
    pub turn_number: u16,
    pub turns_taken: [u16; 2],
    pub turn_player: usize,
    pub active_seat: usize,
    pub phase: String,
    pub pending_label: Option<String>,
    pub actions: u16,
    pub buys: u16,
    pub coins: u16,
    pub merchant_bonus: u16,
    pub supply: [u8; NUM_PILES],
    pub trash: Vec<usize>,
    pub players: [PlayerFrameView; 2],
    pub legal_mask: [bool; NUM_ACTIONS],
    pub chosen_action: Option<usize>,
    pub chosen_action_label: Option<String>,
    pub outcome: Option<GameOutcome>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReplayLog {
    pub seed: u64,
    pub seat_names: [String; 2],
    pub card_names: Vec<String>,
    pub card_costs: Vec<u16>,
    pub card_types: Vec<String>,
    pub max_turns_per_player: u16,
    pub outcome: Option<GameOutcome>,
    pub total_decisions: u32,
    pub action_log: Vec<u8>,
    pub frames: Vec<ReplayFrame>,
}

pub fn describe_action(state: &GameState, action: usize) -> String {
    let seat_lbl = format!("P{}", state.active_seat);
    let act_name = state.action_name(action);
    if let Some(&eff) = state.pending.last() {
        return match eff {
            PendingEffect::ChapelTrash { .. } => {
                if action == ACTION_PASS {
                    format!("{} finishes Chapel trashing", seat_lbl)
                } else {
                    format!("{} trashes {} (Chapel)", seat_lbl, act_name)
                }
            }
            PendingEffect::CellarDiscard { discarded, .. } => {
                if action == ACTION_PASS {
                    format!("{} finishes Cellar (draws {})", seat_lbl, discarded)
                } else {
                    format!("{} discards {} (Cellar)", seat_lbl, act_name)
                }
            }
            PendingEffect::HarbingerTopdeck { .. } => {
                if action == ACTION_PASS {
                    format!("{} skips Harbinger topdeck", seat_lbl)
                } else {
                    format!("{} topdecks {} (Harbinger)", seat_lbl, act_name)
                }
            }
            PendingEffect::VassalPlay { card, .. } => {
                if action == ACTION_PASS {
                    format!("{} declines Vassal {}", seat_lbl, card.name())
                } else {
                    format!("{} plays {} via Vassal", seat_lbl, card.name())
                }
            }
            PendingEffect::PoacherDiscard { .. } => {
                format!("{} discards {} (Poacher)", seat_lbl, act_name)
            }
            PendingEffect::GainCard { dest, .. } => {
                let dst = match dest {
                    crate::state::GainDestination::Discard => "discard",
                    crate::state::GainDestination::Hand => "hand",
                };
                format!("{} gains {} to {}", seat_lbl, act_name, dst)
            }
            PendingEffect::MoneylenderTrash { .. } => {
                if action == ACTION_PASS {
                    format!("{} declines Moneylender trash", seat_lbl)
                } else {
                    format!("{} trashes Copper for +$3 (Moneylender)", seat_lbl)
                }
            }
            PendingEffect::RemodelTrash { .. } => {
                format!("{} trashes {} (Remodel)", seat_lbl, act_name)
            }
            PendingEffect::MineTrash { .. } => {
                if action == ACTION_PASS {
                    format!("{} declines Mine", seat_lbl)
                } else {
                    format!("{} trashes {} (Mine)", seat_lbl, act_name)
                }
            }
            PendingEffect::ArtisanTopdeck { .. } => {
                format!("{} topdecks {} (Artisan)", seat_lbl, act_name)
            }
            PendingEffect::ThroneRoomChoose { .. } => {
                if action == ACTION_PASS {
                    format!("{} skips Throne Room", seat_lbl)
                } else {
                    format!("{} Throne Rooms {}", seat_lbl, act_name)
                }
            }
            PendingEffect::ReplayAction { card, .. } => {
                format!("{} replays {} (Throne Room)", seat_lbl, card.name())
            }
            PendingEffect::LibraryPrompt { drawn_action, .. } => {
                if action == ACTION_PASS {
                    format!("{} sets aside {} (Library)", seat_lbl, drawn_action.name())
                } else {
                    format!("{} keeps {} (Library)", seat_lbl, drawn_action.name())
                }
            }
            PendingEffect::SentryTrash { .. } => {
                if action == ACTION_PASS {
                    format!("{} finishes Sentry trash", seat_lbl)
                } else {
                    format!("{} trashes {} (Sentry)", seat_lbl, act_name)
                }
            }
            PendingEffect::SentryDiscard { .. } => {
                if action == ACTION_PASS {
                    format!("{} finishes Sentry discard", seat_lbl)
                } else {
                    format!("{} discards {} (Sentry)", seat_lbl, act_name)
                }
            }
            PendingEffect::SentryOrder { .. } => {
                format!("{} puts {} on top (Sentry)", seat_lbl, act_name)
            }
            PendingEffect::MoatReact { attack_card, .. } => {
                if action == ACTION_PASS {
                    format!("{} declines Moat vs {}", seat_lbl, attack_card.name())
                } else {
                    format!("{} reveals Moat blocking {}", seat_lbl, attack_card.name())
                }
            }
            PendingEffect::MilitiaDiscard { .. } => {
                format!("{} discards {} (Militia)", seat_lbl, act_name)
            }
            PendingEffect::BureaucratTopdeck { .. } => {
                format!("{} topdecks {} (Bureaucrat)", seat_lbl, act_name)
            }
            PendingEffect::BanditChooseTrash { .. } => {
                format!("{} trashes {} (Bandit)", seat_lbl, act_name)
            }
        };
    }

    match state.phase {
        Phase::Action => {
            if action == ACTION_PASS {
                format!("{} ends Action phase", seat_lbl)
            } else {
                format!("{} plays {}", seat_lbl, act_name)
            }
        }
        Phase::Buy => {
            if action == ACTION_PASS {
                format!("{} ends Buy phase", seat_lbl)
            } else {
                format!("{} buys {}", seat_lbl, act_name)
            }
        }
    }
}

pub fn snapshot_frame(state: &GameState, step: usize, chosen_action: Option<usize>) -> ReplayFrame {
    let slot_of = |c: Card| state.slot_of(c).unwrap_or(0);
    let make_player = |seat: usize| {
        let p = &state.players[seat];
        PlayerFrameView {
            hand: p.hand.iter().map(|&c| slot_of(c)).collect(),
            draw: p.draw.iter().map(|&c| slot_of(c)).collect(),
            discard: p.discard.iter().map(|&c| slot_of(c)).collect(),
            in_play: p.in_play.iter().map(|&c| slot_of(c)).collect(),
            known_top_count: p.known_top_count,
            discard_top: p.discard_top().map(slot_of),
            total_owned: state.total_owned_on_board(seat),
            vp: state.player_vp(seat),
        }
    };

    let chosen_label = chosen_action.map(|a| describe_action(state, a));

    ReplayFrame {
        step,
        turn_number: state.turn_number,
        turns_taken: state.turns_taken,
        turn_player: state.turn_player,
        active_seat: state.active_seat,
        phase: match state.phase {
            Phase::Action => "Action".to_string(),
            Phase::Buy => "Buy".to_string(),
        },
        pending_label: state.pending.last().map(|e| e.label(state)),
        actions: state.actions,
        buys: state.buys,
        coins: state.coins,
        merchant_bonus: state.merchant_bonus,
        supply: state.supply,
        trash: state.trash.iter().map(|&c| slot_of(c)).collect(),
        players: [make_player(0), make_player(1)],
        legal_mask: state.legal_action_mask(),
        chosen_action,
        chosen_action_label: chosen_label,
        outcome: state.outcome,
    }
}

pub fn card_metadata_for_board(board: &[Card; NUM_PILES]) -> (Vec<String>, Vec<u16>, Vec<String>) {
    let names = board.iter().map(|c| c.name().to_string()).collect();
    let costs = board.iter().map(|c| c.cost()).collect();
    let types = board
        .iter()
        .map(|c| {
            if c.is_reaction() {
                "Action-Reaction".to_string()
            } else if c.is_attack() {
                "Action-Attack".to_string()
            } else if c.is_action() {
                "Action".to_string()
            } else if c.is_treasure() {
                "Treasure".to_string()
            } else if c.is_victory() {
                "Victory".to_string()
            } else {
                "Curse".to_string()
            }
        })
        .collect();
    (names, costs, types)
}

pub fn card_metadata() -> (Vec<String>, Vec<u16>, Vec<String>) {
    card_metadata_for_board(&KINGDOM_1_BOARD)
}

pub fn record_bot_game_replay(seat0: BotKind, seat1: BotKind, seed: u64) -> ReplayLog {
    record_bot_game_replay_on_board(KINGDOM_1_BOARD, seat0, seat1, seed)
}

pub fn record_bot_game_replay_on_board(
    board: [Card; NUM_PILES],
    seat0: BotKind,
    seat1: BotKind,
    seed: u64,
) -> ReplayLog {
    let mut state = GameState::new_with_board(board, seed, DEFAULT_MAX_TURNS_PER_PLAYER);
    let mut frames = Vec::with_capacity(200);
    let mut step = 0usize;

    while !state.is_over() {
        let bot = if state.active_seat == 0 { seat0 } else { seat1 };
        let action = bot.choose_action(&state);
        frames.push(snapshot_frame(&state, step, Some(action)));
        state.step(action).expect("Bot chose legal action");
        step += 1;
    }
    frames.push(snapshot_frame(&state, step, None));

    let (card_names, card_costs, card_types) = card_metadata_for_board(&state.board);
    ReplayLog {
        seed,
        seat_names: [
            seat0.display_name().to_string(),
            seat1.display_name().to_string(),
        ],
        card_names,
        card_costs,
        card_types,
        max_turns_per_player: state.max_turns_per_player,
        outcome: state.outcome,
        total_decisions: state.decision_count,
        action_log: state.action_log,
        frames,
    }
}

pub fn record_replay_from_actions(
    seed: u64,
    max_turns_per_player: u16,
    seat_names: [String; 2],
    actions: &[u8],
) -> Result<ReplayLog, String> {
    record_replay_from_actions_on_board(
        KINGDOM_1_BOARD,
        seed,
        max_turns_per_player,
        seat_names,
        actions,
    )
}

pub fn record_replay_from_actions_on_board(
    board: [Card; NUM_PILES],
    seed: u64,
    max_turns_per_player: u16,
    seat_names: [String; 2],
    actions: &[u8],
) -> Result<ReplayLog, String> {
    let mut state = GameState::new_with_board(board, seed, max_turns_per_player);
    let mut frames = Vec::with_capacity(actions.len() + 1);

    for (step, &a) in actions.iter().enumerate() {
        if state.is_over() {
            return Err(format!("Game ended early before action index {}", step));
        }
        frames.push(snapshot_frame(&state, step, Some(a as usize)));
        state
            .step(a as usize)
            .map_err(|e| format!("Replay failed at step {} (action {}): {}", step, a, e))?;
    }
    frames.push(snapshot_frame(&state, actions.len(), None));

    let (card_names, card_costs, card_types) = card_metadata_for_board(&state.board);
    Ok(ReplayLog {
        seed,
        seat_names,
        card_names,
        card_costs,
        card_types,
        max_turns_per_player: state.max_turns_per_player,
        outcome: state.outcome,
        total_decisions: state.decision_count,
        action_log: state.action_log,
        frames,
    })
}
