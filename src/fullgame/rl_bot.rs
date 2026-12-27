//! Bridge translating 2-player `FullGameState` (the interactive Base Set 2E web engine)
//! into the exact 17-pile `Observation` expected by our trained `RlModel`.

use crate::card::{
    Card, ACTION_PASS, BASIC_CARDS, NUM_ACTIONS, NUM_BASIC_PILES, NUM_PILES, NUM_STATIC_CARD_FEATS,
};
use crate::fullgame::cards::CardId;
use crate::fullgame::state::{
    DecisionPrompt, FullGameState, GainDestination, PendingStep, Phase, PlayerCommand,
    SupplyFilter,
};
use crate::obs::{Observation, GLOBAL_FEAT_DIM, PILE_FEAT_DIM};
use crate::rl_model::RlModel;

pub fn card_id_to_rl_card(c: CardId) -> Card {
    match c {
        CardId::Copper => Card::Copper,
        CardId::Silver => Card::Silver,
        CardId::Gold => Card::Gold,
        CardId::Estate => Card::Estate,
        CardId::Duchy => Card::Duchy,
        CardId::Province => Card::Province,
        CardId::Curse => Card::Curse,
        CardId::Chapel => Card::Chapel,
        CardId::Cellar => Card::Cellar,
        CardId::Harbinger => Card::Harbinger,
        CardId::Merchant => Card::Merchant,
        CardId::Vassal => Card::Vassal,
        CardId::Village => Card::Village,
        CardId::Poacher => Card::Poacher,
        CardId::Smithy => Card::Smithy,
        CardId::Festival => Card::Festival,
        CardId::Market => Card::Market,
        CardId::Workshop => Card::Workshop,
        CardId::Gardens => Card::Gardens,
        CardId::Moat => Card::Moat,
        CardId::Bureaucrat => Card::Bureaucrat,
        CardId::Militia => Card::Militia,
        CardId::Moneylender => Card::Moneylender,
        CardId::Remodel => Card::Remodel,
        CardId::ThroneRoom => Card::ThroneRoom,
        CardId::Bandit => Card::Bandit,
        CardId::CouncilRoom => Card::CouncilRoom,
        CardId::Laboratory => Card::Laboratory,
        CardId::Library => Card::Library,
        CardId::Mine => Card::Mine,
        CardId::Sentry => Card::Sentry,
        CardId::Witch => Card::Witch,
        CardId::Artisan => Card::Artisan,
    }
}

pub fn rl_card_to_card_id(c: Card) -> CardId {
    match c {
        Card::Copper => CardId::Copper,
        Card::Silver => CardId::Silver,
        Card::Gold => CardId::Gold,
        Card::Estate => CardId::Estate,
        Card::Duchy => CardId::Duchy,
        Card::Province => CardId::Province,
        Card::Curse => CardId::Curse,
        Card::Chapel => CardId::Chapel,
        Card::Cellar => CardId::Cellar,
        Card::Harbinger => CardId::Harbinger,
        Card::Merchant => CardId::Merchant,
        Card::Vassal => CardId::Vassal,
        Card::Village => CardId::Village,
        Card::Poacher => CardId::Poacher,
        Card::Smithy => CardId::Smithy,
        Card::Festival => CardId::Festival,
        Card::Market => CardId::Market,
        Card::Workshop => CardId::Workshop,
        Card::Gardens => CardId::Gardens,
        Card::Moat => CardId::Moat,
        Card::Bureaucrat => CardId::Bureaucrat,
        Card::Militia => CardId::Militia,
        Card::Moneylender => CardId::Moneylender,
        Card::Remodel => CardId::Remodel,
        Card::ThroneRoom => CardId::ThroneRoom,
        Card::Bandit => CardId::Bandit,
        Card::CouncilRoom => CardId::CouncilRoom,
        Card::Laboratory => CardId::Laboratory,
        Card::Library => CardId::Library,
        Card::Mine => CardId::Mine,
        Card::Sentry => CardId::Sentry,
        Card::Witch => CardId::Witch,
        Card::Artisan => CardId::Artisan,
    }
}

/// Canonical 17-pile board (`7` Basic + `10` Kingdom sorted by `(cost, Card::id())`).
pub fn canonical_board(state: &FullGameState) -> Result<[Card; NUM_PILES], String> {
    if state.num_players != 2 {
        return Err(format!(
            "RL agent only supports 2-player games (got {} players)",
            state.num_players
        ));
    }
    if state.kingdom.len() != NUM_PILES - NUM_BASIC_PILES {
        return Err(format!(
            "Expected 10 kingdom piles, got {}",
            state.kingdom.len()
        ));
    }
    let mut kcards: Vec<Card> = state.kingdom.iter().map(|&c| card_id_to_rl_card(c)).collect();
    kcards.sort_by_key(|c| (c.cost(), c.id()));
    let mut board = [Card::Copper; NUM_PILES];
    board[..NUM_BASIC_PILES].copy_from_slice(&BASIC_CARDS);
    board[NUM_BASIC_PILES..].copy_from_slice(&kcards);
    Ok(board)
}

#[inline]
fn slot_of_card(board: &[Card; NUM_PILES], card: Card) -> Option<usize> {
    board.iter().position(|&c| c == card)
}

fn count_on_board(zone: &[CardId], board: &[Card; NUM_PILES]) -> [u8; NUM_PILES] {
    let mut counts = [0u8; NUM_PILES];
    for &cid in zone {
        if let Some(slot) = slot_of_card(board, card_id_to_rl_card(cid)) {
            counts[slot] = counts[slot].saturating_add(1);
        }
    }
    counts
}

/// Optional override when splitting `PendingStep::SentryDecide` into the RL model's
/// `SentryTrash` (kind 13) and `SentryDiscard` (kind 14) queries.
#[derive(Clone, Copy)]
enum SentryOverride {
    None,
    Trash,
    Discard,
}

/// Translates a 2-player `FullGameState` at `state.active_seat` into an exact RL `Observation`.
pub fn build_observation(
    state: &FullGameState,
    board: &[Card; NUM_PILES],
    legal_mask: [bool; NUM_ACTIONS],
) -> Observation {
    build_observation_inner(state, board, legal_mask, SentryOverride::None)
}

fn build_observation_inner(
    state: &FullGameState,
    board: &[Card; NUM_PILES],
    legal_mask: [bool; NUM_ACTIONS],
    sentry_mode: SentryOverride,
) -> Observation {
    let seat = state.active_seat;
    let opp = 1 - seat;
    let me = &state.players[seat];
    let op = &state.players[opp];

    let my_hand = count_on_board(&me.hand, board);
    let my_draw = count_on_board(&me.draw, board);
    let my_discard = count_on_board(&me.discard, board);
    let my_in_play = count_on_board(&me.in_play, board);
    let my_set_aside = count_on_board(&me.set_aside, board);

    let known_top = |offset: usize| -> Option<Card> {
        if me.known_top_count > offset && me.draw.len() > offset {
            Some(card_id_to_rl_card(me.draw[me.draw.len() - 1 - offset]))
        } else {
            None
        }
    };
    let my_known_0 = known_top(0);
    let my_known_1 = known_top(1);

    let opp_owned_map = state.player_owned_counts(opp);
    let mut opp_total_owned = [0u8; NUM_PILES];
    for (&cid, &cnt) in &opp_owned_map {
        if let Some(slot) = slot_of_card(board, card_id_to_rl_card(cid)) {
            opp_total_owned[slot] = cnt.min(u8::MAX as u16) as u8;
        }
    }
    let opp_in_play = count_on_board(&op.in_play, board);
    let opp_discard_top = op.discard_top().map(card_id_to_rl_card);
    let trash_counts = count_on_board(&state.trash, board);

    let pending = state.pending.last();
    let pending_revealed: [Option<Card>; 2] = match pending {
        Some(PendingStep::VassalPlay { card, .. }) => [Some(card_id_to_rl_card(*card)), None],
        Some(PendingStep::MoatReact { attack_card, .. }) => {
            [Some(card_id_to_rl_card(*attack_card)), None]
        }
        Some(PendingStep::BanditChooseTrash { revealed, .. }) => [
            Some(card_id_to_rl_card(revealed[0])),
            Some(card_id_to_rl_card(revealed[1])),
        ],
        Some(PendingStep::LibraryPrompt {
            seat: s,
            drawn_action,
        }) if *s == seat => [Some(card_id_to_rl_card(*drawn_action)), None],
        Some(PendingStep::SentryDecide {
            seat: s,
            remaining,
            ..
        }) if *s == seat => [
            remaining.first().map(|&c| card_id_to_rl_card(c)),
            remaining.get(1).map(|&c| card_id_to_rl_card(c)),
        ],
        Some(PendingStep::SentryOrder { seat: s, kept }) if *s == seat => [
            Some(card_id_to_rl_card(kept[0])),
            Some(card_id_to_rl_card(kept[1])),
        ],
        _ => [None, None],
    };

    let mut card_ids = [0u8; NUM_PILES];
    let mut pile_feats = [[0.0f32; PILE_FEAT_DIM]; NUM_PILES];
    for slot in 0..NUM_PILES {
        let card = board[slot];
        card_ids[slot] = card.id() as u8;
        let f = &mut pile_feats[slot];
        f[0..NUM_STATIC_CARD_FEATS].copy_from_slice(&card.static_features());

        let sup = state.supply_count(rl_card_to_card_id(card));
        let init_sup = card.initial_supply_2p() as f32;
        let o = NUM_STATIC_CARD_FEATS;
        f[o] = sup as f32 / init_sup;
        f[o + 1] = if sup == 0 { 1.0 } else { 0.0 };
        f[o + 2] = trash_counts[slot] as f32 / 10.0;

        f[o + 3] = my_hand[slot] as f32 / 5.0;
        f[o + 4] = my_draw[slot] as f32 / 10.0;
        f[o + 5] = my_discard[slot] as f32 / 10.0;
        f[o + 6] = my_in_play[slot] as f32 / 5.0;
        f[o + 7] = if my_known_0 == Some(card) { 1.0 } else { 0.0 };
        f[o + 8] = if my_known_1 == Some(card) { 1.0 } else { 0.0 };
        f[o + 9] = my_set_aside[slot] as f32 / 5.0;

        f[o + 10] = opp_total_owned[slot] as f32 / 10.0;
        f[o + 11] = opp_in_play[slot] as f32 / 5.0;
        f[o + 12] = if opp_discard_top == Some(card) { 1.0 } else { 0.0 };

        let rev_count = pending_revealed
            .iter()
            .filter(|&&c| c == Some(card))
            .count() as f32;
        f[o + 13] = rev_count / 2.0;
    }

    let mut g = [0.0f32; GLOBAL_FEAT_DIM];
    g[0] = 1.0; // active_turn_view
    g[1] = if state.turn_player == seat { 1.0 } else { 0.0 };
    g[2] = if pending.is_none() && state.phase == Phase::Action {
        1.0
    } else {
        0.0
    };
    g[3] = if pending.is_none() && state.phase == Phase::Buy {
        1.0
    } else {
        0.0
    };

    if let Some(step) = pending {
        let kind_idx = match step {
            PendingStep::ChapelTrash { .. } => 1,
            PendingStep::CellarDiscard { .. } => 2,
            PendingStep::HarbingerTopdeck { .. } => 3,
            PendingStep::VassalPlay { .. } => 4,
            PendingStep::PoacherDiscard { .. } => 5,
            PendingStep::GainFromSupply { .. } => 6,
            PendingStep::MoneylenderTrash { .. } => 7,
            PendingStep::RemodelTrash { .. } => 8,
            PendingStep::MineTrash { .. } => 9,
            PendingStep::ArtisanTopdeck { .. } => 10,
            PendingStep::ThroneRoomChoose { .. } => 11,
            PendingStep::LibraryPrompt { .. } => 12,
            PendingStep::SentryDecide { .. } => match sentry_mode {
                SentryOverride::Discard => 14,
                SentryOverride::Trash | SentryOverride::None => 13,
            },
            PendingStep::SentryOrder { .. } => 15,
            PendingStep::MoatReact { .. } => 16,
            PendingStep::MilitiaDiscard { .. } => 17,
            PendingStep::BureaucratTopdeck { .. } => 18,
            PendingStep::BanditChooseTrash { .. } => 19,
            PendingStep::ReplayAction { .. } | PendingStep::AttackTarget { .. } => 0,
        };
        if (1..=19).contains(&kind_idx) {
            g[4 + (kind_idx - 1)] = 1.0;
        }

        let picks_rem: usize = match step {
            PendingStep::ChapelTrash { remaining, .. } => *remaining as usize,
            PendingStep::CellarDiscard { discarded, .. } => *discarded as usize,
            PendingStep::PoacherDiscard { remaining, .. } => *remaining as usize,
            PendingStep::SentryDecide { remaining, .. } => remaining.len(),
            PendingStep::MilitiaDiscard { seat: s } => state.players[*s].hand.len().saturating_sub(3),
            PendingStep::ReplayAction { .. } | PendingStep::AttackTarget { .. } => 0,
            _ => 1,
        };
        g[23] = picks_rem as f32 / 4.0;

        if let PendingStep::GainFromSupply {
            max_cost,
            filter,
            destination,
            ..
        } = *step
        {
            g[24] = max_cost as f32 / 8.0;
            g[25] = if filter == SupplyFilter::TreasureOnly {
                1.0
            } else {
                0.0
            };
            g[26] = if destination == GainDestination::Hand {
                1.0
            } else {
                0.0
            };
        }
    }

    g[27] = state.actions as f32 / 5.0;
    g[28] = state.buys as f32 / 4.0;
    g[29] = state.coins as f32 / 12.0;
    g[30] = state.merchant_bonus as f32 / 3.0;
    g[31] = state.turn_number as f32 / 20.0;
    g[32] = if seat == 0 { 1.0 } else { 0.0 };
    g[33] = state.empty_supply_piles() as f32 / 3.0;
    g[34] = state.supply_count(CardId::Province) as f32 / 8.0;

    let my_vp = state.player_vp(seat) as f32;
    let opp_vp = state.player_vp(opp) as f32;
    g[35] = my_vp / 30.0;
    g[36] = opp_vp / 30.0;
    g[37] = (my_vp - opp_vp) / 20.0;

    g[38] = me.hand.len() as f32 / 10.0;
    g[39] = me.draw.len() as f32 / 20.0;
    g[40] = me.discard.len() as f32 / 20.0;
    g[41] = me.set_aside.len() as f32 / 5.0;
    g[42] = op.hand.len() as f32 / 10.0;
    g[43] = op.draw.len() as f32 / 20.0;
    g[44] = op.discard.len() as f32 / 20.0;

    Observation {
        seat,
        card_ids,
        pile_feats,
        global_feats: g,
        legal_mask,
    }
}

/// Chooses a guaranteed-legal `PlayerCommand` for `state.active_seat` using `model` (greedy EMA policy).
pub fn choose_rl_command(state: &FullGameState, model: &RlModel) -> Result<PlayerCommand, String> {
    let Some(prompt) = state.current_prompt() else {
        return Ok(PlayerCommand::Pass);
    };
    let board = canonical_board(state)?;

    match prompt {
        DecisionPrompt::ActionPhase { playable_actions } => {
            let mut mask = [false; NUM_ACTIONS];
            for &c in &playable_actions {
                if let Some(s) = slot_of_card(&board, card_id_to_rl_card(c)) {
                    mask[s] = true;
                }
            }
            mask[ACTION_PASS] = true;
            let obs = build_observation(state, &board, mask);
            let (action, _) = model.select_greedy(&obs);
            if action == ACTION_PASS {
                Ok(PlayerCommand::EndActions)
            } else {
                Ok(PlayerCommand::PlayAction {
                    card: rl_card_to_card_id(board[action]),
                })
            }
        }
        DecisionPrompt::BuyPhase {
            playable_treasures,
            buyable_supply,
        } => {
            // The RL agent was trained with auto-play Treasures on entering Buy phase.
            if !playable_treasures.is_empty() {
                return Ok(PlayerCommand::PlayAllTreasures);
            }
            let mut mask = [false; NUM_ACTIONS];
            for &c in &buyable_supply {
                if let Some(s) = slot_of_card(&board, card_id_to_rl_card(c)) {
                    mask[s] = true;
                }
            }
            mask[ACTION_PASS] = true;
            let obs = build_observation(state, &board, mask);
            let (action, _) = model.select_greedy(&obs);
            if action == ACTION_PASS {
                Ok(PlayerCommand::EndBuys)
            } else {
                Ok(PlayerCommand::BuyCard {
                    card: rl_card_to_card_id(board[action]),
                })
            }
        }
        DecisionPrompt::SelectFromHand {
            eligible_cards,
            can_pass,
            ..
        }
        | DecisionPrompt::SelectFromSupply {
            eligible_cards,
            can_pass,
            ..
        }
        | DecisionPrompt::SelectFromZone {
            eligible_cards,
            can_pass,
            ..
        } => {
            let mut mask = [false; NUM_ACTIONS];
            for &c in &eligible_cards {
                if let Some(s) = slot_of_card(&board, card_id_to_rl_card(c)) {
                    mask[s] = true;
                }
            }
            if can_pass {
                mask[ACTION_PASS] = true;
            }
            let obs = build_observation(state, &board, mask);
            let (action, _) = model.select_greedy(&obs);
            if action == ACTION_PASS && can_pass {
                Ok(PlayerCommand::Pass)
            } else if action < NUM_PILES && mask[action] {
                Ok(PlayerCommand::ChooseCard {
                    card: rl_card_to_card_id(board[action]),
                })
            } else if let Some(&fallback) = eligible_cards.first() {
                Ok(PlayerCommand::ChooseCard { card: fallback })
            } else {
                Ok(PlayerCommand::Pass)
            }
        }
        DecisionPrompt::ChooseOption { .. } => {
            let Some(step) = state.pending.last() else {
                return Ok(PlayerCommand::ChooseOption { index: 0 });
            };
            match step {
                PendingStep::VassalPlay { card, .. } => {
                    let mut mask = [false; NUM_ACTIONS];
                    if let Some(s) = slot_of_card(&board, card_id_to_rl_card(*card)) {
                        mask[s] = true;
                    }
                    mask[ACTION_PASS] = true;
                    let obs = build_observation(state, &board, mask);
                    let (action, _) = model.select_greedy(&obs);
                    Ok(PlayerCommand::ChooseOption {
                        index: if action == ACTION_PASS { 1 } else { 0 },
                    })
                }
                PendingStep::MoneylenderTrash { .. } => {
                    let mut mask = [false; NUM_ACTIONS];
                    if let Some(s) = slot_of_card(&board, Card::Copper) {
                        mask[s] = true;
                    }
                    mask[ACTION_PASS] = true;
                    let obs = build_observation(state, &board, mask);
                    let (action, _) = model.select_greedy(&obs);
                    Ok(PlayerCommand::ChooseOption {
                        index: if action == ACTION_PASS { 1 } else { 0 },
                    })
                }
                PendingStep::LibraryPrompt { drawn_action, .. } => {
                    let mut mask = [false; NUM_ACTIONS];
                    if let Some(s) = slot_of_card(&board, card_id_to_rl_card(*drawn_action)) {
                        mask[s] = true;
                    }
                    mask[ACTION_PASS] = true;
                    let obs = build_observation(state, &board, mask);
                    let (action, _) = model.select_greedy(&obs);
                    // RL convention: slot(drawn_action) = Keep (index 0), PASS = Set Aside (index 1).
                    Ok(PlayerCommand::ChooseOption {
                        index: if action == ACTION_PASS { 1 } else { 0 },
                    })
                }
                PendingStep::MoatReact { .. } => {
                    let mut mask = [false; NUM_ACTIONS];
                    if let Some(s) = slot_of_card(&board, Card::Moat) {
                        mask[s] = true;
                    }
                    mask[ACTION_PASS] = true;
                    let obs = build_observation(state, &board, mask);
                    let (action, _) = model.select_greedy(&obs);
                    Ok(PlayerCommand::ChooseOption {
                        index: if action == ACTION_PASS { 1 } else { 0 },
                    })
                }
                PendingStep::SentryDecide { remaining, .. } => {
                    let focus = card_id_to_rl_card(remaining[0]);
                    let focus_slot = slot_of_card(&board, focus)
                        .ok_or_else(|| format!("Sentry focus card {:?} not on board", focus))?;
                    let mut mask = [false; NUM_ACTIONS];
                    mask[focus_slot] = true;
                    mask[ACTION_PASS] = true;

                    // 1. Check SentryTrash: does the policy prefer trashing `focus` over stopping?
                    let trash_obs =
                        build_observation_inner(state, &board, mask, SentryOverride::Trash);
                    let (trash_logits, _) = model.forward(&trash_obs);
                    if trash_logits[focus_slot] > trash_logits[ACTION_PASS] {
                        return Ok(PlayerCommand::ChooseOption { index: 0 });
                    }

                    // 2. Check SentryDiscard: does the policy prefer discarding `focus` over keeping?
                    let disc_obs =
                        build_observation_inner(state, &board, mask, SentryOverride::Discard);
                    let (disc_logits, _) = model.forward(&disc_obs);
                    if disc_logits[focus_slot] > disc_logits[ACTION_PASS] {
                        return Ok(PlayerCommand::ChooseOption { index: 1 });
                    }

                    // 3. Otherwise Keep (topdeck).
                    Ok(PlayerCommand::ChooseOption { index: 2 })
                }
                PendingStep::SentryOrder { kept, .. } => {
                    let s0 = slot_of_card(&board, card_id_to_rl_card(kept[0])).unwrap_or(0);
                    let s1 = slot_of_card(&board, card_id_to_rl_card(kept[1])).unwrap_or(0);
                    let mut mask = [false; NUM_ACTIONS];
                    mask[s0] = true;
                    mask[s1] = true;
                    let obs = build_observation(state, &board, mask);
                    let (logits, _) = model.forward(&obs);
                    Ok(PlayerCommand::ChooseOption {
                        index: if logits[s0] >= logits[s1] { 0 } else { 1 },
                    })
                }
                _ => Ok(PlayerCommand::ChooseOption { index: 0 }),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::card::{ATTACK_ENGINE_BOARD, FULL_COVERAGE_BOARD};
    use crate::fullgame::bots::FullBotKind;
    use crate::fullgame::engine::random_kingdom;
    use crate::state::{GameState, DEFAULT_MAX_TURNS_PER_PLAYER};
    use std::path::Path;

    #[test]
    fn card_mapping_roundtrips_all_33_cards() {
        for cid in CardId::ALL {
            let c = card_id_to_rl_card(cid);
            assert_eq!(rl_card_to_card_id(c), cid);
        }
    }

    #[test]
    fn initial_buy_phase_observation_matches_rl_engine_exactly() {
        for board in [ATTACK_ENGINE_BOARD, FULL_COVERAGE_BOARD] {
            let mut rl_state = GameState::new_with_board(board, 777, DEFAULT_MAX_TURNS_PER_PLAYER);
            let kingdom: Vec<CardId> = board[NUM_BASIC_PILES..]
                .iter()
                .map(|&c| rl_card_to_card_id(c))
                .collect();
            let mut fg_state = FullGameState::new(2, kingdom, 777).expect("new fullgame");

            // Advance FullGameState through PlayAllTreasures to match RL auto-play Buy phase
            while let Some(DecisionPrompt::BuyPhase {
                playable_treasures, ..
            }) = fg_state.current_prompt()
            {
                if playable_treasures.is_empty() {
                    break;
                }
                fg_state
                    .submit(fg_state.active_seat, PlayerCommand::PlayAllTreasures)
                    .unwrap();
            }

            // Force identical hands/draws to isolate observation feature parity (RNG streams differ between engines)
            for seat in 0..2 {
                fg_state.players[seat].hand = rl_state.players[seat]
                    .hand
                    .iter()
                    .map(|&c| rl_card_to_card_id(c))
                    .collect();
                fg_state.players[seat].draw = rl_state.players[seat]
                    .draw
                    .iter()
                    .map(|&c| rl_card_to_card_id(c))
                    .collect();
                fg_state.players[seat].discard = rl_state.players[seat]
                    .discard
                    .iter()
                    .map(|&c| rl_card_to_card_id(c))
                    .collect();
                fg_state.players[seat].in_play = rl_state.players[seat]
                    .in_play
                    .iter()
                    .map(|&c| rl_card_to_card_id(c))
                    .collect();
            }
            fg_state.coins = rl_state.coins;
            fg_state.actions = rl_state.actions;
            fg_state.buys = rl_state.buys;

            let expected = Observation::from_state(&rl_state, rl_state.active_seat);
            let fg_board = canonical_board(&fg_state).unwrap();
            let actual = build_observation(&fg_state, &fg_board, expected.legal_mask);

            // Reorder expected to match canonical_board slot order (board may be unsorted on presets)
            for s in 0..NUM_PILES {
                let c_id = actual.card_ids[s];
                let exp_slot = expected.card_ids.iter().position(|&id| id == c_id).unwrap();
                assert_eq!(actual.pile_feats[s], expected.pile_feats[exp_slot]);
            }
            assert_eq!(actual.global_feats, expected.global_feats);

            // Ensure RL state isn't mutated accidentally
            let _ = &mut rl_state;
        }
    }

    #[test]
    fn rl_bot_plays_20_fullgame_matches_legally_and_beats_tactical() {
        let path = Path::new("runs/gb10_base2e_3m_20m_seed2/rl_bot_20m.bin");
        if !path.exists() {
            return;
        }
        let model = RlModel::load(path).expect("load 20M weights");
        let mut wins = 0usize;
        let mut total = 0usize;
        let mut decisions = 0usize;

        // In debug builds run 1 fast game up to 8 RL decisions to keep `cargo test` snappy;
        // in release builds play 10 full seat-swapped pairs (20 games) to completion.
        let num_pairs: u64 = if cfg!(debug_assertions) { 1 } else { 10 };
        let max_steps: usize = if cfg!(debug_assertions) { 24 } else { 4000 };
        for pair in 0..num_pairs {
            let kingdom = if pair == 0 {
                FULL_COVERAGE_BOARD[7..]
                    .iter()
                    .map(|&c| rl_card_to_card_id(c))
                    .collect()
            } else if pair == 1 {
                ATTACK_ENGINE_BOARD[7..]
                    .iter()
                    .map(|&c| rl_card_to_card_id(c))
                    .collect()
            } else {
                random_kingdom(9000 + pair)
            };

            let seats_to_test: &[usize] = if cfg!(debug_assertions) { &[0] } else { &[0, 1] };
            for &rl_seat in seats_to_test {
                let mut state = FullGameState::new(2, kingdom.clone(), 5000 + pair).unwrap();
                let mut steps = 0usize;
                while !state.is_over() && steps < max_steps {
                    let seat = state.active_seat;
                    let cmd = if seat == rl_seat {
                        decisions += 1;
                        choose_rl_command(&state, &model).expect("RL command")
                    } else {
                        FullBotKind::Tactical.choose_command(&state)
                    };
                    state
                        .submit(seat, cmd)
                        .expect("RL bot must always emit a legal FullGameState command");
                    steps += 1;
                }
                if !cfg!(debug_assertions) {
                    assert!(state.is_over(), "Game must finish within step cap");
                    let outcome = state.outcome.as_ref().unwrap();
                    assert!(!outcome.truncated, "Game should not truncate");
                    if outcome.winners.contains(&rl_seat) {
                        wins += 1;
                    }
                    total += 1;
                }
            }
        }
        if !cfg!(debug_assertions) {
            eprintln!(
                "FullGameState 20M RL Bot vs Tactical ({} games, {} RL decisions): {}/{} wins",
                total, decisions, wins, total
            );
            assert!(
                wins >= 12,
                "20M RL bot should strongly beat Tactical (got {}/{})",
                wins,
                total
            );
        } else {
            assert!(decisions > 0);
        }
    }
}
