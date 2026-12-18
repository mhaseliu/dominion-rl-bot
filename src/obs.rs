use crate::card::{Card, NUM_ACTIONS, NUM_PILES, NUM_STATIC_CARD_FEATS};
use crate::state::{
    GainDestination, GainFilter, GameState, PendingEffect, Phase, PlayerState, NUM_PENDING_KINDS,
};

/// Static features (23) + dynamic observable/inferable features (14) = 37 floats per pile token.
pub const PILE_FEAT_DIM: usize = NUM_STATIC_CARD_FEATS + 14;

/// Global token feature count (45 floats):
/// - 0: active_turn_view
/// - 1: is_my_turn (`state.turn_player == seat`)
/// - 2: phase == Action (no pending)
/// - 3: phase == Buy (no pending)
/// - 4..23: pending effect kind one-hot (`NUM_PENDING_KINDS = 19`)
/// - 23: picks_remaining / 4.0
/// - 24: gain max_cost / 8.0
/// - 25: gain treasure_only flag
/// - 26: gain to_hand flag
/// - 27..31: actions/5, buys/4, coins/12, merchant_bonus/3
/// - 31..35: turn_number/20, seat==0, empty_supply_piles/3, provinces_left/8
/// - 35..38: my_vp/30, opp_vp/30, vp_diff/20
/// - 38..42: my hand/10, draw/20, discard/20, set_aside/5
/// - 42..45: opp hand/10, draw/20, discard/20
pub const GLOBAL_FEAT_DIM: usize = 45;
pub const GLOBAL_ACTIVE_VIEW_IDX: usize = 0;
pub const GLOBAL_IS_MY_TURN_IDX: usize = 1;
pub const GLOBAL_COINS_IDX: usize = 29;
pub const GLOBAL_TURN_IDX: usize = 31;
pub const GLOBAL_SEAT0_IDX: usize = 32;
pub const GLOBAL_PROV_IDX: usize = 34;
pub const GLOBAL_VP_DIFF_IDX: usize = 37;

/// Strictly legal observation for `seat`.
/// Guarantees zero leakage of opponent's private hand, draw pile, private deck order,
/// private set-aside/Sentry/Library cards, or cards beneath opponent's top discard card.
#[derive(Debug, Clone, PartialEq)]
pub struct Observation {
    pub seat: usize,
    /// Global catalog `Card::id()` for each active board slot `0..NUM_PILES`.
    pub card_ids: [u8; NUM_PILES],
    pub pile_feats: [[f32; PILE_FEAT_DIM]; NUM_PILES],
    pub global_feats: [f32; GLOBAL_FEAT_DIM],
    pub legal_mask: [bool; NUM_ACTIONS],
}

impl Observation {
    pub fn from_state(state: &GameState, seat: usize) -> Self {
        let opp = 1 - seat;
        let me = &state.players[seat];
        let op = &state.players[opp];
        let board = &state.board;

        let my_hand = PlayerState::count_on_board(&me.hand, board);
        let my_draw = PlayerState::count_on_board(&me.draw, board);
        let my_discard = PlayerState::count_on_board(&me.discard, board);
        let my_in_play = PlayerState::count_on_board(&me.in_play, board);
        let my_set_aside = PlayerState::count_on_board(&me.set_aside, board);
        let my_known_0 = me.known_top_card(0);
        let my_known_1 = me.known_top_card(1);

        // Opponent observable/inferable counts ONLY (includes set_aside & pending held cards
        // so private Sentry/Library effects never leak through a dip in opp_total_owned).
        let opp_total_owned = state.total_owned_on_board(opp);
        let opp_in_play = PlayerState::count_on_board(&op.in_play, board);
        let opp_discard_top = op.discard_top();

        let trash_counts = state.trash_counts_on_board();
        let pending = state.pending.last().copied();
        let pending_revealed = pending
            .map(|e| e.revealed_cards_for(seat))
            .unwrap_or([None, None]);

        let mut card_ids = [0u8; NUM_PILES];
        let mut pile_feats = [[0.0f32; PILE_FEAT_DIM]; NUM_PILES];

        for slot in 0..NUM_PILES {
            let card = board[slot];
            card_ids[slot] = card.id() as u8;
            let f = &mut pile_feats[slot];
            let sf = card.static_features();
            f[0..NUM_STATIC_CARD_FEATS].copy_from_slice(&sf);

            let init_sup = card.initial_supply_2p() as f32;
            let o = NUM_STATIC_CARD_FEATS;
            f[o] = state.supply[slot] as f32 / init_sup;
            f[o + 1] = if state.supply[slot] == 0 { 1.0 } else { 0.0 };
            f[o + 2] = trash_counts[slot] as f32 / 10.0;

            // Self (observing seat) private recall
            f[o + 3] = my_hand[slot] as f32 / 5.0;
            f[o + 4] = my_draw[slot] as f32 / 10.0;
            f[o + 5] = my_discard[slot] as f32 / 10.0;
            f[o + 6] = my_in_play[slot] as f32 / 5.0;
            f[o + 7] = if my_known_0 == Some(card) { 1.0 } else { 0.0 };
            f[o + 8] = if my_known_1 == Some(card) { 1.0 } else { 0.0 };
            f[o + 9] = my_set_aside[slot] as f32 / 5.0;

            // Opponent public/inferable state only
            f[o + 10] = opp_total_owned[slot] as f32 / 10.0;
            f[o + 11] = opp_in_play[slot] as f32 / 5.0;
            f[o + 12] = if opp_discard_top == Some(card) {
                1.0
            } else {
                0.0
            };

            // Pending decision revealed/target card count (0.0, 0.5, or 1.0 for 2 identical cards).
            let rev_count = pending_revealed
                .iter()
                .filter(|&&c| c == Some(card))
                .count() as f32;
            f[o + 13] = rev_count / 2.0;
        }

        let mut g = [0.0f32; GLOBAL_FEAT_DIM];
        let is_my_decision = !state.is_over() && state.active_seat == seat;
        let is_trunc_next_seat =
            matches!(state.outcome, Some(crate::state::GameOutcome::Truncated { .. }))
                && state.active_seat == seat;
        let active_turn_view = is_my_decision || is_trunc_next_seat;

        g[0] = if active_turn_view { 1.0 } else { 0.0 };
        g[1] = if state.turn_player == seat { 1.0 } else { 0.0 };

        if active_turn_view {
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

            if let Some(eff) = pending {
                let k = eff.kind_index();
                if (1..=NUM_PENDING_KINDS).contains(&k) {
                    g[4 + (k - 1)] = 1.0; // g[4..23]
                }
                g[23] = eff.picks_remaining(state) as f32 / 4.0;
                if let PendingEffect::GainCard {
                    max_cost,
                    filter,
                    dest,
                    ..
                } = eff
                {
                    g[24] = max_cost as f32 / 8.0;
                    g[25] = if filter == GainFilter::TreasureOnly {
                        1.0
                    } else {
                        0.0
                    };
                    g[26] = if dest == GainDestination::Hand {
                        1.0
                    } else {
                        0.0
                    };
                }
            }

            g[27] = state.actions as f32 / 5.0;
            g[28] = state.buys as f32 / 4.0;
            g[GLOBAL_COINS_IDX] = state.coins as f32 / 12.0;
            g[30] = state.merchant_bonus as f32 / 3.0;
        }

        g[31] = state.turn_number as f32 / 20.0;
        g[32] = if seat == 0 { 1.0 } else { 0.0 };
        g[33] = state.empty_supply_piles() as f32 / 3.0;
        g[34] = state.supply_of(Card::Province) as f32 / 8.0;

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

        let legal_mask = if is_my_decision {
            state.legal_action_mask()
        } else {
            [false; NUM_ACTIONS]
        };

        Observation {
            seat,
            card_ids,
            pile_feats,
            global_feats: g,
            legal_mask,
        }
    }
}
