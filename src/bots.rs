use rand_chacha::rand_core::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::card::{Card, ACTION_PASS, NUM_ACTIONS, NUM_CARD_TYPES, NUM_PILES};
use crate::state::{GameState, PendingEffect, Phase};

pub trait Bot: Send + Sync {
    fn name(&self) -> &'static str;
    fn choose_action(&self, state: &GameState) -> usize;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BotKind {
    BigMoney,
    BigMoneySmithy,
    BigMoneyBest,
    Engine,
    GardensRush,
}

impl BotKind {
    pub fn from_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "big_money" | "bm" | "bigmoney" => Some(BotKind::BigMoney),
            "big_money_smithy" | "bms" | "bm_smithy" | "bigmoneysmithy" => {
                Some(BotKind::BigMoneySmithy)
            }
            "big_money_best" | "bm_best" | "bmbest" | "bigmoneybest" => Some(BotKind::BigMoneyBest),
            "engine" | "cvs" | "chapel_engine" => Some(BotKind::Engine),
            "gardens_rush" | "gardens" | "workshop_gardens" | "wg" => Some(BotKind::GardensRush),
            _ => None,
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            BotKind::BigMoney => "big_money",
            BotKind::BigMoneySmithy => "big_money_smithy",
            BotKind::BigMoneyBest => "big_money_best",
            BotKind::Engine => "engine",
            BotKind::GardensRush => "gardens_rush",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            BotKind::BigMoney => "Big Money",
            BotKind::BigMoneySmithy => "Big Money + Smithy",
            BotKind::BigMoneyBest => "Big Money + Best Action",
            BotKind::Engine => "Chapel-Festival-Smithy Engine",
            BotKind::GardensRush => "Workshop-Gardens Rush",
        }
    }

    pub fn choose_action(self, state: &GameState) -> usize {
        match self {
            BotKind::BigMoney => BigMoneyBot.choose_action(state),
            BotKind::BigMoneySmithy => BigMoneySmithyBot.choose_action(state),
            BotKind::BigMoneyBest => BigMoneyBestBot.choose_action(state),
            BotKind::Engine => EngineBot.choose_action(state),
            BotKind::GardensRush => GardensRushBot.choose_action(state),
        }
    }
}

#[inline]
fn legal_slot(state: &GameState, mask: &[bool; NUM_ACTIONS], card: Card) -> Option<usize> {
    let slot = state.slot_of(card)?;
    if mask[slot] {
        Some(slot)
    } else {
        None
    }
}

/// Pure Big Money: buys Province / endgame Duchy+Estate / Gold / Silver.
#[derive(Debug, Clone, Copy, Default)]
pub struct BigMoneyBot;

impl Bot for BigMoneyBot {
    fn name(&self) -> &'static str {
        "Big Money"
    }

    fn choose_action(&self, state: &GameState) -> usize {
        let mask = state.legal_action_mask();
        if !state.pending.is_empty() || state.phase == Phase::Action {
            return first_safe_fallback(state, &mask);
        }

        let prov = state.supply_of(Card::Province);
        let coins = state.coins;

        if coins >= 8 {
            if let Some(a) = legal_slot(state, &mask, Card::Province) {
                return a;
            }
        }
        if prov <= 4 && coins >= 5 {
            if let Some(a) = legal_slot(state, &mask, Card::Duchy) {
                return a;
            }
        }
        if prov <= 2 && coins >= 2 {
            if let Some(a) = legal_slot(state, &mask, Card::Estate) {
                return a;
            }
        }
        if coins >= 6 {
            if let Some(a) = legal_slot(state, &mask, Card::Gold) {
                return a;
            }
        }
        if coins >= 3 {
            if let Some(a) = legal_slot(state, &mask, Card::Silver) {
                return a;
            }
        }
        ACTION_PASS
    }
}

/// Big Money + Smithy: buys 1-2 Smithies alongside Gold/Silver/Provinces and always plays Smithy.
#[derive(Debug, Clone, Copy, Default)]
pub struct BigMoneySmithyBot;

impl Bot for BigMoneySmithyBot {
    fn name(&self) -> &'static str {
        "Big Money + Smithy"
    }

    fn choose_action(&self, state: &GameState) -> usize {
        let mask = state.legal_action_mask();
        if !state.pending.is_empty() {
            return first_safe_fallback(state, &mask);
        }

        if state.phase == Phase::Action {
            if let Some(a) = legal_slot(state, &mask, Card::Smithy) {
                return a;
            }
            return ACTION_PASS;
        }

        let seat = state.active_seat;
        let owned = state.players[seat].total_owned_by_card();
        let total_cards = state.players[seat].total_cards();
        let smithies = owned[Card::Smithy.id()];
        let prov = state.supply_of(Card::Province);
        let coins = state.coins;

        if coins >= 8 {
            if let Some(a) = legal_slot(state, &mask, Card::Province) {
                return a;
            }
        }
        if prov <= 5 && coins >= 5 {
            if let Some(a) = legal_slot(state, &mask, Card::Duchy) {
                return a;
            }
        }
        if prov <= 2 && coins >= 2 {
            if let Some(a) = legal_slot(state, &mask, Card::Estate) {
                return a;
            }
        }
        if coins >= 6 {
            if let Some(a) = legal_slot(state, &mask, Card::Gold) {
                return a;
            }
        }
        let target_smithies = if total_cards >= 16 { 2 } else { 1 };
        if smithies < target_smithies && coins >= 4 {
            if let Some(a) = legal_slot(state, &mask, Card::Smithy) {
                return a;
            }
        }
        if coins >= 3 {
            if let Some(a) = legal_slot(state, &mask, Card::Silver) {
                return a;
            }
        }
        ACTION_PASS
    }
}

/// Scripted Chapel-Festival-Smithy engine bot (Kingdom #1 calibration engine).
#[derive(Debug, Clone, Copy, Default)]
pub struct EngineBot;

impl EngineBot {
    fn non_copper_coin(owned: &[u8; NUM_CARD_TYPES]) -> u16 {
        2 * owned[Card::Silver.id()] as u16
            + 3 * owned[Card::Gold.id()] as u16
            + 2 * owned[Card::Festival.id()] as u16
            + owned[Card::Market.id()] as u16
            + owned[Card::Poacher.id()] as u16
    }

    fn deck_coin_power(owned: &[u8; NUM_CARD_TYPES]) -> u16 {
        owned[Card::Copper.id()] as u16 + Self::non_copper_coin(owned)
    }

    fn current_turn_coin_potential(state: &GameState, seat: usize) -> u16 {
        let mut c = state.coins;
        let mut saw_silver = state.silver_played_this_turn;
        for &card in &state.players[seat].hand {
            c += card.treasure_value();
            if card == Card::Silver && !saw_silver {
                saw_silver = true;
                c += state.merchant_bonus;
            }
        }
        c
    }

    fn min_copper_trash_floor(owned: &[u8; NUM_CARD_TYPES]) -> u16 {
        if Self::non_copper_coin(owned) >= 6 {
            0
        } else {
            6
        }
    }

    fn should_trash_card(state: &GameState, seat: usize, card: Card) -> bool {
        let owned = state.players[seat].total_owned_by_card();
        let prov = state.supply_of(Card::Province);
        let deck_coin = Self::deck_coin_power(&owned);
        let floor = Self::min_copper_trash_floor(&owned);

        match card {
            Card::Curse => true,
            Card::Estate => prov > 4,
            Card::Copper => {
                if deck_coin <= floor {
                    return false;
                }
                if prov <= 5 && owned[Card::Copper.id()] <= 2 {
                    return false;
                }
                if state.actions == 0 {
                    let cur = Self::current_turn_coin_potential(state, seat);
                    if (cur == 16 && state.buys >= 2) || (cur == 8 && prov <= 6) {
                        return false;
                    }
                }
                true
            }
            _ => false,
        }
    }

    fn count_trashable_in_hand(state: &GameState, seat: usize) -> usize {
        let hand = &state.players[seat].hand;
        let owned = state.players[seat].total_owned_by_card();
        let prov = state.supply_of(Card::Province);
        let mut rem_coin = Self::deck_coin_power(&owned);
        let floor = Self::min_copper_trash_floor(&owned);
        let coppers = owned[Card::Copper.id()];
        let mut count = 0;
        for &c in hand {
            match c {
                Card::Curse => count += 1,
                Card::Estate if prov > 4 => count += 1,
                Card::Copper if rem_coin > floor && !(prov <= 5 && coppers <= 2) => {
                    rem_coin -= 1;
                    count += 1;
                }
                _ => {}
            }
        }
        count
    }
}

impl Bot for EngineBot {
    fn name(&self) -> &'static str {
        "Chapel-Festival-Smithy Engine"
    }

    fn choose_action(&self, state: &GameState) -> usize {
        let seat = state.active_seat;
        let mask = state.legal_action_mask();

        // 1. Resolve pending effects
        if let Some(&effect) = state.pending.last() {
            match effect {
                PendingEffect::ChapelTrash { .. } => {
                    for &c in &[Card::Curse, Card::Estate, Card::Copper] {
                        if let Some(a) = legal_slot(state, &mask, c) {
                            if Self::should_trash_card(state, seat, c) {
                                return a;
                            }
                        }
                    }
                    return ACTION_PASS;
                }
                PendingEffect::CellarDiscard { .. } => {
                    for &c in &[
                        Card::Curse,
                        Card::Province,
                        Card::Duchy,
                        Card::Gardens,
                        Card::Estate,
                    ] {
                        if let Some(a) = legal_slot(state, &mask, c) {
                            return a;
                        }
                    }
                    return ACTION_PASS;
                }
                PendingEffect::HarbingerTopdeck { .. } => {
                    for &c in &[
                        Card::Festival,
                        Card::Village,
                        Card::Smithy,
                        Card::Market,
                        Card::Gold,
                        Card::Chapel,
                        Card::Silver,
                    ] {
                        if let Some(a) = legal_slot(state, &mask, c) {
                            return a;
                        }
                    }
                    return ACTION_PASS;
                }
                PendingEffect::VassalPlay { card, .. } => {
                    if let Some(a) = legal_slot(state, &mask, card) {
                        if card != Card::Chapel || Self::count_trashable_in_hand(state, seat) > 0 {
                            return a;
                        }
                    }
                    return ACTION_PASS;
                }
                PendingEffect::PoacherDiscard { .. } => {
                    for &c in &[
                        Card::Curse,
                        Card::Province,
                        Card::Duchy,
                        Card::Gardens,
                        Card::Estate,
                        Card::Copper,
                        Card::Chapel,
                        Card::Cellar,
                        Card::Silver,
                        Card::Village,
                        Card::Poacher,
                        Card::Market,
                        Card::Smithy,
                        Card::Festival,
                        Card::Gold,
                    ] {
                        if let Some(a) = legal_slot(state, &mask, c) {
                            return a;
                        }
                    }
                    return first_safe_fallback(state, &mask);
                }
                PendingEffect::GainCard { .. } => {
                    for &c in &[
                        Card::Smithy,
                        Card::Poacher,
                        Card::Village,
                        Card::Silver,
                        Card::Estate,
                    ] {
                        if let Some(a) = legal_slot(state, &mask, c) {
                            return a;
                        }
                    }
                    return first_safe_fallback(state, &mask);
                }
                _ => return first_safe_fallback(state, &mask),
            }
        }

        // 2. Action phase
        if state.phase == Phase::Action {
            for &c in &[
                Card::Festival,
                Card::Village,
                Card::Market,
                Card::Merchant,
                Card::Harbinger,
            ] {
                if let Some(a) = legal_slot(state, &mask, c) {
                    return a;
                }
            }
            if state.empty_supply_piles() == 0 {
                if let Some(a) = legal_slot(state, &mask, Card::Poacher) {
                    return a;
                }
            }
            if let Some(a) = legal_slot(state, &mask, Card::Cellar) {
                let prov = state.supply_of(Card::Province);
                let has_chapel = state.players[seat].hand.contains(&Card::Chapel);
                let dead_vp = state.players[seat]
                    .hand
                    .iter()
                    .filter(|&&c| {
                        matches!(c, Card::Province | Card::Duchy | Card::Gardens | Card::Curse)
                            || (c == Card::Estate && (prov <= 4 || !has_chapel))
                    })
                    .count();
                if dead_vp >= 1 {
                    return a;
                }
            }
            if let Some(a) = legal_slot(state, &mask, Card::Poacher) {
                return a;
            }

            let trashable = Self::count_trashable_in_hand(state, seat);
            let draw_available =
                state.players[seat].draw.len() + state.players[seat].discard.len();

            if state.actions >= 2 && draw_available > 0 {
                if let Some(a) = legal_slot(state, &mask, Card::Smithy) {
                    return a;
                }
            }
            if trashable >= 2 && state.turns_taken[seat] <= 10 {
                if let Some(a) = legal_slot(state, &mask, Card::Chapel) {
                    return a;
                }
            }
            if draw_available > 0 {
                if let Some(a) = legal_slot(state, &mask, Card::Smithy) {
                    return a;
                }
            }
            if trashable >= 1 {
                if let Some(a) = legal_slot(state, &mask, Card::Chapel) {
                    return a;
                }
            }
            for &c in &[Card::Vassal, Card::Workshop, Card::Cellar] {
                if let Some(a) = legal_slot(state, &mask, c) {
                    return a;
                }
            }
            return ACTION_PASS;
        }

        // 3. Buy phase
        let opp = 1 - seat;
        let owned = state.players[seat].total_owned_by_card();
        let total_cards = state.players[seat].total_cards() as i32;
        let chapels = owned[Card::Chapel.id()];
        let villages = owned[Card::Village.id()];
        let smithies = owned[Card::Smithy.id()];
        let festivals = owned[Card::Festival.id()];
        let markets = owned[Card::Market.id()];
        let poachers = owned[Card::Poacher.id()];
        let silvers = owned[Card::Silver.id()];
        let golds = owned[Card::Gold.id()];
        let tc = Self::deck_coin_power(&owned);
        let action_villages = (festivals + villages) as i32;

        let prov = state.supply_of(Card::Province);
        let coins = state.coins;
        let buys = state.buys;
        let my_vp = state.players[seat].vp();
        let opp_vp = state.players[opp].vp();

        // 3a. Opening (Turns 1-2)
        if state.turns_taken[seat] < 2 {
            if chapels == 0 {
                if coins >= 5 {
                    if let Some(a) = legal_slot(state, &mask, Card::Festival) {
                        return a;
                    }
                }
                if coins == 4 && state.turns_taken[seat] == 0 {
                    if let Some(a) = legal_slot(state, &mask, Card::Poacher) {
                        return a;
                    }
                }
                if coins >= 2 {
                    if let Some(a) = legal_slot(state, &mask, Card::Chapel) {
                        return a;
                    }
                }
            } else {
                if coins >= 5 {
                    if let Some(a) = legal_slot(state, &mask, Card::Festival) {
                        return a;
                    }
                }
                if coins >= 4 {
                    if let Some(a) = legal_slot(state, &mask, Card::Poacher) {
                        return a;
                    }
                }
                if coins >= 3 {
                    if let Some(a) = legal_slot(state, &mask, Card::Silver) {
                        return a;
                    }
                }
                return ACTION_PASS;
            }
        }
        if chapels == 0 && coins >= 2 && coins <= 4 {
            if let Some(a) = legal_slot(state, &mask, Card::Chapel) {
                return a;
            }
        }

        // 3b. Province pile already empty
        if prov == 0 {
            if coins >= 5 {
                if let Some(a) = legal_slot(state, &mask, Card::Duchy) {
                    return a;
                }
            }
            if coins >= 2 {
                if let Some(a) = legal_slot(state, &mask, Card::Estate) {
                    return a;
                }
            }
            return ACTION_PASS;
        }

        // 3c. Exact Province-emptying sweep check
        if coins >= 8 {
            if let Some(prov_slot) = legal_slot(state, &mask, Card::Province) {
                let max_p = ((coins / 8) as u8).min(buys as u8).min(prov);
                if max_p == prov {
                    let rc = coins - 8 * max_p as u16;
                    let rb = buys - max_p as u16;
                    let ed = if rb > 0 {
                        ((rc / 5) as u8)
                            .min(rb as u8)
                            .min(state.supply_of(Card::Duchy))
                    } else {
                        0
                    };
                    let ee = if rb > ed as u16 {
                        (((rc - 5 * ed as u16) / 2) as u8)
                            .min((rb - ed as u16) as u8)
                            .min(state.supply_of(Card::Estate))
                    } else {
                        0
                    };
                    let fvp = my_vp + 6 * max_p as i32 + 3 * ed as i32 + ee as i32;
                    if fvp > opp_vp || (fvp == opp_vp && seat == 1) {
                        return prov_slot;
                    }
                    if prov == 1 && coins >= 5 {
                        if let Some(a) = legal_slot(state, &mask, Card::Duchy) {
                            return a;
                        }
                    }
                }
            }
        }

        // 3d. Province greening
        if coins >= 8 {
            if let Some(prov_slot) = legal_slot(state, &mask, Card::Province) {
                if prov >= 2 {
                    let take = (buys >= 2 && coins >= 16)
                        || (buys >= 2 && coins >= 12 && (tc >= 14 || prov <= 5))
                        || (buys >= 2 && coins < 12 && (tc >= 16 || prov <= 4))
                        || (buys == 1 && (tc >= 16 || prov <= 5));
                    if take {
                        return prov_slot;
                    }
                } else if prov == 1 {
                    if state.supply_of(Card::Duchy) > 0 && coins >= 5 {
                        if let Some(a) = legal_slot(state, &mask, Card::Duchy) {
                            return a;
                        }
                    }
                    if state.supply_of(Card::Duchy) == 0 {
                        return prov_slot;
                    }
                }
            }
        }

        // 3e. Endgame Duchy / Estate
        if prov <= 3 && coins >= 5 && coins < 8 {
            if let Some(a) = legal_slot(state, &mask, Card::Duchy) {
                return a;
            }
        }
        if prov <= 1 && coins >= 2 && coins < 5 {
            if let Some(a) = legal_slot(state, &mask, Card::Estate) {
                return a;
            }
        }

        // 3f. Engine ratios
        let draw_cap = 5 + 3 * smithies as i32 + villages as i32 + markets as i32 + poachers as i32;
        let need_draw =
            smithies < 3 && (draw_cap < total_cards + 3 || (smithies == 0 && total_cards >= 6));
        let need_actions = smithies >= 1 && action_villages < smithies as i32 + 1;
        let want_festival = festivals < 6 && (festivals < 2 || need_actions || tc < 16);

        // 3g. Multi-buy planner
        if buys >= 2 {
            if coins >= 12 {
                if want_festival {
                    if let Some(a) = legal_slot(state, &mask, Card::Festival) {
                        return a;
                    }
                }
                if golds < 4 {
                    if let Some(a) = legal_slot(state, &mask, Card::Gold) {
                        return a;
                    }
                }
            }
            if coins == 11 {
                if golds < 4 {
                    if let Some(a) = legal_slot(state, &mask, Card::Gold) {
                        return a;
                    }
                }
                if want_festival {
                    if let Some(a) = legal_slot(state, &mask, Card::Festival) {
                        return a;
                    }
                }
            }
            if coins == 10 {
                if need_draw && (action_villages >= smithies as i32 || smithies == 0) && golds < 4 {
                    if let Some(a) = legal_slot(state, &mask, Card::Gold) {
                        return a;
                    }
                }
                if want_festival {
                    if let Some(a) = legal_slot(state, &mask, Card::Festival) {
                        return a;
                    }
                }
                if golds < 4 {
                    if let Some(a) = legal_slot(state, &mask, Card::Gold) {
                        return a;
                    }
                }
            }
            if coins == 9 {
                if need_draw && want_festival {
                    if let Some(a) = legal_slot(state, &mask, Card::Festival) {
                        return a;
                    }
                }
                if golds < 4 {
                    if let Some(a) = legal_slot(state, &mask, Card::Gold) {
                        return a;
                    }
                }
                if want_festival {
                    if let Some(a) = legal_slot(state, &mask, Card::Festival) {
                        return a;
                    }
                }
            }
            if coins == 8 {
                if need_draw && action_villages >= smithies as i32 + 1 && smithies < 3 {
                    if let Some(a) = legal_slot(state, &mask, Card::Smithy) {
                        return a;
                    }
                }
                if want_festival {
                    if let Some(a) = legal_slot(state, &mask, Card::Festival) {
                        return a;
                    }
                }
                if golds < 4 {
                    if let Some(a) = legal_slot(state, &mask, Card::Gold) {
                        return a;
                    }
                }
            }
            if coins == 7 {
                if need_draw && (action_villages >= smithies as i32 || smithies == 0) {
                    if let Some(a) = legal_slot(state, &mask, Card::Smithy) {
                        return a;
                    }
                }
            }
        }

        // 3h. Single-buy priorities
        if coins >= 5 && festivals == 0 {
            if let Some(a) = legal_slot(state, &mask, Card::Festival) {
                return a;
            }
        }
        if coins >= 6 && smithies == 0 && total_cards >= 7 {
            if let Some(a) = legal_slot(state, &mask, Card::Smithy) {
                return a;
            }
        }
        if coins >= 6 && golds < 4 && (tc < 18 || festivals >= 2) {
            if let Some(a) = legal_slot(state, &mask, Card::Gold) {
                return a;
            }
        }
        if coins >= 5 && smithies == 0 && festivals >= 1 {
            if let Some(a) = legal_slot(state, &mask, Card::Smithy) {
                return a;
            }
        }
        if coins >= 5 && want_festival {
            if let Some(a) = legal_slot(state, &mask, Card::Festival) {
                return a;
            }
        }
        if coins >= 4 && need_draw && (smithies == 0 || action_villages >= smithies as i32) {
            if let Some(a) = legal_slot(state, &mask, Card::Smithy) {
                return a;
            }
        }
        if coins >= 4 && poachers < 3 && state.empty_supply_piles() == 0 {
            if let Some(a) = legal_slot(state, &mask, Card::Poacher) {
                return a;
            }
        }
        if coins >= 3 && need_actions && villages < 3 {
            if let Some(a) = legal_slot(state, &mask, Card::Village) {
                return a;
            }
        }
        if coins >= 3 && tc < 14 && silvers < 4 {
            if let Some(a) = legal_slot(state, &mask, Card::Silver) {
                return a;
            }
        }
        if coins >= 3 && villages < 3 && smithies >= 2 {
            if let Some(a) = legal_slot(state, &mask, Card::Village) {
                return a;
            }
        }
        if coins >= 5 && prov <= 5 {
            if let Some(a) = legal_slot(state, &mask, Card::Duchy) {
                return a;
            }
        }

        ACTION_PASS
    }
}

/// Scripted Workshop–Gardens 3-pile rush bot (Kingdom #2 calibration opponent).
/// Builds a high-card-count deck via Workshop + Gardens + Estates/Coppers/Villages and
/// rushes a 3-pile ending (Gardens, Workshop, Estate/Village) before money bots finish Provinces.
#[derive(Debug, Clone, Copy, Default)]
pub struct GardensRushBot;

impl GardensRushBot {
    /// VP delta gained by adding one copy of `card` to `seat`'s deck right now.
    fn vp_delta_for_gain(state: &GameState, seat: usize, card: Card) -> i32 {
        let total = state.players[seat].total_cards() as i32;
        let gardens = state.players[seat].total_owned_by_card()[Card::Gardens.id()] as i32;
        let old_tier = total / 10;
        let new_tier = (total + 1) / 10;
        let tier_jump = (new_tier - old_tier) * gardens;
        let card_vp = if card == Card::Gardens {
            new_tier
        } else {
            card.fixed_vp()
        };
        tier_jump + card_vp
    }

    /// If `empty_piles == 2`, find a legal pile with `supply == 1` whose gain immediately wins (or ties as P1).
    fn winning_third_pile_action(state: &GameState, mask: &[bool; NUM_ACTIONS]) -> Option<usize> {
        if state.empty_supply_piles() < 2 {
            return None;
        }
        let seat = state.active_seat;
        let my_vp = state.players[seat].vp();
        let opp_vp = state.players[1 - seat].vp();
        let mut best: Option<(i32, usize)> = None;
        for slot in 0..NUM_PILES {
            if !mask[slot] || state.supply[slot] != 1 {
                continue;
            }
            let card = state.board[slot];
            let new_vp = my_vp + Self::vp_delta_for_gain(state, seat, card);
            if new_vp > opp_vp || (new_vp == opp_vp && seat == 1) {
                let margin = new_vp - opp_vp;
                if best.map_or(true, |(bm, _)| margin > bm) {
                    best = Some((margin, slot));
                }
            }
        }
        best.map(|(_, s)| s)
    }

    /// True if gaining `card` right now would end the game in a LOSS for `seat`.
    fn would_end_and_lose(state: &GameState, card: Card) -> bool {
        let Some(slot) = state.slot_of(card) else {
            return false;
        };
        if state.supply[slot] != 1 {
            return false;
        }
        let ends = card == Card::Province || state.empty_supply_piles() >= 2;
        if !ends {
            return false;
        }
        let seat = state.active_seat;
        let new_vp = state.players[seat].vp() + Self::vp_delta_for_gain(state, seat, card);
        let opp_vp = state.players[1 - seat].vp();
        new_vp < opp_vp || (new_vp == opp_vp && seat == 0)
    }
}

impl Bot for GardensRushBot {
    fn name(&self) -> &'static str {
        "Workshop-Gardens Rush"
    }

    fn choose_action(&self, state: &GameState) -> usize {
        let seat = state.active_seat;
        let mask = state.legal_action_mask();
        let owned = state.players[seat].total_owned_by_card();
        let workshops = owned[Card::Workshop.id()];
        let gardens = owned[Card::Gardens.id()];
        let villages = owned[Card::Village.id()];
        let smithies = owned[Card::Smithy.id()];
        let cellars = owned[Card::Cellar.id()];
        let markets = owned[Card::Market.id()];

        let g_sup = state.supply_of(Card::Gardens);
        let w_sup = state.supply_of(Card::Workshop);
        let v_sup = state.supply_of(Card::Village);
        let e_sup = state.supply_of(Card::Estate);
        let s_sup = state.supply_of(Card::Smithy);
        let empty = state.empty_supply_piles();
        let total_cards = state.players[seat].total_cards();

        // Target 3 piles: Gardens (8), Village (10), Workshop (10) — or Estate (8) if lower.
        let target_third = if v_sup <= e_sup + 2 {
            Card::Village
        } else {
            Card::Estate
        };

        // 1. Pending effects
        if let Some(&effect) = state.pending.last() {
            match effect {
                PendingEffect::GainCard { .. } => {
                    if let Some(a) = Self::winning_third_pile_action(state, &mask) {
                        return a;
                    }
                    let try_gain = |card: Card| -> Option<usize> {
                        if Self::would_end_and_lose(state, card) {
                            return None;
                        }
                        legal_slot(state, &mask, card)
                    };

                    // Phase A: Build explosive Village + Smithy + Workshop mega-gainer engine!
                    // With ~4-5 Smithies + Villages + Workshops we draw the entire deck and play 3-5 Workshops/turn.
                    let target_smithies: u8 = if total_cards < 18 {
                        2
                    } else if total_cards < 28 {
                        4
                    } else {
                        5
                    };
                    let need_village = v_sup > 0 && villages < workshops + smithies + 1;

                    if workshops < 2 {
                        if let Some(a) = try_gain(Card::Workshop) {
                            return a;
                        }
                    }
                    if smithies < target_smithies && villages >= smithies && s_sup > 0 {
                        if let Some(a) = try_gain(Card::Smithy) {
                            return a;
                        }
                    }
                    if need_village {
                        if let Some(a) = try_gain(Card::Village) {
                            return a;
                        }
                    }
                    if workshops < 5 && g_sup >= 6 {
                        if let Some(a) = try_gain(Card::Workshop) {
                            return a;
                        }
                    }

                    // Phase B: Sweep all 8 Gardens once our Village+Smithy+Workshop engine is drawing!
                    if g_sup > 0 {
                        if let Some(a) = try_gain(Card::Gardens) {
                            return a;
                        }
                    }

                    // Phase C: Empty remaining Workshops + 3rd pile (Village/Estate) to close out!
                    if w_sup > 0 && (w_sup <= v_sup + 1 || v_sup == 0) {
                        if let Some(a) = try_gain(Card::Workshop) {
                            return a;
                        }
                    }
                    if let Some(a) = try_gain(target_third) {
                        return a;
                    }
                    for &c in &[
                        Card::Workshop,
                        Card::Village,
                        Card::Estate,
                        Card::Smithy,
                        Card::Cellar,
                        Card::Silver,
                        Card::Copper,
                    ] {
                        if let Some(a) = try_gain(c) {
                            return a;
                        }
                    }
                    return first_safe_fallback(state, &mask);
                }
                PendingEffect::CellarDiscard { .. } => {
                    for &c in &[
                        Card::Curse,
                        Card::Gardens,
                        Card::Province,
                        Card::Duchy,
                        Card::Estate,
                        Card::Copper,
                    ] {
                        if let Some(a) = legal_slot(state, &mask, c) {
                            // Only discard Copper via Cellar if we're digging for actions in midgame
                            if c == Card::Copper && state.players[seat].hand.len() <= 2 {
                                continue;
                            }
                            return a;
                        }
                    }
                    return ACTION_PASS;
                }
                PendingEffect::HarbingerTopdeck { .. } => {
                    for &c in &[
                        Card::Village,
                        Card::Smithy,
                        Card::Workshop,
                        Card::Market,
                        Card::Silver,
                    ] {
                        if let Some(a) = legal_slot(state, &mask, c) {
                            return a;
                        }
                    }
                    return ACTION_PASS;
                }
                PendingEffect::VassalPlay { card, .. } => {
                    if let Some(a) = legal_slot(state, &mask, card) {
                        return a;
                    }
                    return ACTION_PASS;
                }
                PendingEffect::PoacherDiscard { .. } => {
                    for &c in &[
                        Card::Curse,
                        Card::Gardens,
                        Card::Province,
                        Card::Duchy,
                        Card::Estate,
                        Card::Copper,
                        Card::Cellar,
                        Card::Silver,
                        Card::Workshop,
                    ] {
                        if let Some(a) = legal_slot(state, &mask, c) {
                            return a;
                        }
                    }
                    return first_safe_fallback(state, &mask);
                }
                PendingEffect::ChapelTrash { .. } => return ACTION_PASS,
                _ => return first_safe_fallback(state, &mask),
            }
        }

        // 2. Action phase: Village/Market/cantrips -> Smithy (whenever 2+ actions or no Workshop) -> Cellar -> Workshop.
        if state.phase == Phase::Action {
            for &c in &[
                Card::Village,
                Card::Market,
                Card::Merchant,
                Card::Harbinger,
            ] {
                if let Some(a) = legal_slot(state, &mask, c) {
                    return a;
                }
            }
            if empty == 0 {
                if let Some(a) = legal_slot(state, &mask, Card::Poacher) {
                    return a;
                }
            }
            let draw_avail = state.players[seat].draw.len() + state.players[seat].discard.len();
            if state.actions >= 2 && draw_avail > 0 {
                if let Some(a) = legal_slot(state, &mask, Card::Smithy) {
                    return a;
                }
            }
            if let Some(a) = legal_slot(state, &mask, Card::Cellar) {
                let dead = state.players[seat]
                    .hand
                    .iter()
                    .filter(|&&c| c.is_victory() || c.is_curse())
                    .count();
                if dead >= 1 {
                    return a;
                }
            }
            if let Some(a) = legal_slot(state, &mask, Card::Workshop) {
                return a;
            }
            if draw_avail > 0 {
                if let Some(a) = legal_slot(state, &mask, Card::Smithy) {
                    return a;
                }
            }
            for &c in &[Card::Poacher, Card::Vassal] {
                if let Some(a) = legal_slot(state, &mask, c) {
                    return a;
                }
            }
            return ACTION_PASS;
        }

        // 3. Buy phase
        let coins = state.coins;
        let my_vp = state.players[seat].vp();
        let opp_vp = state.players[1 - seat].vp();

        if let Some(a) = Self::winning_third_pile_action(state, &mask) {
            return a;
        }
        if state.supply_of(Card::Province) == 1 && coins >= 8 {
            if let Some(a) = legal_slot(state, &mask, Card::Province) {
                if !Self::would_end_and_lose(state, Card::Province) {
                    return a;
                }
            }
        }

        let try_buy = |card: Card| -> Option<usize> {
            if Self::would_end_and_lose(state, card) {
                return None;
            }
            legal_slot(state, &mask, card)
        };

        // 3b. Opening (Turns 1-2): Smithy + Workshop (4/3), Market + Cellar (5/2), or Workshop + Workshop.
        if state.turns_taken[seat] < 2 {
            if coins >= 5 && markets == 0 {
                if let Some(a) = try_buy(Card::Market) {
                    return a;
                }
            }
            if coins == 4 && smithies == 0 {
                if let Some(a) = try_buy(Card::Smithy) {
                    return a;
                }
            }
            if coins >= 3 {
                if let Some(a) = try_buy(Card::Workshop) {
                    return a;
                }
            }
            if coins >= 2 && cellars == 0 {
                if let Some(a) = try_buy(Card::Cellar) {
                    return a;
                }
            }
            return ACTION_PASS;
        }

        // 3c. High-coin buys
        if coins >= 8 {
            if let Some(a) = try_buy(Card::Province) {
                return a;
            }
        }
        if coins >= 5 {
            if empty >= 1 || g_sup <= 2 || state.supply_of(Card::Province) <= 4 {
                if let Some(a) = try_buy(Card::Duchy) {
                    return a;
                }
            }
            if markets < 2 {
                if let Some(a) = try_buy(Card::Market) {
                    return a;
                }
            }
            if let Some(a) = try_buy(Card::Duchy) {
                return a;
            }
        }

        // 3d. $4 buys: Smithy early until engine draws, then Gardens!
        let target_smithies: u8 = if total_cards < 18 {
            2
        } else if total_cards < 28 {
            4
        } else {
            5
        };
        if coins >= 4 {
            if smithies < target_smithies && villages >= smithies && s_sup > 0 && g_sup >= 5 {
                if let Some(a) = try_buy(Card::Smithy) {
                    return a;
                }
            }
            if g_sup > 0 && (workshops >= 2 && smithies >= 1 || g_sup <= 6) {
                if let Some(a) = try_buy(Card::Gardens) {
                    return a;
                }
            }
            if smithies < target_smithies && s_sup > 0 {
                if let Some(a) = try_buy(Card::Smithy) {
                    return a;
                }
            }
        }

        // 3e. $3 buys: Village / Workshop / Estate (drain 3 piles!)
        if coins >= 3 {
            if e_sup > 0 && e_sup <= 3 && (g_sup == 0 || w_sup == 0 || v_sup == 0) && my_vp >= opp_vp {
                if let Some(a) = try_buy(Card::Estate) {
                    return a;
                }
            }
            if v_sup > 0 && villages < workshops + smithies + 1 {
                if let Some(a) = try_buy(Card::Village) {
                    return a;
                }
            }
            if w_sup > 0 {
                if let Some(a) = try_buy(Card::Workshop) {
                    return a;
                }
            }
            if v_sup > 0 {
                if let Some(a) = try_buy(Card::Village) {
                    return a;
                }
            }
            if e_sup > 0 {
                if let Some(a) = try_buy(Card::Estate) {
                    return a;
                }
            }
        }

        // 3f. $2 buys: 1 Cellar early; Estates once Gardens are rolling (don't bloat before engine starts!).
        if coins >= 2 {
            if cellars == 0 && total_cards < 20 {
                if let Some(a) = try_buy(Card::Cellar) {
                    return a;
                }
            }
            if gardens >= 2 || g_sup <= 4 || empty >= 1 {
                if let Some(a) = try_buy(Card::Estate) {
                    return a;
                }
            }
        }

        // 3g. $0-$1 buys: Copper once Gardens are already rolling and we're racing card-count thresholds!
        if gardens >= 3 || g_sup <= 3 || empty >= 1 {
            if let Some(a) = try_buy(Card::Copper) {
                return a;
            }
        }

        ACTION_PASS
    }
}

/// Uniform random legal action bot (for fuzz/conservation testing).
pub struct RandomBot {
    seed: u64,
}

impl RandomBot {
    pub fn new(seed: u64) -> Self {
        Self { seed }
    }
}

impl Bot for RandomBot {
    fn name(&self) -> &'static str {
        "Random"
    }

    fn choose_action(&self, state: &GameState) -> usize {
        let mask = state.legal_action_mask();
        let legal: Vec<usize> = (0..NUM_ACTIONS).filter(|&a| mask[a]).collect();
        assert!(!legal.is_empty(), "No legal actions available");
        let step_seed = self
            .seed
            .wrapping_add((state.decision_count as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ state.seed;
        let mut rng = ChaCha8Rng::seed_from_u64(step_seed);
        let idx = (rng.next_u64() as usize) % legal.len();
        legal[idx]
    }
}

/// General 26-card random-kingdom Big Money + Best Action benchmark bot.
/// Buys 1-2 copies of the best available terminal/draw/attack card alongside Gold/Silver/Provinces
/// and plays all Base 2E pending prompts competently.
#[derive(Debug, Clone, Copy, Default)]
pub struct BigMoneyBestBot;

impl BigMoneyBestBot {
    const TERMINAL_PRIORITY: [Card; 8] = [
        Card::Witch,
        Card::Smithy,
        Card::CouncilRoom,
        Card::Militia,
        Card::Bandit,
        Card::Moat,
        Card::Library,
        Card::Moneylender,
    ];

    const CANTRIP_PRIORITY: [Card; 6] = [
        Card::Laboratory,
        Card::Sentry,
        Card::Market,
        Card::Festival,
        Card::Poacher,
        Card::Merchant,
    ];
}

impl Bot for BigMoneyBestBot {
    fn name(&self) -> &'static str {
        "Big Money + Best Action"
    }

    fn choose_action(&self, state: &GameState) -> usize {
        let seat = state.active_seat;
        let mask = state.legal_action_mask();
        if !state.pending.is_empty() {
            return first_safe_fallback(state, &mask);
        }

        if state.phase == Phase::Action {
            // Play cantrips / non-terminals first so we never waste Actions.
            for &c in &[
                Card::Laboratory,
                Card::Sentry,
                Card::Market,
                Card::Festival,
                Card::Village,
                Card::Poacher,
                Card::Merchant,
                Card::Harbinger,
            ] {
                if let Some(a) = legal_slot(state, &mask, c) {
                    return a;
                }
            }
            for &c in &Self::TERMINAL_PRIORITY {
                if c == Card::Moneylender && !state.players[seat].hand.contains(&Card::Copper) {
                    continue;
                }
                if let Some(a) = legal_slot(state, &mask, c) {
                    return a;
                }
            }
            for slot in 7..NUM_PILES {
                if mask[slot] {
                    return slot;
                }
            }
            return ACTION_PASS;
        }

        // Buy phase
        let prov = state.supply_of(Card::Province);
        let coins = state.coins;
        let owned = state.total_owned_by_card(seat);

        if coins >= 8 {
            if let Some(a) = legal_slot(state, &mask, Card::Province) {
                return a;
            }
        }
        if prov <= 4 && coins >= 5 {
            if let Some(a) = legal_slot(state, &mask, Card::Duchy) {
                return a;
            }
        }
        if prov <= 2 && coins >= 2 {
            if let Some(a) = legal_slot(state, &mask, Card::Estate) {
                return a;
            }
        }

        // Buy 1-2 copies of the best terminal available on this board (cap total terminals at 2).
        let terminals_owned: u8 = Self::TERMINAL_PRIORITY
            .iter()
            .map(|c| owned[c.id()])
            .sum();
        let best_terminal = Self::TERMINAL_PRIORITY
            .iter()
            .copied()
            .find(|&c| {
                if c == Card::Witch && state.supply_of(Card::Curse) == 0 {
                    return false;
                }
                if c == Card::Moneylender && (owned[Card::Moneylender.id()] >= 1 || owned[Card::Copper.id()] < 4) {
                    return false;
                }
                state.slot_of(c).is_some()
            });

        if prov > 3 && terminals_owned < 2 {
            if let Some(term) = best_terminal {
                // Early Witch/Smithy/Militia beats Silver/Gold before Province race
                if (term == Card::Witch || term == Card::Smithy || term == Card::Militia || term == Card::CouncilRoom || term == Card::Bandit)
                    && (coins < 6 || owned[term.id()] == 0)
                {
                    if let Some(a) = legal_slot(state, &mask, term) {
                        return a;
                    }
                } else if coins < 6 {
                    if let Some(a) = legal_slot(state, &mask, term) {
                        return a;
                    }
                }
            }
        }

        if coins >= 6 {
            if let Some(a) = legal_slot(state, &mask, Card::Gold) {
                return a;
            }
        }

        // At $5 (or $4 for Poacher), grab strong cantrips (Lab/Sentry/Market/Festival) up to 3 total.
        let cantrips_owned: u8 = Self::CANTRIP_PRIORITY.iter().map(|c| owned[c.id()]).sum();
        if prov > 4 && cantrips_owned < 3 {
            for &c in &Self::CANTRIP_PRIORITY {
                if let Some(a) = legal_slot(state, &mask, c) {
                    return a;
                }
            }
        }

        if coins >= 3 {
            if let Some(a) = legal_slot(state, &mask, Card::Silver) {
                return a;
            }
        }
        // Buy Moat at $2 if Attacks are on the board
        let has_attack = state.board[7..].iter().any(|c| c.is_attack());
        if has_attack && coins == 2 && owned[Card::Moat.id()] < 1 {
            if let Some(a) = legal_slot(state, &mask, Card::Moat) {
                return a;
            }
        }
        ACTION_PASS
    }
}

fn first_safe_fallback(state: &GameState, mask: &[bool; NUM_ACTIONS]) -> usize {
    if let Some(&eff) = state.pending.last() {
        match eff {
            PendingEffect::MoatReact { .. } => {
                if let Some(a) = legal_slot(state, mask, Card::Moat) {
                    return a;
                }
            }
            PendingEffect::MoneylenderTrash { .. } => {
                if let Some(a) = legal_slot(state, mask, Card::Copper) {
                    return a;
                }
            }
            PendingEffect::BanditChooseTrash { .. } => {
                if let Some(a) = legal_slot(state, mask, Card::Silver) {
                    return a;
                }
                if let Some(a) = legal_slot(state, mask, Card::Gold) {
                    return a;
                }
            }
            PendingEffect::BureaucratTopdeck { .. } => {
                for &c in &[Card::Estate, Card::Gardens, Card::Duchy, Card::Province] {
                    if let Some(a) = legal_slot(state, mask, c) {
                        return a;
                    }
                }
            }
            PendingEffect::SentryTrash { .. } => {
                for &c in &[Card::Curse, Card::Estate, Card::Copper] {
                    if let Some(a) = legal_slot(state, mask, c) {
                        return a;
                    }
                }
                if mask[ACTION_PASS] {
                    return ACTION_PASS;
                }
            }
            PendingEffect::SentryDiscard { .. } => {
                for &c in &[Card::Curse, Card::Province, Card::Duchy, Card::Gardens, Card::Estate] {
                    if let Some(a) = legal_slot(state, mask, c) {
                        return a;
                    }
                }
                if mask[ACTION_PASS] {
                    return ACTION_PASS;
                }
            }
            PendingEffect::SentryOrder { .. } => {
                for &c in &[Card::Gold, Card::Witch, Card::Laboratory, Card::Smithy, Card::Silver] {
                    if let Some(a) = legal_slot(state, mask, c) {
                        return a;
                    }
                }
            }
            PendingEffect::LibraryPrompt { drawn_action, .. } => {
                if state.actions > 0 {
                    if let Some(a) = legal_slot(state, mask, drawn_action) {
                        return a;
                    }
                }
                if mask[ACTION_PASS] {
                    return ACTION_PASS;
                }
            }
            PendingEffect::GainCard { .. } => {
                for &c in &[
                    Card::Gold,
                    Card::Laboratory,
                    Card::Witch,
                    Card::Market,
                    Card::Smithy,
                    Card::Silver,
                    Card::Gardens,
                    Card::Estate,
                    Card::Copper,
                ] {
                    if let Some(a) = legal_slot(state, mask, c) {
                        return a;
                    }
                }
            }
            PendingEffect::ArtisanTopdeck { .. } => {
                for &c in &[Card::Gold, Card::Silver, Card::Estate, Card::Copper] {
                    if let Some(a) = legal_slot(state, mask, c) {
                        return a;
                    }
                }
            }
            _ => {}
        }
    }
    if mask[ACTION_PASS] {
        return ACTION_PASS;
    }
    // Mandatory discard/trash fallback (Poacher, Militia, Remodel): prefer Victory/Curse/Copper first.
    for &c in &[
        Card::Curse,
        Card::Province,
        Card::Duchy,
        Card::Gardens,
        Card::Estate,
        Card::Copper,
    ] {
        if let Some(a) = legal_slot(state, mask, c) {
            return a;
        }
    }
    for a in 0..NUM_ACTIONS {
        if mask[a] {
            return a;
        }
    }
    unreachable!("Legal action mask must have at least one true entry");
}
