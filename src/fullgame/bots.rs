use serde::{Deserialize, Serialize};

use crate::fullgame::cards::CardId;
use crate::fullgame::rl_bot::choose_rl_command;
use crate::fullgame::state::{DecisionPrompt, FullGameState, PendingStep, PlayerCommand};
use crate::rl_model::RlModel;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FullBotKind {
    BigMoney,
    BigMoneyAction,
    Tactical,
    Neural20M,
}

impl FullBotKind {
    pub fn from_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "big_money" | "bm" => Some(Self::BigMoney),
            "big_money_action" | "bma" | "big_money_smithy" => Some(Self::BigMoneyAction),
            "tactical" | "engine" | "smart" => Some(Self::Tactical),
            "rl" | "rl_20m" | "neural" | "self_play" => Some(Self::Neural20M),
            _ => None,
        }
    }

    pub fn id_str(self) -> &'static str {
        match self {
            Self::BigMoney => "big_money",
            Self::BigMoneyAction => "big_money_action",
            Self::Tactical => "tactical",
            Self::Neural20M => "rl",
        }
    }

    pub fn display_name(self) -> &'static str {
        match self {
            Self::BigMoney => "Big Money Bot",
            Self::BigMoneyAction => "BM + Action Bot",
            Self::Tactical => "Tactical Bot",
            Self::Neural20M => "Self-Play AI (20M)",
        }
    }

    /// Always returns a legal `PlayerCommand`, using `rl_model` when `self == FullBotKind::Neural20M`.
    pub fn choose_command_with_rl(
        self,
        state: &FullGameState,
        rl_model: Option<&RlModel>,
    ) -> PlayerCommand {
        if self == Self::Neural20M {
            if let Some(model) = rl_model {
                if let Ok(cmd) = choose_rl_command(state, model) {
                    return cmd;
                }
            }
            return Self::Tactical.choose_command(state);
        }
        self.choose_command(state)
    }

    /// Always returns a legal `PlayerCommand` for `state.active_seat` across any kingdom & prompt.
    pub fn choose_command(self, state: &FullGameState) -> PlayerCommand {
        let Some(prompt) = state.current_prompt() else {
            return PlayerCommand::Pass;
        };
        let seat = state.active_seat;
        match prompt {
            DecisionPrompt::ActionPhase { playable_actions } => {
                self.choose_action_phase(state, seat, &playable_actions)
            }
            DecisionPrompt::BuyPhase {
                playable_treasures,
                buyable_supply,
            } => {
                if !playable_treasures.is_empty() {
                    return PlayerCommand::PlayAllTreasures;
                }
                self.choose_buy(state, seat, &buyable_supply)
            }
            DecisionPrompt::SelectFromHand {
                source_card,
                eligible_cards,
                can_pass,
                ..
            } => self.choose_from_hand(state, seat, source_card, &eligible_cards, can_pass),
            DecisionPrompt::SelectFromSupply {
                source_card,
                eligible_cards,
                can_pass,
                ..
            } => self.choose_from_supply(state, seat, source_card, &eligible_cards, can_pass),
            DecisionPrompt::SelectFromZone {
                source_card,
                eligible_cards,
                can_pass,
                ..
            } => self.choose_from_zone(state, seat, source_card, &eligible_cards, can_pass),
            DecisionPrompt::ChooseOption {
                source_card,
                focal_cards,
                options,
                ..
            } => self.choose_option(state, seat, source_card, &focal_cards, options.len()),
        }
    }

    fn choose_action_phase(
        self,
        state: &FullGameState,
        seat: usize,
        playable: &[CardId],
    ) -> PlayerCommand {
        if playable.is_empty() {
            return PlayerCommand::EndActions;
        }
        let hand = &state.players[seat].hand;
        let prov_left = state.supply_count(CardId::Province);

        // 1. Always play +Action / cantrip cards first so we never strand terminals.
        let non_terminal_priority = [
            CardId::Village,
            CardId::Festival,
            CardId::Market,
            CardId::Laboratory,
            CardId::Sentry,
            CardId::Merchant,
            CardId::Harbinger,
            CardId::Poacher,
        ];
        for c in non_terminal_priority {
            if playable.contains(&c) {
                return PlayerCommand::PlayAction { card: c };
            }
        }
        if playable.contains(&CardId::Cellar) && count_junk_in_hand(hand, prov_left) > 0 {
            return PlayerCommand::PlayAction {
                card: CardId::Cellar,
            };
        }

        // 2. Throne Room if we have another worthwhile Action in hand.
        if playable.contains(&CardId::ThroneRoom) {
            let other_actions: usize = hand
                .iter()
                .filter(|&&c| c.is_action() && c != CardId::ThroneRoom && c != CardId::Chapel)
                .count();
            if other_actions > 0 {
                return PlayerCommand::PlayAction {
                    card: CardId::ThroneRoom,
                };
            }
        }

        // 3. Play best terminal Action.
        let terminal_priority = [
            CardId::Witch,
            CardId::Artisan,
            CardId::Bandit,
            CardId::Militia,
            CardId::Smithy,
            CardId::CouncilRoom,
            CardId::Library,
            CardId::Moneylender,
            CardId::Mine,
            CardId::Remodel,
            CardId::Workshop,
            CardId::Bureaucrat,
            CardId::Vassal,
            CardId::Moat,
            CardId::Chapel,
        ];
        for c in terminal_priority {
            if !playable.contains(&c) {
                continue;
            }
            match c {
                CardId::Chapel => {
                    let trashable = hand
                        .iter()
                        .filter(|&&x| is_trash_worthy(state, seat, x))
                        .count();
                    if trashable > 0 {
                        return PlayerCommand::PlayAction { card: c };
                    }
                }
                CardId::Moneylender => {
                    if hand.contains(&CardId::Copper) {
                        return PlayerCommand::PlayAction { card: c };
                    }
                }
                CardId::Mine => {
                    if (hand.contains(&CardId::Copper) && state.supply_count(CardId::Silver) > 0)
                        || (hand.contains(&CardId::Silver) && state.supply_count(CardId::Gold) > 0)
                    {
                        return PlayerCommand::PlayAction { card: c };
                    }
                }
                CardId::Remodel => {
                    if hand.len() >= 2 && best_remodel_trash(state, seat, hand).is_some() {
                        return PlayerCommand::PlayAction { card: c };
                    }
                }
                CardId::Library => {
                    if hand.len() < 7 {
                        return PlayerCommand::PlayAction { card: c };
                    }
                }
                _ => return PlayerCommand::PlayAction { card: c },
            }
        }

        PlayerCommand::EndActions
    }

    fn choose_buy(
        self,
        state: &FullGameState,
        seat: usize,
        buyable: &[CardId],
    ) -> PlayerCommand {
        if buyable.is_empty() {
            return PlayerCommand::EndBuys;
        }
        let can_buy = |c: CardId| buyable.contains(&c);
        let owned = state.player_owned_counts(seat);
        let count_of = |c: CardId| *owned.get(&c).unwrap_or(&0) as usize;
        let prov_left = state.supply_count(CardId::Province);
        let empty_piles = state.empty_supply_piles();
        let endgame = prov_left <= 4 || empty_piles >= 2;
        let very_late = prov_left <= 2 || empty_piles >= 2;

        // Always buy Province when affordable (except if buying 2nd-to-last isn't bad; always good for bots).
        if can_buy(CardId::Province) {
            return PlayerCommand::BuyCard {
                card: CardId::Province,
            };
        }

        // Endgame greening: Duchy, Gardens (if deck >= 20), Estate at the very end.
        if endgame && can_buy(CardId::Duchy) {
            return PlayerCommand::BuyCard {
                card: CardId::Duchy,
            };
        }
        if very_late && can_buy(CardId::Estate) {
            return PlayerCommand::BuyCard {
                card: CardId::Estate,
            };
        }

        if self == FullBotKind::BigMoney {
            if can_buy(CardId::Gold) {
                return PlayerCommand::BuyCard { card: CardId::Gold };
            }
            if can_buy(CardId::Silver) {
                return PlayerCommand::BuyCard {
                    card: CardId::Silver,
                };
            }
            return PlayerCommand::EndBuys;
        }

        let total_actions: usize = owned
            .iter()
            .filter(|(c, _)| c.is_action())
            .map(|(_, &n)| n as usize)
            .sum();
        let total_terminals: usize = owned
            .iter()
            .filter(|(c, _)| is_terminal(**c))
            .map(|(_, &n)| n as usize)
            .sum();
        let total_villages: usize = count_of(CardId::Village) + count_of(CardId::Festival);
        let total_cards = state.player_total_cards(seat);

        // BigMoneyAction: buys up to 2 high-impact draw/attack Actions, otherwise pure Big Money.
        if self == FullBotKind::BigMoneyAction {
            if total_actions < 2 {
                let picks = [
                    CardId::Witch,
                    CardId::Laboratory,
                    CardId::Smithy,
                    CardId::Militia,
                    CardId::CouncilRoom,
                    CardId::Sentry,
                    CardId::Market,
                    CardId::Moat,
                ];
                for c in picks {
                    if can_buy(c)
                        && !(c == CardId::Witch && state.supply_count(CardId::Curse) == 0)
                    {
                        return PlayerCommand::BuyCard { card: c };
                    }
                }
            }
            if can_buy(CardId::Gold) {
                return PlayerCommand::BuyCard { card: CardId::Gold };
            }
            if can_buy(CardId::Silver) {
                return PlayerCommand::BuyCard {
                    card: CardId::Silver,
                };
            }
            return PlayerCommand::EndBuys;
        }

        // Tactical Bot: adapts to any kingdom's trashing, attacks, villages, draw, and Gardens!
        let turns = state.turns_taken[seat];
        let attack_in_kingdom = state.kingdom.iter().any(|c| c.is_attack());

        // Early trasher (Chapel / Sentry / Moneylender)
        if turns <= 3 {
            if can_buy(CardId::Chapel) && count_of(CardId::Chapel) == 0 {
                return PlayerCommand::BuyCard {
                    card: CardId::Chapel,
                };
            }
            if can_buy(CardId::Sentry) && count_of(CardId::Sentry) < 2 {
                return PlayerCommand::BuyCard {
                    card: CardId::Sentry,
                };
            }
            if can_buy(CardId::Moneylender)
                && count_of(CardId::Moneylender) == 0
                && count_of(CardId::Chapel) == 0
            {
                return PlayerCommand::BuyCard {
                    card: CardId::Moneylender,
                };
            }
        }

        // Moat defense when Witch or Militia is on the board
        if attack_in_kingdom && can_buy(CardId::Moat) && count_of(CardId::Moat) < 2 && state.coins <= 3
        {
            return PlayerCommand::BuyCard { card: CardId::Moat };
        }

        // Strong $6 cards: Gold or Artisan
        if can_buy(CardId::Artisan) && count_of(CardId::Artisan) == 0 && count_of(CardId::Gold) >= 1
        {
            return PlayerCommand::BuyCard {
                card: CardId::Artisan,
            };
        }
        if can_buy(CardId::Gold) {
            return PlayerCommand::BuyCard { card: CardId::Gold };
        }

        // $5 powerhouse cards
        if can_buy(CardId::Witch)
            && count_of(CardId::Witch) < 2
            && state.supply_count(CardId::Curse) > 0
            && total_terminals <= total_villages + 2
        {
            return PlayerCommand::BuyCard {
                card: CardId::Witch,
            };
        }
        if can_buy(CardId::Laboratory) && count_of(CardId::Laboratory) < 4 {
            return PlayerCommand::BuyCard {
                card: CardId::Laboratory,
            };
        }
        if can_buy(CardId::Festival) && count_of(CardId::Festival) < 4 {
            return PlayerCommand::BuyCard {
                card: CardId::Festival,
            };
        }
        if can_buy(CardId::Market) && count_of(CardId::Market) < 4 {
            return PlayerCommand::BuyCard {
                card: CardId::Market,
            };
        }
        if can_buy(CardId::Sentry) && count_of(CardId::Sentry) < 2 {
            return PlayerCommand::BuyCard {
                card: CardId::Sentry,
            };
        }
        if can_buy(CardId::Bandit) && count_of(CardId::Bandit) < 2 && total_terminals <= total_villages + 2
        {
            return PlayerCommand::BuyCard {
                card: CardId::Bandit,
            };
        }
        if can_buy(CardId::Mine) && count_of(CardId::Mine) == 0 && total_terminals <= total_villages + 1
        {
            return PlayerCommand::BuyCard { card: CardId::Mine };
        }
        if can_buy(CardId::CouncilRoom)
            && count_of(CardId::CouncilRoom) < 2
            && total_terminals <= total_villages + 1
        {
            return PlayerCommand::BuyCard {
                card: CardId::CouncilRoom,
            };
        }
        if can_buy(CardId::Library) && count_of(CardId::Library) == 0 && total_terminals <= 2 {
            return PlayerCommand::BuyCard {
                card: CardId::Library,
            };
        }

        // $4 cards
        if can_buy(CardId::Gardens) && (total_cards >= 20 || prov_left <= 5) {
            return PlayerCommand::BuyCard {
                card: CardId::Gardens,
            };
        }
        if can_buy(CardId::Militia)
            && count_of(CardId::Militia) < 1
            && total_terminals <= total_villages + 1
        {
            return PlayerCommand::BuyCard {
                card: CardId::Militia,
            };
        }
        if can_buy(CardId::Smithy)
            && count_of(CardId::Smithy) < 3
            && total_terminals <= total_villages + 1
        {
            return PlayerCommand::BuyCard {
                card: CardId::Smithy,
            };
        }
        if can_buy(CardId::ThroneRoom)
            && count_of(CardId::ThroneRoom) < 2
            && total_actions >= 3
        {
            return PlayerCommand::BuyCard {
                card: CardId::ThroneRoom,
            };
        }
        if can_buy(CardId::Remodel) && count_of(CardId::Remodel) < 1 && total_terminals <= total_villages + 1
        {
            return PlayerCommand::BuyCard {
                card: CardId::Remodel,
            };
        }
        if can_buy(CardId::Poacher) && count_of(CardId::Poacher) < 2 && empty_piles == 0 {
            return PlayerCommand::BuyCard {
                card: CardId::Poacher,
            };
        }

        // $3 cards: Village if needed for terminals, otherwise Silver / cantrips
        if can_buy(CardId::Village) && total_terminals > total_villages && count_of(CardId::Village) < 4
        {
            return PlayerCommand::BuyCard {
                card: CardId::Village,
            };
        }
        if can_buy(CardId::Workshop) && count_of(CardId::Workshop) < 1 && count_of(CardId::Gardens) > 0
        {
            return PlayerCommand::BuyCard {
                card: CardId::Workshop,
            };
        }
        if can_buy(CardId::Silver) {
            return PlayerCommand::BuyCard {
                card: CardId::Silver,
            };
        }
        if can_buy(CardId::Merchant) && count_of(CardId::Merchant) < 2 {
            return PlayerCommand::BuyCard {
                card: CardId::Merchant,
            };
        }
        if can_buy(CardId::Harbinger) && count_of(CardId::Harbinger) < 2 {
            return PlayerCommand::BuyCard {
                card: CardId::Harbinger,
            };
        }

        // $2 cards
        if can_buy(CardId::Moat) && count_of(CardId::Moat) < 1 {
            return PlayerCommand::BuyCard { card: CardId::Moat };
        }
        if can_buy(CardId::Cellar) && count_of(CardId::Cellar) < 1 {
            return PlayerCommand::BuyCard {
                card: CardId::Cellar,
            };
        }

        PlayerCommand::EndBuys
    }

    fn choose_from_hand(
        self,
        state: &FullGameState,
        seat: usize,
        source: CardId,
        eligible: &[CardId],
        can_pass: bool,
    ) -> PlayerCommand {
        if eligible.is_empty() {
            return PlayerCommand::Pass;
        }
        let prov_left = state.supply_count(CardId::Province);
        match source {
            CardId::Chapel => {
                for &pref in &[CardId::Curse, CardId::Estate, CardId::Copper] {
                    if eligible.contains(&pref) && is_trash_worthy(state, seat, pref) {
                        return PlayerCommand::ChooseCard { card: pref };
                    }
                }
                if can_pass {
                    PlayerCommand::Pass
                } else {
                    PlayerCommand::ChooseCard { card: eligible[0] }
                }
            }
            CardId::Cellar => {
                // Discard curses, victory cards, and late-game coppers
                let order = [
                    CardId::Curse,
                    CardId::Province,
                    CardId::Duchy,
                    CardId::Gardens,
                    CardId::Estate,
                ];
                for c in order {
                    if eligible.contains(&c) {
                        return PlayerCommand::ChooseCard { card: c };
                    }
                }
                if prov_left <= 6 && eligible.contains(&CardId::Copper) {
                    return PlayerCommand::ChooseCard {
                        card: CardId::Copper,
                    };
                }
                PlayerCommand::Pass
            }
            CardId::Militia | CardId::Poacher => {
                let card = worst_card_to_discard(eligible, state.actions > 0);
                PlayerCommand::ChooseCard { card }
            }
            CardId::Bureaucrat => {
                // Put lowest-impact Victory card on top (Estate > Gardens > Duchy > Province)
                for c in [
                    CardId::Estate,
                    CardId::Gardens,
                    CardId::Duchy,
                    CardId::Province,
                ] {
                    if eligible.contains(&c) {
                        return PlayerCommand::ChooseCard { card: c };
                    }
                }
                PlayerCommand::ChooseCard { card: eligible[0] }
            }
            CardId::Remodel => {
                if let Some(c) = best_remodel_trash(state, seat, eligible) {
                    PlayerCommand::ChooseCard { card: c }
                } else {
                    let card = worst_card_to_discard(eligible, false);
                    PlayerCommand::ChooseCard { card }
                }
            }
            CardId::Mine => {
                if eligible.contains(&CardId::Silver) && state.supply_count(CardId::Gold) > 0 {
                    return PlayerCommand::ChooseCard {
                        card: CardId::Silver,
                    };
                }
                if eligible.contains(&CardId::Copper) && state.supply_count(CardId::Silver) > 0 {
                    return PlayerCommand::ChooseCard {
                        card: CardId::Copper,
                    };
                }
                if can_pass {
                    PlayerCommand::Pass
                } else {
                    PlayerCommand::ChooseCard { card: eligible[0] }
                }
            }
            CardId::ThroneRoom => {
                let best = [
                    CardId::Witch,
                    CardId::Artisan,
                    CardId::Laboratory,
                    CardId::Smithy,
                    CardId::Market,
                    CardId::Festival,
                    CardId::Bandit,
                    CardId::Militia,
                    CardId::CouncilRoom,
                    CardId::Sentry,
                    CardId::Village,
                    CardId::Merchant,
                    CardId::Harbinger,
                    CardId::Workshop,
                    CardId::Moat,
                ];
                for c in best {
                    if eligible.contains(&c) {
                        return PlayerCommand::ChooseCard { card: c };
                    }
                }
                if can_pass {
                    PlayerCommand::Pass
                } else {
                    PlayerCommand::ChooseCard { card: eligible[0] }
                }
            }
            CardId::Artisan => {
                // Put back a Victory/Curse card if we have one (keeps coins in hand for Buy phase),
                // otherwise topdeck a weak/unneeded card or our best next-turn card.
                for c in [
                    CardId::Curse,
                    CardId::Estate,
                    CardId::Duchy,
                    CardId::Province,
                    CardId::Gardens,
                    CardId::Copper,
                ] {
                    if eligible.contains(&c) {
                        return PlayerCommand::ChooseCard { card: c };
                    }
                }
                // Otherwise put back an Action if out of actions, or cheapest card
                if state.actions == 0 {
                    if let Some(&act) = eligible.iter().find(|c| c.is_action()) {
                        return PlayerCommand::ChooseCard { card: act };
                    }
                }
                PlayerCommand::ChooseCard { card: eligible[0] }
            }
            _ => PlayerCommand::ChooseCard { card: eligible[0] },
        }
    }

    fn choose_from_supply(
        self,
        state: &FullGameState,
        seat: usize,
        _source: CardId,
        eligible: &[CardId],
        can_pass: bool,
    ) -> PlayerCommand {
        if eligible.is_empty() {
            return if can_pass {
                PlayerCommand::Pass
            } else {
                PlayerCommand::Pass
            };
        }
        let prov_left = state.supply_count(CardId::Province);
        let endgame = prov_left <= 4 || state.empty_supply_piles() >= 2;
        let total_cards = state.player_total_cards(seat);

        let mut priority: Vec<CardId> = vec![
            CardId::Province,
            CardId::Gold,
        ];
        if endgame {
            priority.push(CardId::Duchy);
        }
        priority.extend_from_slice(&[
            CardId::Witch,
            CardId::Artisan,
            CardId::Laboratory,
            CardId::Festival,
            CardId::Market,
            CardId::Bandit,
            CardId::Sentry,
            CardId::CouncilRoom,
            CardId::Mine,
            CardId::Library,
            CardId::Duchy,
            CardId::Militia,
            CardId::Smithy,
            CardId::ThroneRoom,
            CardId::Remodel,
            CardId::Poacher,
        ]);
        if total_cards >= 18 || endgame {
            priority.push(CardId::Gardens);
        }
        priority.extend_from_slice(&[
            CardId::Silver,
            CardId::Village,
            CardId::Merchant,
            CardId::Harbinger,
            CardId::Workshop,
            CardId::Moneylender,
            CardId::Bureaucrat,
            CardId::Vassal,
            CardId::Gardens,
            CardId::Moat,
            CardId::Cellar,
            CardId::Estate,
            CardId::Chapel,
            CardId::Copper,
            CardId::Curse,
        ]);

        for c in priority {
            if eligible.contains(&c) {
                return PlayerCommand::ChooseCard { card: c };
            }
        }
        PlayerCommand::ChooseCard { card: eligible[0] }
    }

    fn choose_from_zone(
        self,
        _state: &FullGameState,
        _seat: usize,
        source: CardId,
        eligible: &[CardId],
        can_pass: bool,
    ) -> PlayerCommand {
        if eligible.is_empty() {
            return PlayerCommand::Pass;
        }
        match source {
            CardId::Bandit => {
                // Defender must trash one of their own revealed non-Copper Treasures -> trash the cheaper one!
                let cheapest = eligible.iter().copied().min_by_key(|c| c.cost()).unwrap();
                PlayerCommand::ChooseCard { card: cheapest }
            }
            CardId::Harbinger => {
                let good = [
                    CardId::Gold,
                    CardId::Artisan,
                    CardId::Witch,
                    CardId::Laboratory,
                    CardId::Market,
                    CardId::Festival,
                    CardId::Bandit,
                    CardId::Sentry,
                    CardId::Smithy,
                    CardId::Militia,
                    CardId::CouncilRoom,
                    CardId::Silver,
                    CardId::Village,
                    CardId::Merchant,
                    CardId::Harbinger,
                    CardId::Poacher,
                ];
                for c in good {
                    if eligible.contains(&c) {
                        return PlayerCommand::ChooseCard { card: c };
                    }
                }
                if can_pass {
                    PlayerCommand::Pass
                } else {
                    PlayerCommand::ChooseCard { card: eligible[0] }
                }
            }
            _ => PlayerCommand::ChooseCard { card: eligible[0] },
        }
    }

    fn choose_option(
        self,
        state: &FullGameState,
        seat: usize,
        source: CardId,
        focal_cards: &[CardId],
        num_options: usize,
    ) -> PlayerCommand {
        if num_options == 0 {
            return PlayerCommand::Pass;
        }
        match source {
            CardId::Moat => PlayerCommand::ChooseOption { index: 0 }, // Always block attacks
            CardId::Moneylender => PlayerCommand::ChooseOption { index: 0 }, // Always trash Copper for +$3
            CardId::Vassal => {
                let card = focal_cards.first().copied().unwrap_or(CardId::Village);
                if matches!(card, CardId::Chapel | CardId::Remodel) {
                    PlayerCommand::ChooseOption { index: 1 }
                } else {
                    PlayerCommand::ChooseOption { index: 0 }
                }
            }
            CardId::Library => {
                // If we have no actions left, set aside drawn Actions so we draw Treasures instead.
                if state.actions == 0 {
                    PlayerCommand::ChooseOption { index: 1 }
                } else {
                    PlayerCommand::ChooseOption { index: 0 }
                }
            }
            CardId::Sentry => {
                if matches!(state.pending.last(), Some(PendingStep::SentryOrder { .. })) {
                    // Put higher-value card (or Action when next turn starts with 1 Action) on top
                    let a = focal_cards.first().copied().unwrap_or(CardId::Copper);
                    let b = focal_cards.get(1).copied().unwrap_or(CardId::Copper);
                    let score = |c: CardId| -> u16 {
                        c.cost() * 10 + if c.is_action() { 5 } else { 0 }
                    };
                    if score(a) >= score(b) {
                        PlayerCommand::ChooseOption { index: 0 }
                    } else {
                        PlayerCommand::ChooseOption { index: 1 }
                    }
                } else {
                    // SentryDecide: 0 = Trash, 1 = Discard, 2 = Keep
                    let focus = focal_cards.first().copied().unwrap_or(CardId::Copper);
                    if is_trash_worthy(state, seat, focus) {
                        PlayerCommand::ChooseOption { index: 0 }
                    } else if focus.is_victory() || focus == CardId::Curse || focus == CardId::Copper
                    {
                        PlayerCommand::ChooseOption { index: 1 }
                    } else {
                        PlayerCommand::ChooseOption { index: 2 }
                    }
                }
            }
            _ => PlayerCommand::ChooseOption { index: 0 },
        }
    }
}

fn is_terminal(c: CardId) -> bool {
    matches!(
        c,
        CardId::Chapel
            | CardId::Moat
            | CardId::Vassal
            | CardId::Workshop
            | CardId::Bureaucrat
            | CardId::Militia
            | CardId::Moneylender
            | CardId::Remodel
            | CardId::Smithy
            | CardId::Bandit
            | CardId::CouncilRoom
            | CardId::Library
            | CardId::Mine
            | CardId::Witch
            | CardId::Artisan
    )
}

fn count_junk_in_hand(hand: &[CardId], prov_left: u8) -> usize {
    hand.iter()
        .filter(|&&c| {
            c == CardId::Curse
                || c.is_victory()
                || (prov_left <= 6 && c == CardId::Copper)
        })
        .count()
}

fn is_trash_worthy(state: &FullGameState, seat: usize, card: CardId) -> bool {
    let prov_left = state.supply_count(CardId::Province);
    match card {
        CardId::Curse => true,
        CardId::Estate => prov_left > 4,
        CardId::Copper => {
            let owned = state.player_owned_counts(seat);
            let total_coin_power: u16 = owned
                .iter()
                .map(|(c, &n)| c.treasure_value() * n)
                .sum();
            total_coin_power >= 5
        }
        _ => false,
    }
}

fn best_remodel_trash(state: &FullGameState, _seat: usize, hand: &[CardId]) -> Option<CardId> {
    let prov_left = state.supply_count(CardId::Province);
    if hand.contains(&CardId::Gold) && prov_left > 0 {
        return Some(CardId::Gold);
    }
    if hand.contains(&CardId::Estate) {
        return Some(CardId::Estate);
    }
    if hand.contains(&CardId::Curse) {
        return Some(CardId::Curse);
    }
    if hand.contains(&CardId::Copper) {
        return Some(CardId::Copper);
    }
    None
}

fn worst_card_to_discard(eligible: &[CardId], has_actions: bool) -> CardId {
    let mut best = eligible[0];
    let mut best_score = i32::MIN;
    for &c in eligible {
        let discard_desirability = match c {
            CardId::Curse => 1000,
            CardId::Province => 950,
            CardId::Duchy => 940,
            CardId::Gardens => 930,
            CardId::Estate => 920,
            CardId::Copper => 500,
            CardId::Silver => 200,
            CardId::Gold => 50,
            other if other.is_action() => {
                if has_actions {
                    350 - (other.cost() as i32 * 25)
                } else {
                    700 - (other.cost() as i32 * 10)
                }
            }
            _ => 300,
        };
        if discard_desirability > best_score {
            best_score = discard_desirability;
            best = c;
        }
    }
    best
}
