use rand_chacha::rand_core::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::card::{
    validate_board, Card, ACTION_PASS, KINGDOM_1_BOARD, NUM_ACTIONS, NUM_PILES,
};
use crate::state::{
    GainDestination, GainFilter, GameOutcome, GameState, PendingEffect, Phase, PlayerState, Winner,
    DEFAULT_MAX_TURNS_PER_PLAYER,
};

/// Deterministic SplitMix64 mixing so nearby seeds and (seat, shuffle_count) tuples
/// produce completely independent ChaCha8 streams across all platforms.
#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn shuffle_seed(game_seed: u64, seat: usize, shuffle_count: u64) -> u64 {
    let s1 = splitmix64(game_seed ^ ((seat as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93)));
    splitmix64(s1 ^ shuffle_count.wrapping_mul(0xA076_1D64_78BD_642F))
}

/// Portable, version-independent unbiased Fisher-Yates shuffle using ChaCha8Rng.
fn shuffle_cards(cards: &mut [Card], seed: u64) {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let n = cards.len();
    for i in (1..n).rev() {
        let bound = (i + 1) as u64;
        let threshold = u64::MAX - (u64::MAX % bound);
        let j = loop {
            let r = rng.next_u64();
            if r < threshold {
                break (r % bound) as usize;
            }
        };
        cards.swap(i, j);
    }
}

#[inline]
fn remove_from_pair(cards: [Card; 2], count: u8, target: Card) -> ([Card; 2], u8) {
    debug_assert!(count == 1 || count == 2);
    if count == 1 {
        debug_assert_eq!(cards[0], target);
        ([Card::Copper, Card::Copper], 0)
    } else if cards[0] == target {
        ([cards[1], Card::Copper], 1)
    } else {
        debug_assert_eq!(cards[1], target);
        ([cards[0], Card::Copper], 1)
    }
}

impl GameState {
    /// Creates a new Kingdom #1 2-player game with ordinary starting decks (7 Copper, 3 Estate).
    pub fn new(seed: u64) -> Self {
        Self::new_with_cap(seed, DEFAULT_MAX_TURNS_PER_PLAYER)
    }

    pub fn new_with_cap(seed: u64, max_turns_per_player: u16) -> Self {
        Self::new_with_board(KINGDOM_1_BOARD, seed, max_turns_per_player)
    }

    /// Creates a new 2-player game on any validated 17-pile `board`.
    pub fn new_with_board(
        board: [Card; NUM_PILES],
        seed: u64,
        max_turns_per_player: u16,
    ) -> Self {
        debug_assert!(validate_board(&board).is_ok(), "Invalid board: {:?}", board);
        let mut supply = [0u8; NUM_PILES];
        for (slot, &card) in board.iter().enumerate() {
            supply[slot] = card.initial_supply_2p();
        }

        let mut state = GameState {
            seed,
            board,
            shuffle_counts: [0, 0],
            supply,
            trash: Vec::with_capacity(32),
            players: [PlayerState::new_empty(), PlayerState::new_empty()],
            turn_player: 0,
            active_seat: 0,
            phase: Phase::Action,
            actions: 1,
            buys: 1,
            coins: 0,
            merchant_bonus: 0,
            silver_played_this_turn: false,
            pending: Vec::with_capacity(8),
            turns_taken: [0, 0],
            turn_number: 1,
            decision_count: 0,
            max_turns_per_player,
            outcome: None,
            action_log: Vec::with_capacity(160),
        };

        for seat in 0..2 {
            let mut starting = Vec::with_capacity(10);
            for _ in 0..7 {
                starting.push(Card::Copper);
            }
            for _ in 0..3 {
                starting.push(Card::Estate);
            }
            state.players[seat].discard = starting;
            state.draw_cards(seat, 5);
        }

        state.advance_automatic();
        state
    }

    /// Exploring-starts constructor on Kingdom #1.
    pub fn new_with_random_opening(seed: u64, max_turns_per_player: u16) -> Self {
        Self::new_with_board_random_opening(KINGDOM_1_BOARD, seed, max_turns_per_player)
    }

    /// Exploring-starts constructor on any 17-pile `board`: starts from ordinary decks and executes
    /// 2 uniform random legal opening buys per seat (excluding Copper and Curse) before Turn 3 begins.
    pub fn new_with_board_random_opening(
        board: [Card; NUM_PILES],
        seed: u64,
        max_turns_per_player: u16,
    ) -> Self {
        let mut state = Self::new_with_board(board, seed, max_turns_per_player);
        let mut rng = ChaCha8Rng::seed_from_u64(splitmix64(seed ^ 0x4F50_454E_494E_4753));

        while !state.is_over() && (state.turns_taken[0] < 2 || state.turns_taken[1] < 2) {
            let mask = state.legal_action_mask();
            let action = if state.phase == Phase::Buy && state.pending.is_empty() {
                let mut choices: Vec<usize> = Vec::with_capacity(NUM_PILES);
                for slot in 0..NUM_PILES {
                    let card = state.board[slot];
                    if mask[slot] && card != Card::Copper && card != Card::Curse {
                        choices.push(slot);
                    }
                }
                if choices.is_empty() {
                    ACTION_PASS
                } else {
                    let pick = (rng.next_u64() as usize) % choices.len();
                    choices[pick]
                }
            } else {
                ACTION_PASS
            };
            state
                .step(action)
                .expect("Random opening step must be legal");
        }

        state
    }

    /// Replays a Kingdom #1 game from `seed` and an exact sequence of `actions`.
    pub fn replay(seed: u64, max_turns_per_player: u16, actions: &[u8]) -> Result<Self, String> {
        Self::replay_with_board(KINGDOM_1_BOARD, seed, max_turns_per_player, actions)
    }

    /// Replays a game on `board` from `seed` and an exact sequence of `actions`.
    pub fn replay_with_board(
        board: [Card; NUM_PILES],
        seed: u64,
        max_turns_per_player: u16,
        actions: &[u8],
    ) -> Result<Self, String> {
        let mut state = Self::new_with_board(board, seed, max_turns_per_player);
        for (idx, &a) in actions.iter().enumerate() {
            state
                .step(a as usize)
                .map_err(|e| format!("Replay failed at step {} (action {}): {}", idx, a, e))?;
        }
        Ok(state)
    }

    #[inline]
    fn can_gain_slot(&self, slot: usize, max_cost: u16, filter: GainFilter) -> bool {
        if self.supply[slot] == 0 {
            return false;
        }
        let card = self.board[slot];
        if card.cost() > max_cost {
            return false;
        }
        match filter {
            GainFilter::Any => true,
            GainFilter::TreasureOnly => card.is_treasure(),
        }
    }

    /// Returns a boolean mask over the 18 actions (0..17 = active board pile slot, 17 = Pass/Done).
    pub fn legal_action_mask(&self) -> [bool; NUM_ACTIONS] {
        let mut mask = [false; NUM_ACTIONS];
        if self.is_over() {
            return mask;
        }

        if let Some(&effect) = self.pending.last() {
            let p = &self.players[effect.seat()];
            match effect {
                PendingEffect::ChapelTrash { remaining, .. } => {
                    if remaining > 0 {
                        for &c in &p.hand {
                            if let Some(slot) = self.slot_of(c) {
                                mask[slot] = true;
                            }
                        }
                    }
                    mask[ACTION_PASS] = true;
                }
                PendingEffect::CellarDiscard { .. } => {
                    for &c in &p.hand {
                        if let Some(slot) = self.slot_of(c) {
                            mask[slot] = true;
                        }
                    }
                    mask[ACTION_PASS] = true;
                }
                PendingEffect::HarbingerTopdeck { .. } => {
                    for &c in &p.discard {
                        if let Some(slot) = self.slot_of(c) {
                            mask[slot] = true;
                        }
                    }
                    mask[ACTION_PASS] = true;
                }
                PendingEffect::VassalPlay { card, .. } => {
                    if let Some(slot) = self.slot_of(card) {
                        mask[slot] = true;
                    }
                    mask[ACTION_PASS] = true;
                }
                PendingEffect::PoacherDiscard { remaining, .. } => {
                    if remaining > 0 {
                        for &c in &p.hand {
                            if let Some(slot) = self.slot_of(c) {
                                mask[slot] = true;
                            }
                        }
                    }
                }
                PendingEffect::GainCard {
                    max_cost, filter, ..
                } => {
                    for slot in 0..NUM_PILES {
                        if self.can_gain_slot(slot, max_cost, filter) {
                            mask[slot] = true;
                        }
                    }
                }
                PendingEffect::MoneylenderTrash { .. } => {
                    if p.hand.contains(&Card::Copper) {
                        if let Some(slot) = self.slot_of(Card::Copper) {
                            mask[slot] = true;
                        }
                    }
                    mask[ACTION_PASS] = true;
                }
                PendingEffect::RemodelTrash { .. } | PendingEffect::ArtisanTopdeck { .. } => {
                    for &c in &p.hand {
                        if let Some(slot) = self.slot_of(c) {
                            mask[slot] = true;
                        }
                    }
                }
                PendingEffect::MineTrash { .. } => {
                    for &c in &p.hand {
                        if c.is_treasure() {
                            if let Some(slot) = self.slot_of(c) {
                                mask[slot] = true;
                            }
                        }
                    }
                    mask[ACTION_PASS] = true;
                }
                PendingEffect::ThroneRoomChoose { .. } => {
                    for &c in &p.hand {
                        if c.is_action() {
                            if let Some(slot) = self.slot_of(c) {
                                mask[slot] = true;
                            }
                        }
                    }
                    mask[ACTION_PASS] = true;
                }
                PendingEffect::LibraryPrompt { drawn_action, .. } => {
                    if let Some(slot) = self.slot_of(drawn_action) {
                        mask[slot] = true;
                    }
                    mask[ACTION_PASS] = true;
                }
                PendingEffect::SentryTrash { cards, count, .. }
                | PendingEffect::SentryDiscard { cards, count, .. } => {
                    for &c in cards.iter().take(count as usize) {
                        if let Some(slot) = self.slot_of(c) {
                            mask[slot] = true;
                        }
                    }
                    mask[ACTION_PASS] = true;
                }
                PendingEffect::SentryOrder { cards, .. }
                | PendingEffect::BanditChooseTrash { cards, .. } => {
                    for &c in &cards {
                        if let Some(slot) = self.slot_of(c) {
                            mask[slot] = true;
                        }
                    }
                }
                PendingEffect::MoatReact { .. } => {
                    if p.hand.contains(&Card::Moat) {
                        if let Some(slot) = self.slot_of(Card::Moat) {
                            mask[slot] = true;
                        }
                    }
                    mask[ACTION_PASS] = true;
                }
                PendingEffect::MilitiaDiscard { .. } => {
                    if p.hand.len() > 3 {
                        for &c in &p.hand {
                            if let Some(slot) = self.slot_of(c) {
                                mask[slot] = true;
                            }
                        }
                    }
                }
                PendingEffect::BureaucratTopdeck { .. } => {
                    for &c in &p.hand {
                        if c.is_victory() {
                            if let Some(slot) = self.slot_of(c) {
                                mask[slot] = true;
                            }
                        }
                    }
                }
                PendingEffect::ReplayAction { .. } => {}
            }
            return mask;
        }

        let p = &self.players[self.active_seat];
        match self.phase {
            Phase::Action => {
                if self.actions > 0 {
                    for &c in &p.hand {
                        if c.is_action() {
                            if let Some(slot) = self.slot_of(c) {
                                mask[slot] = true;
                            }
                        }
                    }
                }
                mask[ACTION_PASS] = true;
            }
            Phase::Buy => {
                if self.buys > 0 {
                    for slot in 0..NUM_PILES {
                        if self.supply[slot] > 0 && self.board[slot].cost() <= self.coins {
                            mask[slot] = true;
                        }
                    }
                }
                mask[ACTION_PASS] = true;
            }
        }
        mask
    }

    /// Applies one legal action (0..18) for `active_seat`, then resolves all automatic transitions.
    pub fn step(&mut self, action: usize) -> Result<(), String> {
        if self.is_over() {
            return Err("Game is already over".to_string());
        }
        if action >= NUM_ACTIONS {
            return Err(format!("Action {} out of range (0..{})", action, NUM_ACTIONS));
        }
        let mask = self.legal_action_mask();
        if !mask[action] {
            return Err(format!(
                "Illegal action {} ({}) for seat {} in phase {:?}, pending {:?}",
                action,
                self.action_name(action),
                self.active_seat,
                self.phase,
                self.pending.last()
            ));
        }

        self.action_log.push(action as u8);
        self.decision_count += 1;

        let seat = self.active_seat;

        if let Some(effect) = self.pending.pop() {
            debug_assert_eq!(effect.seat(), seat);
            self.apply_pending_choice(seat, effect, action);
        } else {
            debug_assert_eq!(seat, self.turn_player);
            match self.phase {
                Phase::Action => {
                    if action == ACTION_PASS {
                        self.enter_buy_phase();
                    } else {
                        let card = self.board[action];
                        self.remove_one_from_hand(seat, card);
                        self.players[seat].in_play.push(card);
                        self.actions -= 1;
                        self.resolve_action_card(seat, card);
                    }
                }
                Phase::Buy => {
                    if action == ACTION_PASS {
                        self.end_turn_cleanup();
                    } else {
                        let card = self.board[action];
                        self.supply[action] -= 1;
                        self.coins -= card.cost();
                        self.buys -= 1;
                        self.players[seat].discard.push(card);
                    }
                }
            }
        }

        self.advance_automatic();
        Ok(())
    }

    fn apply_pending_choice(&mut self, seat: usize, effect: PendingEffect, action: usize) {
        match effect {
            PendingEffect::ChapelTrash { remaining, .. } => {
                if action != ACTION_PASS {
                    let card = self.board[action];
                    self.remove_one_from_hand(seat, card);
                    self.trash.push(card);
                    let next_rem = remaining - 1;
                    if next_rem > 0 && !self.players[seat].hand.is_empty() {
                        self.pending.push(PendingEffect::ChapelTrash {
                            seat,
                            remaining: next_rem,
                        });
                    }
                }
            }
            PendingEffect::CellarDiscard { discarded, .. } => {
                if action == ACTION_PASS {
                    if discarded > 0 {
                        self.draw_cards(seat, discarded as usize);
                    }
                } else {
                    let card = self.board[action];
                    self.remove_one_from_hand(seat, card);
                    self.players[seat].discard.push(card);
                    let next_disc = discarded + 1;
                    if self.players[seat].hand.is_empty() {
                        self.draw_cards(seat, next_disc as usize);
                    } else {
                        self.pending.push(PendingEffect::CellarDiscard {
                            seat,
                            discarded: next_disc,
                        });
                    }
                }
            }
            PendingEffect::HarbingerTopdeck { .. } => {
                if action != ACTION_PASS {
                    let card = self.board[action];
                    let discard = &mut self.players[seat].discard;
                    let pos = discard
                        .iter()
                        .position(|&c| c == card)
                        .expect("Harbinger card must exist in discard");
                    discard.remove(pos);
                    self.players[seat].draw.push(card);
                    self.players[seat].known_top_count += 1;
                }
            }
            PendingEffect::VassalPlay { card, .. } => {
                if action != ACTION_PASS {
                    let popped = self.players[seat].discard.pop();
                    debug_assert_eq!(popped, Some(card));
                    self.players[seat].in_play.push(card);
                    self.resolve_action_card(seat, card);
                }
            }
            PendingEffect::PoacherDiscard { remaining, .. } => {
                let card = self.board[action];
                self.remove_one_from_hand(seat, card);
                self.players[seat].discard.push(card);
                let next_rem = remaining - 1;
                if next_rem > 0 && !self.players[seat].hand.is_empty() {
                    self.pending.push(PendingEffect::PoacherDiscard {
                        seat,
                        remaining: next_rem,
                    });
                }
            }
            PendingEffect::GainCard { dest, .. } => {
                let card = self.board[action];
                self.supply[action] -= 1;
                match dest {
                    GainDestination::Discard => self.players[seat].discard.push(card),
                    GainDestination::Hand => self.players[seat].hand.push(card),
                }
            }
            PendingEffect::MoneylenderTrash { .. } => {
                if action != ACTION_PASS {
                    debug_assert_eq!(self.board[action], Card::Copper);
                    self.remove_one_from_hand(seat, Card::Copper);
                    self.trash.push(Card::Copper);
                    self.coins += 3;
                }
            }
            PendingEffect::RemodelTrash { .. } => {
                let card = self.board[action];
                self.remove_one_from_hand(seat, card);
                self.trash.push(card);
                let max_cost = card.cost() + 2;
                if (0..NUM_PILES).any(|s| self.can_gain_slot(s, max_cost, GainFilter::Any)) {
                    self.pending.push(PendingEffect::GainCard {
                        seat,
                        max_cost,
                        filter: GainFilter::Any,
                        dest: GainDestination::Discard,
                    });
                }
            }
            PendingEffect::MineTrash { .. } => {
                if action != ACTION_PASS {
                    let card = self.board[action];
                    debug_assert!(card.is_treasure());
                    self.remove_one_from_hand(seat, card);
                    self.trash.push(card);
                    let max_cost = card.cost() + 3;
                    if (0..NUM_PILES)
                        .any(|s| self.can_gain_slot(s, max_cost, GainFilter::TreasureOnly))
                    {
                        self.pending.push(PendingEffect::GainCard {
                            seat,
                            max_cost,
                            filter: GainFilter::TreasureOnly,
                            dest: GainDestination::Hand,
                        });
                    }
                }
            }
            PendingEffect::ArtisanTopdeck { .. } => {
                let card = self.board[action];
                self.remove_one_from_hand(seat, card);
                self.players[seat].draw.push(card);
                self.players[seat].known_top_count += 1;
            }
            PendingEffect::ThroneRoomChoose { .. } => {
                if action != ACTION_PASS {
                    let card = self.board[action];
                    debug_assert!(card.is_action());
                    self.remove_one_from_hand(seat, card);
                    self.players[seat].in_play.push(card);
                    // Push ReplayAction underneath play #1's sub-prompts on the LIFO stack.
                    self.pending.push(PendingEffect::ReplayAction { seat, card });
                    self.resolve_action_card(seat, card);
                }
            }
            PendingEffect::LibraryPrompt { drawn_action, .. } => {
                if action != ACTION_PASS {
                    // Keep drawn Action in hand.
                    self.players[seat].hand.push(drawn_action);
                } else {
                    // Set aside drawn Action until Library finishes.
                    self.players[seat].set_aside.push(drawn_action);
                }
                self.continue_library(seat);
            }
            PendingEffect::SentryTrash { cards, count, .. } => {
                if action == ACTION_PASS {
                    self.pending.push(PendingEffect::SentryDiscard {
                        seat,
                        cards,
                        count,
                    });
                } else {
                    let card = self.board[action];
                    self.trash.push(card);
                    let (rem_cards, rem_count) = remove_from_pair(cards, count, card);
                    if rem_count > 0 {
                        self.pending.push(PendingEffect::SentryTrash {
                            seat,
                            cards: rem_cards,
                            count: rem_count,
                        });
                    }
                }
            }
            PendingEffect::SentryDiscard { cards, count, .. } => {
                if action == ACTION_PASS {
                    if count == 1 {
                        self.players[seat].draw.push(cards[0]);
                        self.players[seat].known_top_count += 1;
                    } else if count == 2 {
                        if cards[0] == cards[1] {
                            self.players[seat].draw.push(cards[1]);
                            self.players[seat].draw.push(cards[0]);
                            self.players[seat].known_top_count += 2;
                        } else {
                            self.pending.push(PendingEffect::SentryOrder { seat, cards });
                        }
                    }
                } else {
                    let card = self.board[action];
                    self.players[seat].discard.push(card);
                    let (rem_cards, rem_count) = remove_from_pair(cards, count, card);
                    if rem_count > 0 {
                        self.pending.push(PendingEffect::SentryDiscard {
                            seat,
                            cards: rem_cards,
                            count: rem_count,
                        });
                    }
                }
            }
            PendingEffect::SentryOrder { cards, .. } => {
                let top_card = self.board[action];
                let second_card = if cards[0] == top_card {
                    cards[1]
                } else {
                    debug_assert_eq!(cards[1], top_card);
                    cards[0]
                };
                // Back (`last()`) of `draw` is drawn first, so push `second_card` then `top_card`.
                self.players[seat].draw.push(second_card);
                self.players[seat].draw.push(top_card);
                self.players[seat].known_top_count += 2;
            }
            PendingEffect::MoatReact {
                attacker,
                attack_card,
                ..
            } => {
                if action == ACTION_PASS {
                    // Defender declined to reveal Moat -> resolve the Attack against `seat`.
                    self.apply_attack(attacker, seat, attack_card);
                }
                // Otherwise Moat was revealed from hand -> Attack is blocked.
            }
            PendingEffect::MilitiaDiscard { .. } => {
                let card = self.board[action];
                self.remove_one_from_hand(seat, card);
                self.players[seat].discard.push(card);
                if self.players[seat].hand.len() > 3 {
                    self.pending.push(PendingEffect::MilitiaDiscard { seat });
                }
            }
            PendingEffect::BureaucratTopdeck { .. } => {
                let card = self.board[action];
                debug_assert!(card.is_victory());
                self.remove_one_from_hand(seat, card);
                self.players[seat].draw.push(card);
                self.players[seat].known_top_count += 1;
            }
            PendingEffect::BanditChooseTrash { cards, .. } => {
                let trashed = self.board[action];
                let discarded = if cards[0] == trashed {
                    cards[1]
                } else {
                    debug_assert_eq!(cards[1], trashed);
                    cards[0]
                };
                self.trash.push(trashed);
                self.players[seat].discard.push(discarded);
            }
            PendingEffect::ReplayAction { .. } => {
                unreachable!("ReplayAction is auto-resolved inside advance_automatic");
            }
        }
    }

    fn trigger_attack(&mut self, attacker: usize, attack_card: Card) {
        let defender = 1 - attacker;
        if self.players[defender].hand.contains(&Card::Moat) {
            self.pending.push(PendingEffect::MoatReact {
                seat: defender,
                attacker,
                attack_card,
            });
        } else {
            self.apply_attack(attacker, defender, attack_card);
        }
    }

    fn apply_attack(&mut self, _attacker: usize, defender: usize, attack_card: Card) {
        match attack_card {
            Card::Militia => {
                if self.players[defender].hand.len() > 3 {
                    self.pending
                        .push(PendingEffect::MilitiaDiscard { seat: defender });
                }
            }
            Card::Witch => {
                if let Some(c_slot) = self.slot_of(Card::Curse) {
                    if self.supply[c_slot] > 0 {
                        self.supply[c_slot] -= 1;
                        self.players[defender].discard.push(Card::Curse);
                    }
                }
            }
            Card::Bureaucrat => {
                let mut first_v: Option<Card> = None;
                let mut distinct_victories = 0usize;
                for &c in &self.players[defender].hand {
                    if c.is_victory() {
                        match first_v {
                            None => {
                                first_v = Some(c);
                                distinct_victories = 1;
                            }
                            Some(prev) if prev != c => {
                                distinct_victories = 2;
                                break;
                            }
                            _ => {}
                        }
                    }
                }
                if distinct_victories == 1 {
                    let v = first_v.unwrap();
                    self.remove_one_from_hand(defender, v);
                    self.players[defender].draw.push(v);
                    self.players[defender].known_top_count += 1;
                } else if distinct_victories >= 2 {
                    self.pending
                        .push(PendingEffect::BureaucratTopdeck { seat: defender });
                }
            }
            Card::Bandit => {
                let c0 = self.pop_top_of_deck(defender);
                let c1 = self.pop_top_of_deck(defender);
                let is_trashable = |c: Card| c.is_treasure() && c != Card::Copper;
                match (c0, c1) {
                    (None, None) => {}
                    (Some(a), None) | (None, Some(a)) => {
                        if is_trashable(a) {
                            self.trash.push(a);
                        } else {
                            self.players[defender].discard.push(a);
                        }
                    }
                    (Some(a), Some(b)) => match (is_trashable(a), is_trashable(b)) {
                        (false, false) => {
                            self.players[defender].discard.push(a);
                            self.players[defender].discard.push(b);
                        }
                        (true, false) => {
                            self.trash.push(a);
                            self.players[defender].discard.push(b);
                        }
                        (false, true) => {
                            self.trash.push(b);
                            self.players[defender].discard.push(a);
                        }
                        (true, true) => {
                            if a == b {
                                self.trash.push(a);
                                self.players[defender].discard.push(b);
                            } else {
                                self.pending.push(PendingEffect::BanditChooseTrash {
                                    seat: defender,
                                    cards: [a, b],
                                });
                            }
                        }
                    },
                }
            }
            _ => unreachable!("Non-attack card passed to apply_attack: {:?}", attack_card),
        }
    }

    fn continue_library(&mut self, seat: usize) {
        while self.players[seat].hand.len() < 7 {
            match self.pop_top_of_deck(seat) {
                None => break,
                Some(c) => {
                    if c.is_action() {
                        self.pending.push(PendingEffect::LibraryPrompt {
                            seat,
                            drawn_action: c,
                        });
                        return;
                    } else {
                        self.players[seat].hand.push(c);
                    }
                }
            }
        }
        let mut aside = std::mem::take(&mut self.players[seat].set_aside);
        self.players[seat].discard.append(&mut aside);
    }

    fn resolve_action_card(&mut self, seat: usize, card: Card) {
        match card {
            Card::Chapel => {
                if !self.players[seat].hand.is_empty() {
                    self.pending
                        .push(PendingEffect::ChapelTrash { seat, remaining: 4 });
                }
            }
            Card::Cellar => {
                self.actions += 1;
                if !self.players[seat].hand.is_empty() {
                    self.pending
                        .push(PendingEffect::CellarDiscard { seat, discarded: 0 });
                }
            }
            Card::Festival => {
                self.actions += 2;
                self.buys += 1;
                self.coins += 2;
            }
            Card::Harbinger => {
                self.draw_cards(seat, 1);
                self.actions += 1;
                if !self.players[seat].discard.is_empty() {
                    self.pending.push(PendingEffect::HarbingerTopdeck { seat });
                }
            }
            Card::Merchant => {
                self.draw_cards(seat, 1);
                self.actions += 1;
                if !self.silver_played_this_turn {
                    self.merchant_bonus += 1;
                }
            }
            Card::Vassal => {
                self.coins += 2;
                if let Some(top) = self.pop_top_of_deck(seat) {
                    self.players[seat].discard.push(top);
                    if top.is_action() {
                        self.pending
                            .push(PendingEffect::VassalPlay { seat, card: top });
                    }
                }
            }
            Card::Village => {
                self.draw_cards(seat, 1);
                self.actions += 2;
            }
            Card::Poacher => {
                self.draw_cards(seat, 1);
                self.actions += 1;
                self.coins += 1;
                let empty = self.empty_supply_piles();
                if empty > 0 && !self.players[seat].hand.is_empty() {
                    self.pending.push(PendingEffect::PoacherDiscard {
                        seat,
                        remaining: empty,
                    });
                }
            }
            Card::Smithy => {
                self.draw_cards(seat, 3);
            }
            Card::Market => {
                self.draw_cards(seat, 1);
                self.actions += 1;
                self.buys += 1;
                self.coins += 1;
            }
            Card::Workshop => {
                if (0..NUM_PILES).any(|s| self.can_gain_slot(s, 4, GainFilter::Any)) {
                    self.pending.push(PendingEffect::GainCard {
                        seat,
                        max_cost: 4,
                        filter: GainFilter::Any,
                        dest: GainDestination::Discard,
                    });
                }
            }
            Card::Moat => {
                self.draw_cards(seat, 2);
            }
            Card::Bureaucrat => {
                if let Some(s_slot) = self.slot_of(Card::Silver) {
                    if self.supply[s_slot] > 0 {
                        self.supply[s_slot] -= 1;
                        self.players[seat].draw.push(Card::Silver);
                        self.players[seat].known_top_count += 1;
                    }
                }
                self.trigger_attack(seat, Card::Bureaucrat);
            }
            Card::Militia => {
                self.coins += 2;
                self.trigger_attack(seat, Card::Militia);
            }
            Card::Moneylender => {
                if self.players[seat].hand.contains(&Card::Copper) {
                    self.pending.push(PendingEffect::MoneylenderTrash { seat });
                }
            }
            Card::Remodel => {
                if !self.players[seat].hand.is_empty() {
                    self.pending.push(PendingEffect::RemodelTrash { seat });
                }
            }
            Card::ThroneRoom => {
                if self.players[seat].hand.iter().any(|c| c.is_action()) {
                    self.pending.push(PendingEffect::ThroneRoomChoose { seat });
                }
            }
            Card::Bandit => {
                if let Some(g_slot) = self.slot_of(Card::Gold) {
                    if self.supply[g_slot] > 0 {
                        self.supply[g_slot] -= 1;
                        self.players[seat].discard.push(Card::Gold);
                    }
                }
                self.trigger_attack(seat, Card::Bandit);
            }
            Card::CouncilRoom => {
                self.draw_cards(seat, 4);
                self.buys += 1;
                self.draw_cards(1 - seat, 1);
            }
            Card::Laboratory => {
                self.draw_cards(seat, 2);
                self.actions += 1;
            }
            Card::Library => {
                self.continue_library(seat);
            }
            Card::Mine => {
                if self.players[seat].hand.iter().any(|c| c.is_treasure()) {
                    self.pending.push(PendingEffect::MineTrash { seat });
                }
            }
            Card::Sentry => {
                self.draw_cards(seat, 1);
                self.actions += 1;
                let c0 = self.pop_top_of_deck(seat);
                let c1 = self.pop_top_of_deck(seat);
                match (c0, c1) {
                    (Some(a), Some(b)) => {
                        self.pending.push(PendingEffect::SentryTrash {
                            seat,
                            cards: [a, b],
                            count: 2,
                        });
                    }
                    (Some(a), None) => {
                        self.pending.push(PendingEffect::SentryTrash {
                            seat,
                            cards: [a, Card::Copper],
                            count: 1,
                        });
                    }
                    _ => {}
                }
            }
            Card::Witch => {
                self.draw_cards(seat, 2);
                self.trigger_attack(seat, Card::Witch);
            }
            Card::Artisan => {
                // Push ArtisanTopdeck underneath GainCard on the LIFO stack.
                self.pending.push(PendingEffect::ArtisanTopdeck { seat });
                if (0..NUM_PILES).any(|s| self.can_gain_slot(s, 5, GainFilter::Any)) {
                    self.pending.push(PendingEffect::GainCard {
                        seat,
                        max_cost: 5,
                        filter: GainFilter::Any,
                        dest: GainDestination::Hand,
                    });
                }
            }
            _ => unreachable!("Only Action cards can be resolved as Actions: {:?}", card),
        }
    }

    /// Advances automatic phase/turn/pending transitions until either a real decision is required or the game ends.
    pub fn advance_automatic(&mut self) {
        while !self.is_over() {
            if let Some(&effect) = self.pending.last() {
                let eff_seat = effect.seat();
                self.active_seat = eff_seat;

                if let PendingEffect::ReplayAction { seat, card } = effect {
                    self.pending.pop();
                    self.resolve_action_card(seat, card);
                    continue;
                }

                let p = &self.players[eff_seat];
                let should_pop = match effect {
                    PendingEffect::ChapelTrash { remaining, .. } => {
                        remaining == 0 || p.hand.is_empty()
                    }
                    PendingEffect::CellarDiscard { discarded, .. } => {
                        if p.hand.is_empty() {
                            self.pending.pop();
                            if discarded > 0 {
                                self.draw_cards(eff_seat, discarded as usize);
                            }
                            continue;
                        }
                        false
                    }
                    PendingEffect::HarbingerTopdeck { .. } => p.discard.is_empty(),
                    PendingEffect::VassalPlay { .. } => false,
                    PendingEffect::PoacherDiscard { remaining, .. } => {
                        remaining == 0 || p.hand.is_empty()
                    }
                    PendingEffect::GainCard {
                        max_cost, filter, ..
                    } => !(0..NUM_PILES).any(|s| self.can_gain_slot(s, max_cost, filter)),
                    PendingEffect::MoneylenderTrash { .. } => !p.hand.contains(&Card::Copper),
                    PendingEffect::RemodelTrash { .. } | PendingEffect::ArtisanTopdeck { .. } => {
                        p.hand.is_empty()
                    }
                    PendingEffect::MineTrash { .. } => !p.hand.iter().any(|c| c.is_treasure()),
                    PendingEffect::ThroneRoomChoose { .. } => !p.hand.iter().any(|c| c.is_action()),
                    PendingEffect::LibraryPrompt { .. } => false,
                    PendingEffect::SentryTrash { count, .. }
                    | PendingEffect::SentryDiscard { count, .. } => count == 0,
                    PendingEffect::SentryOrder { .. } | PendingEffect::BanditChooseTrash { .. } => {
                        false
                    }
                    PendingEffect::MoatReact { .. } => !p.hand.contains(&Card::Moat),
                    PendingEffect::MilitiaDiscard { .. } => p.hand.len() <= 3,
                    PendingEffect::BureaucratTopdeck { .. } => {
                        !p.hand.iter().any(|c| c.is_victory())
                    }
                    PendingEffect::ReplayAction { .. } => unreachable!(),
                };
                if should_pop {
                    self.pending.pop();
                    continue;
                }
                return;
            }

            // No pending effects remain: control always belongs to `turn_player`.
            self.active_seat = self.turn_player;

            match self.phase {
                Phase::Action => {
                    let has_playable_action = self.actions > 0
                        && self.players[self.active_seat]
                            .hand
                            .iter()
                            .any(|c| c.is_action());
                    if has_playable_action {
                        return;
                    }
                    self.enter_buy_phase();
                }
                Phase::Buy => {
                    let can_buy_anything = self.buys > 0
                        && (0..NUM_PILES)
                            .any(|s| self.supply[s] > 0 && self.board[s].cost() <= self.coins);
                    if can_buy_anything {
                        return;
                    }
                    self.end_turn_cleanup();
                }
            }
        }
    }

    /// Pilot rule simplification: auto-play all Treasures on entering the Buy phase.
    fn enter_buy_phase(&mut self) {
        self.phase = Phase::Buy;
        let seat = self.turn_player;

        let mut remaining_hand = Vec::with_capacity(self.players[seat].hand.len());
        let mut treasures = Vec::new();
        for c in self.players[seat].hand.drain(..) {
            if c.is_treasure() {
                treasures.push(c);
            } else {
                remaining_hand.push(c);
            }
        }
        self.players[seat].hand = remaining_hand;

        for c in treasures {
            self.players[seat].in_play.push(c);
            self.coins += c.treasure_value();
            if c == Card::Silver && !self.silver_played_this_turn {
                self.silver_played_this_turn = true;
                self.coins += self.merchant_bonus;
            }
        }
    }

    fn end_turn_cleanup(&mut self) {
        let seat = self.turn_player;
        debug_assert!(self.pending.is_empty());
        debug_assert!(self.players[seat].set_aside.is_empty());
        self.turns_taken[seat] += 1;

        let p = &mut self.players[seat];
        p.discard.append(&mut p.in_play);
        p.discard.append(&mut p.hand);
        self.draw_cards(seat, 5);

        // End-of-turn game-over check: Province pile empty OR >= 3 Supply piles empty.
        if self.supply_of(Card::Province) == 0 || self.empty_supply_piles() >= 3 {
            let vp = [self.player_vp(0), self.player_vp(1)];
            let winner = if vp[0] > vp[1] {
                Winner::Seat(0)
            } else if vp[1] > vp[0] {
                Winner::Seat(1)
            } else if self.turns_taken[0] < self.turns_taken[1] {
                Winner::Seat(0)
            } else if self.turns_taken[1] < self.turns_taken[0] {
                Winner::Seat(1)
            } else {
                Winner::Draw
            };
            self.outcome = Some(GameOutcome::Natural {
                winner,
                vp,
                turns_taken: self.turns_taken,
            });
            return;
        }

        // Advance turn ownership and reset per-turn resources before checking the safety cap.
        self.turn_player = 1 - seat;
        self.active_seat = self.turn_player;
        if self.turn_player == 0 {
            self.turn_number += 1;
        }
        self.phase = Phase::Action;
        self.actions = 1;
        self.buys = 1;
        self.coins = 0;
        self.merchant_bonus = 0;
        self.silver_played_this_turn = false;

        if self.max_turns_per_player > 0
            && self.turns_taken[0] >= self.max_turns_per_player
            && self.turns_taken[1] >= self.max_turns_per_player
        {
            let vp = [self.player_vp(0), self.player_vp(1)];
            self.outcome = Some(GameOutcome::Truncated {
                vp,
                turns_taken: self.turns_taken,
            });
            return;
        }
    }

    fn remove_one_from_hand(&mut self, seat: usize, card: Card) {
        let hand = &mut self.players[seat].hand;
        let pos = hand
            .iter()
            .position(|&c| c == card)
            .expect("Card must exist in hand");
        hand.remove(pos);
    }

    pub fn draw_cards(&mut self, seat: usize, count: usize) {
        for _ in 0..count {
            if let Some(c) = self.pop_top_of_deck(seat) {
                self.players[seat].hand.push(c);
            } else {
                break;
            }
        }
    }

    fn pop_top_of_deck(&mut self, seat: usize) -> Option<Card> {
        if self.players[seat].draw.is_empty() {
            if self.players[seat].discard.is_empty() {
                return None;
            }
            let s_seed = shuffle_seed(self.seed, seat, self.shuffle_counts[seat]);
            self.shuffle_counts[seat] += 1;

            let p = &mut self.players[seat];
            std::mem::swap(&mut p.draw, &mut p.discard);
            shuffle_cards(&mut p.draw, s_seed);
            p.known_top_count = 0;
        }

        let p = &mut self.players[seat];
        let card = p.draw.pop()?;
        p.known_top_count = p.known_top_count.saturating_sub(1);
        Some(card)
    }
}

/// Vectorized batch of independent games (Rust helper).
pub struct VecEnv {
    pub envs: Vec<GameState>,
    pub board: [Card; NUM_PILES],
    pub max_turns_per_player: u16,
}

impl VecEnv {
    pub fn new(seeds: &[u64], max_turns_per_player: u16) -> Self {
        Self::new_with_board(KINGDOM_1_BOARD, seeds, max_turns_per_player)
    }

    pub fn new_with_board(
        board: [Card; NUM_PILES],
        seeds: &[u64],
        max_turns_per_player: u16,
    ) -> Self {
        let envs = seeds
            .iter()
            .map(|&s| GameState::new_with_board(board, s, max_turns_per_player))
            .collect();
        Self {
            envs,
            board,
            max_turns_per_player,
        }
    }

    pub fn len(&self) -> usize {
        self.envs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.envs.is_empty()
    }

    pub fn reset_env(&mut self, idx: usize, seed: u64) {
        self.envs[idx] = GameState::new_with_board(self.board, seed, self.max_turns_per_player);
    }
}
