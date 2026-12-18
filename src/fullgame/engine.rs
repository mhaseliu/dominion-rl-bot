use std::cmp::Reverse;
use std::collections::BTreeSet;

use rand_chacha::rand_core::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::fullgame::cards::CardId;
use crate::fullgame::state::{
    DecisionPrompt, FullGameState, GainDestination, GameOutcome, LogEntry, PendingStep, Phase,
    PlayerCommand, PlayerScore, PlayerState, PromptOption, SupplyFilter, SupplyPile,
    DEFAULT_MAX_TURNS_PER_PLAYER,
};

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

fn shuffle_cards(cards: &mut [CardId], seed: u64) {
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

/// Deterministically picks 10 random Kingdom cards from Base Set 2E, sorted by (cost, name).
pub fn random_kingdom(seed: u64) -> Vec<CardId> {
    let mut pool = CardId::BASE2E_KINGDOM.to_vec();
    shuffle_cards(&mut pool, splitmix64(seed ^ 0x4B49_4E47_444F_4D31));
    pool.truncate(10);
    sort_kingdom(&mut pool);
    pool
}

pub fn sort_kingdom(cards: &mut [CardId]) {
    cards.sort_by(|a, b| a.cost().cmp(&b.cost()).then_with(|| a.name().cmp(b.name())));
}

fn unique_sorted(cards: &[CardId]) -> Vec<CardId> {
    let mut set = BTreeSet::new();
    for &c in cards {
        set.insert(c);
    }
    let mut out: Vec<CardId> = set.into_iter().collect();
    sort_kingdom(&mut out);
    out
}

fn format_card_list(cards: &[CardId]) -> String {
    if cards.is_empty() {
        return "nothing".to_string();
    }
    let mut counts: Vec<(CardId, usize)> = Vec::new();
    for &c in cards {
        if let Some((_, cnt)) = counts.iter_mut().find(|(id, _)| *id == c) {
            *cnt += 1;
        } else {
            counts.push((c, 1));
        }
    }
    counts
        .into_iter()
        .map(|(c, n)| {
            if n > 1 {
                format!("{} ×{}", c.name(), n)
            } else {
                c.name().to_string()
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

impl FullGameState {
    pub fn new(
        num_players: usize,
        mut kingdom: Vec<CardId>,
        seed: u64,
    ) -> Result<Self, String> {
        Self::new_with_cap(num_players, kingdom.drain(..).collect(), seed, DEFAULT_MAX_TURNS_PER_PLAYER)
    }

    pub fn new_with_cap(
        num_players: usize,
        kingdom_raw: Vec<CardId>,
        seed: u64,
        max_turns_per_player: u16,
    ) -> Result<Self, String> {
        if !(2..=6).contains(&num_players) {
            return Err(format!("Unsupported player count {} (must be 2–6)", num_players));
        }

        let mut seen = BTreeSet::new();
        let mut kingdom = Vec::with_capacity(kingdom_raw.len());
        for c in kingdom_raw {
            if c.is_basic() {
                return Err(format!("{} is a Basic card, not a Kingdom card", c.name()));
            }
            if seen.insert(c) {
                kingdom.push(c);
            }
        }
        if kingdom.len() != 10 {
            return Err(format!(
                "Kingdom must contain exactly 10 distinct Kingdom cards (got {})",
                kingdom.len()
            ));
        }
        sort_kingdom(&mut kingdom);

        let mut supply = Vec::with_capacity(7 + kingdom.len());
        for &c in &CardId::BASIC_CARDS {
            supply.push(SupplyPile {
                card: c,
                count: c.initial_supply(num_players),
                is_basic: true,
            });
        }
        for &c in &kingdom {
            supply.push(SupplyPile {
                card: c,
                count: c.initial_supply(num_players),
                is_basic: false,
            });
        }

        let mut state = FullGameState {
            seed,
            num_players,
            kingdom,
            supply,
            trash: Vec::with_capacity(32),
            players: (0..num_players).map(|_| PlayerState::new_empty()).collect(),
            shuffle_counts: vec![0; num_players],
            turn_player: 0,
            active_seat: 0,
            phase: Phase::Action,
            actions: 1,
            buys: 1,
            coins: 0,
            merchant_bonus: 0,
            silver_played_this_turn: false,
            bought_this_turn: false,
            pending: Vec::with_capacity(16),
            turns_taken: vec![0; num_players],
            turn_number: 1,
            decision_count: 0,
            max_turns_per_player,
            outcome: None,
            log: Vec::with_capacity(256),
        };

        for seat in 0..num_players {
            let mut starting = Vec::with_capacity(10);
            for _ in 0..7 {
                starting.push(CardId::Copper);
            }
            for _ in 0..3 {
                starting.push(CardId::Estate);
            }
            state.players[seat].discard = starting;
            state.draw_cards(seat, 5);
        }

        state.advance_automatic();
        Ok(state)
    }

    fn log_public(&mut self, actor: Option<usize>, text: String) {
        self.log.push(LogEntry::public(self.turn_number, actor, text));
    }

    fn log_secret(&mut self, actor: usize, public_text: String, private_text: String) {
        self.log.push(LogEntry::secret(
            self.turn_number,
            actor,
            public_text,
            private_text,
        ));
    }

    /// Public, non-leaking short label describing what `active_seat` is currently resolving.
    pub fn public_pending_label(&self) -> Option<String> {
        let step = self.pending.last()?;
        Some(match step {
            PendingStep::ChapelTrash { remaining, .. } => {
                format!("Chapel: trashing up to {} more card(s)", remaining)
            }
            PendingStep::CellarDiscard { discarded, .. } => {
                format!("Cellar: discarding cards ({} so far)", discarded)
            }
            PendingStep::HarbingerTopdeck { .. } => {
                "Harbinger: choosing a discard card to topdeck".to_string()
            }
            PendingStep::VassalPlay { card, .. } => {
                format!("Vassal: deciding whether to play {}", card.name())
            }
            PendingStep::PoacherDiscard { remaining, .. } => {
                format!("Poacher: discarding {} more card(s)", remaining)
            }
            PendingStep::MoneylenderTrash { .. } => {
                "Moneylender: deciding whether to trash a Copper".to_string()
            }
            PendingStep::RemodelTrash { .. } => {
                "Remodel: choosing a card to trash".to_string()
            }
            PendingStep::MineTrash { .. } => {
                "Mine: choosing a Treasure to trash".to_string()
            }
            PendingStep::GainFromSupply {
                source, max_cost, ..
            } => {
                format!("{}: gaining a card costing up to ${}", source.name(), max_cost)
            }
            PendingStep::ArtisanTopdeck { .. } => {
                "Artisan: putting a card from hand onto deck".to_string()
            }
            PendingStep::ThroneRoomChoose { .. } => {
                "Throne Room: choosing an Action to play twice".to_string()
            }
            PendingStep::ReplayAction { card, .. } => {
                format!("Throne Room: replaying {}", card.name())
            }
            PendingStep::LibraryPrompt { .. } => {
                "Library: deciding whether to keep or set aside a drawn Action".to_string()
            }
            PendingStep::SentryDecide { .. } | PendingStep::SentryOrder { .. } => {
                "Sentry: inspecting top cards of deck".to_string()
            }
            PendingStep::AttackTarget { attack_card, .. } => {
                format!("Resolving {}", attack_card.name())
            }
            PendingStep::MoatReact { attack_card, .. } => {
                format!("Moat: reacting to {}", attack_card.name())
            }
            PendingStep::MilitiaDiscard { seat } => {
                let to_disc = self.players[*seat].hand.len().saturating_sub(3);
                format!("Militia: discarding down to 3 ({} more)", to_disc)
            }
            PendingStep::BureaucratTopdeck { .. } => {
                "Bureaucrat: putting a Victory card onto deck".to_string()
            }
            PendingStep::BanditChooseTrash { .. } => {
                "Bandit: choosing which revealed Treasure to trash".to_string()
            }
        })
    }

    /// Computes the self-describing prompt for `self.active_seat` (or `None` if game over).
    pub fn current_prompt(&self) -> Option<DecisionPrompt> {
        if self.is_over() {
            return None;
        }
        if let Some(step) = self.pending.last() {
            return Some(self.prompt_for_step(step));
        }

        let seat = self.active_seat;
        let hand = &self.players[seat].hand;
        match self.phase {
            Phase::Action => {
                let playable: Vec<CardId> = unique_sorted(
                    &hand.iter().copied().filter(|c| c.is_action()).collect::<Vec<_>>(),
                );
                Some(DecisionPrompt::ActionPhase {
                    playable_actions: playable,
                })
            }
            Phase::Buy => {
                let playable_treasures = if !self.bought_this_turn {
                    unique_sorted(
                        &hand
                            .iter()
                            .copied()
                            .filter(|c| c.is_treasure())
                            .collect::<Vec<_>>(),
                    )
                } else {
                    Vec::new()
                };
                let buyable_supply = if self.buys > 0 {
                    self.supply
                        .iter()
                        .filter(|p| p.count > 0 && p.card.cost() <= self.coins)
                        .map(|p| p.card)
                        .collect()
                } else {
                    Vec::new()
                };
                Some(DecisionPrompt::BuyPhase {
                    playable_treasures,
                    buyable_supply,
                })
            }
        }
    }

    fn eligible_supply(&self, max_cost: u16, filter: SupplyFilter) -> Vec<CardId> {
        self.supply
            .iter()
            .filter(|p| {
                p.count > 0
                    && p.card.cost() <= max_cost
                    && match filter {
                        SupplyFilter::Any => true,
                        SupplyFilter::TreasureOnly => p.card.is_treasure(),
                    }
            })
            .map(|p| p.card)
            .collect()
    }

    fn prompt_for_step(&self, step: &PendingStep) -> DecisionPrompt {
        match step {
            PendingStep::ChapelTrash { seat, remaining } => DecisionPrompt::SelectFromHand {
                source_card: CardId::Chapel,
                message: format!(
                    "Chapel — Click a card in hand to trash (up to {} left), or Done",
                    remaining
                ),
                eligible_cards: unique_sorted(&self.players[*seat].hand),
                can_pass: true,
                pass_label: Some("Done Trashing".to_string()),
            },
            PendingStep::CellarDiscard { seat, discarded } => DecisionPrompt::SelectFromHand {
                source_card: CardId::Cellar,
                message: format!(
                    "Cellar — Click cards in hand to discard ({} discarded so far), then Done to draw",
                    discarded
                ),
                eligible_cards: unique_sorted(&self.players[*seat].hand),
                can_pass: true,
                pass_label: Some(if *discarded > 0 {
                    format!("Done (Draw {})", discarded)
                } else {
                    "Done Discarding".to_string()
                }),
            },
            PendingStep::HarbingerTopdeck { seat } => {
                let disc = &self.players[*seat].discard;
                DecisionPrompt::SelectFromZone {
                    source_card: CardId::Harbinger,
                    message: "Harbinger — Click a card from Discard to put on top of your deck, or Skip".to_string(),
                    cards: disc.clone(),
                    eligible_cards: unique_sorted(disc),
                    can_pass: true,
                    pass_label: Some("Skip Topdeck".to_string()),
                }
            }
            PendingStep::VassalPlay { card, .. } => DecisionPrompt::ChooseOption {
                source_card: CardId::Vassal,
                message: format!("Vassal discarded {} — Play it?", card.name()),
                focal_cards: vec![*card],
                options: vec![
                    PromptOption {
                        index: 0,
                        label: format!("Play {}", card.name()),
                        style: "green".to_string(),
                        card: Some(*card),
                    },
                    PromptOption {
                        index: 1,
                        label: "Leave in Discard".to_string(),
                        style: "blue".to_string(),
                        card: None,
                    },
                ],
            },
            PendingStep::PoacherDiscard { seat, remaining } => DecisionPrompt::SelectFromHand {
                source_card: CardId::Poacher,
                message: format!(
                    "Poacher — Click a card in hand to discard ({} required)",
                    remaining
                ),
                eligible_cards: unique_sorted(&self.players[*seat].hand),
                can_pass: false,
                pass_label: None,
            },
            PendingStep::MoneylenderTrash { .. } => DecisionPrompt::ChooseOption {
                source_card: CardId::Moneylender,
                message: "Moneylender — Trash a Copper from your hand for +$3?".to_string(),
                focal_cards: vec![CardId::Copper],
                options: vec![
                    PromptOption {
                        index: 0,
                        label: "Trash Copper (+$3)".to_string(),
                        style: "gold".to_string(),
                        card: Some(CardId::Copper),
                    },
                    PromptOption {
                        index: 1,
                        label: "Skip".to_string(),
                        style: "blue".to_string(),
                        card: None,
                    },
                ],
            },
            PendingStep::RemodelTrash { seat } => DecisionPrompt::SelectFromHand {
                source_card: CardId::Remodel,
                message: "Remodel — Click a card in hand to trash (then gain one costing up to +$2)".to_string(),
                eligible_cards: unique_sorted(&self.players[*seat].hand),
                can_pass: false,
                pass_label: None,
            },
            PendingStep::MineTrash { seat } => {
                let treasures: Vec<CardId> = unique_sorted(
                    &self.players[*seat]
                        .hand
                        .iter()
                        .copied()
                        .filter(|c| c.is_treasure())
                        .collect::<Vec<_>>(),
                );
                DecisionPrompt::SelectFromHand {
                    source_card: CardId::Mine,
                    message: "Mine — Click a Treasure in hand to trash (gain Treasure up to +$3 to hand), or Skip".to_string(),
                    eligible_cards: treasures,
                    can_pass: true,
                    pass_label: Some("Skip Mine".to_string()),
                }
            }
            PendingStep::GainFromSupply {
                source,
                max_cost,
                filter,
                destination,
                ..
            } => {
                let dest_str = match destination {
                    GainDestination::Discard => "",
                    GainDestination::Hand => " to your hand",
                    GainDestination::TopOfDeck => " onto your deck",
                };
                let kind_str = match filter {
                    SupplyFilter::Any => "a card",
                    SupplyFilter::TreasureOnly => "a Treasure",
                };
                DecisionPrompt::SelectFromSupply {
                    source_card: *source,
                    message: format!(
                        "{} — Click {} in Supply costing up to ${} to gain{}",
                        source.name(),
                        kind_str,
                        max_cost,
                        dest_str
                    ),
                    eligible_cards: self.eligible_supply(*max_cost, *filter),
                    can_pass: false,
                    pass_label: None,
                }
            }
            PendingStep::ArtisanTopdeck { seat } => DecisionPrompt::SelectFromHand {
                source_card: CardId::Artisan,
                message: "Artisan — Click a card from your hand to put on top of your deck".to_string(),
                eligible_cards: unique_sorted(&self.players[*seat].hand),
                can_pass: false,
                pass_label: None,
            },
            PendingStep::ThroneRoomChoose { seat } => {
                let actions: Vec<CardId> = unique_sorted(
                    &self.players[*seat]
                        .hand
                        .iter()
                        .copied()
                        .filter(|c| c.is_action())
                        .collect::<Vec<_>>(),
                );
                DecisionPrompt::SelectFromHand {
                    source_card: CardId::ThroneRoom,
                    message: "Throne Room — Click an Action in hand to play twice, or Skip".to_string(),
                    eligible_cards: actions,
                    can_pass: true,
                    pass_label: Some("Skip Throne Room".to_string()),
                }
            }
            PendingStep::LibraryPrompt { seat, drawn_action } => DecisionPrompt::ChooseOption {
                source_card: CardId::Library,
                message: format!(
                    "Library drew {} ({}/7 in hand) — Keep in hand or set aside?",
                    drawn_action.name(),
                    self.players[*seat].hand.len()
                ),
                focal_cards: vec![*drawn_action],
                options: vec![
                    PromptOption {
                        index: 0,
                        label: format!("Keep {}", drawn_action.name()),
                        style: "green".to_string(),
                        card: Some(*drawn_action),
                    },
                    PromptOption {
                        index: 1,
                        label: "Set Aside (Skip)".to_string(),
                        style: "blue".to_string(),
                        card: None,
                    },
                ],
            },
            PendingStep::SentryDecide { remaining, .. } => {
                let focus = remaining[0];
                let preview = if remaining.len() == 2 {
                    format!(
                        "Sentry top 2: {} & {} — Decide what to do with {} first:",
                        remaining[0].name(),
                        remaining[1].name(),
                        focus.name()
                    )
                } else {
                    format!("Sentry — Decide what to do with {}:", focus.name())
                };
                DecisionPrompt::ChooseOption {
                    source_card: CardId::Sentry,
                    message: preview,
                    focal_cards: remaining.clone(),
                    options: vec![
                        PromptOption {
                            index: 0,
                            label: format!("Trash {}", focus.name()),
                            style: "red".to_string(),
                            card: Some(focus),
                        },
                        PromptOption {
                            index: 1,
                            label: format!("Discard {}", focus.name()),
                            style: "blue".to_string(),
                            card: Some(focus),
                        },
                        PromptOption {
                            index: 2,
                            label: format!("Keep {} (Topdeck)", focus.name()),
                            style: "green".to_string(),
                            card: Some(focus),
                        },
                    ],
                }
            }
            PendingStep::SentryOrder { kept, .. } => DecisionPrompt::ChooseOption {
                source_card: CardId::Sentry,
                message: "Sentry — Which card should go ON TOP (drawn first)?".to_string(),
                focal_cards: kept.to_vec(),
                options: vec![
                    PromptOption {
                        index: 0,
                        label: format!("{} on top (drawn 1st)", kept[0].name()),
                        style: "gold".to_string(),
                        card: Some(kept[0]),
                    },
                    PromptOption {
                        index: 1,
                        label: format!("{} on top (drawn 1st)", kept[1].name()),
                        style: "gold".to_string(),
                        card: Some(kept[1]),
                    },
                ],
            },
            PendingStep::MoatReact {
                attacker,
                attack_card,
                ..
            } => DecisionPrompt::ChooseOption {
                source_card: CardId::Moat,
                message: format!(
                    "P{} played {} — Reveal Moat from hand to block the attack?",
                    attacker,
                    attack_card.name()
                ),
                focal_cards: vec![CardId::Moat, *attack_card],
                options: vec![
                    PromptOption {
                        index: 0,
                        label: "Reveal Moat (Block Attack)".to_string(),
                        style: "green".to_string(),
                        card: Some(CardId::Moat),
                    },
                    PromptOption {
                        index: 1,
                        label: "Don't Reveal".to_string(),
                        style: "blue".to_string(),
                        card: None,
                    },
                ],
            },
            PendingStep::MilitiaDiscard { seat } => {
                let to_disc = self.players[*seat].hand.len().saturating_sub(3);
                DecisionPrompt::SelectFromHand {
                    source_card: CardId::Militia,
                    message: format!(
                        "Militia Attack — Discard down to 3 cards ({} more to discard)",
                        to_disc
                    ),
                    eligible_cards: unique_sorted(&self.players[*seat].hand),
                    can_pass: false,
                    pass_label: None,
                }
            }
            PendingStep::BureaucratTopdeck { seat } => {
                let vics: Vec<CardId> = unique_sorted(
                    &self.players[*seat]
                        .hand
                        .iter()
                        .copied()
                        .filter(|c| c.is_victory())
                        .collect::<Vec<_>>(),
                );
                DecisionPrompt::SelectFromHand {
                    source_card: CardId::Bureaucrat,
                    message: "Bureaucrat Attack — Choose a Victory card from hand to put onto your deck".to_string(),
                    eligible_cards: vics,
                    can_pass: false,
                    pass_label: None,
                }
            }
            PendingStep::BanditChooseTrash { revealed, .. } => DecisionPrompt::SelectFromZone {
                source_card: CardId::Bandit,
                message: "Bandit Attack — Choose which revealed Treasure to trash (the other is discarded)".to_string(),
                cards: revealed.to_vec(),
                eligible_cards: unique_sorted(revealed),
                can_pass: false,
                pass_label: None,
            },
            PendingStep::ReplayAction { .. } | PendingStep::AttackTarget { .. } => {
                unreachable!("Automatic steps must be drained by advance_automatic()")
            }
        }
    }

    /// Submits one typed command from `seat`, validating legality and advancing automatic steps.
    pub fn submit(&mut self, seat: usize, cmd: PlayerCommand) -> Result<(), String> {
        if self.is_over() {
            return Err("Game is already over.".to_string());
        }
        if seat != self.active_seat {
            return Err(format!("It is P{}'s decision, not P{}'s.", self.active_seat, seat));
        }

        if let Some(step) = self.pending.pop() {
            if let Err(err) = self.apply_pending(step.clone(), cmd) {
                // Restore stack on validation error so state remains untouched!
                self.pending.push(step);
                return Err(err);
            }
            self.decision_count += 1;
            self.advance_automatic();
            return Ok(());
        }

        match self.phase {
            Phase::Action => match cmd {
                PlayerCommand::PlayAction { card } => {
                    if self.actions == 0 {
                        return Err("No Actions remaining.".to_string());
                    }
                    if !card.is_action() {
                        return Err(format!("{} is not an Action card.", card.name()));
                    }
                    if !self.remove_one_from_hand(seat, card) {
                        return Err(format!("You do not have {} in hand.", card.name()));
                    }
                    self.players[seat].in_play.push(card);
                    self.actions -= 1;
                    self.log_public(Some(seat), format!("P{} plays {}", seat, card.name()));
                    self.resolve_action(seat, card);
                }
                PlayerCommand::EndActions | PlayerCommand::Pass => {
                    self.log_public(Some(seat), format!("P{} ends Action phase", seat));
                    self.phase = Phase::Buy;
                }
                other => {
                    return Err(format!("Command {:?} is not valid in Action phase.", other));
                }
            },
            Phase::Buy => match cmd {
                PlayerCommand::PlayTreasure { card } => {
                    if self.bought_this_turn {
                        return Err("Cannot play Treasures after buying a card this turn.".to_string());
                    }
                    if !card.is_treasure() {
                        return Err(format!("{} is not a Treasure card.", card.name()));
                    }
                    if !self.remove_one_from_hand(seat, card) {
                        return Err(format!("You do not have {} in hand.", card.name()));
                    }
                    let bonus = self.play_single_treasure(seat, card);
                    if bonus > 0 {
                        self.log_public(
                            Some(seat),
                            format!(
                                "P{} plays {} (+${}, +${} Merchant)",
                                seat,
                                card.name(),
                                card.treasure_value(),
                                bonus
                            ),
                        );
                    } else {
                        self.log_public(
                            Some(seat),
                            format!("P{} plays {} (+${})", seat, card.name(), card.treasure_value()),
                        );
                    }
                }
                PlayerCommand::PlayAllTreasures => {
                    if self.bought_this_turn {
                        return Err("Cannot play Treasures after buying a card this turn.".to_string());
                    }
                    let mut treasures: Vec<CardId> = self.players[seat]
                        .hand
                        .iter()
                        .copied()
                        .filter(|c| c.is_treasure())
                        .collect();
                    if treasures.is_empty() {
                        return Err("No Treasures in hand to play.".to_string());
                    }
                    treasures.sort();
                    self.players[seat].hand.retain(|c| !c.is_treasure());
                    let mut gained_coins = 0u16;
                    let mut gained_merchant = 0u16;
                    for &t in &treasures {
                        gained_coins += t.treasure_value();
                        gained_merchant += self.play_single_treasure(seat, t);
                    }
                    let summary = format_card_list(&treasures);
                    if gained_merchant > 0 {
                        self.log_public(
                            Some(seat),
                            format!(
                                "P{} plays {} (+${}, +${} Merchant)",
                                seat, summary, gained_coins, gained_merchant
                            ),
                        );
                    } else {
                        self.log_public(
                            Some(seat),
                            format!("P{} plays {} (+${})", seat, summary, gained_coins),
                        );
                    }
                }
                PlayerCommand::BuyCard { card } => {
                    if self.buys == 0 {
                        return Err("No Buys remaining.".to_string());
                    }
                    if self.supply_count(card) == 0 {
                        return Err(format!("{} pile is empty.", card.name()));
                    }
                    if card.cost() > self.coins {
                        return Err(format!(
                            "Not enough coins for {} (costs ${}, have ${}).",
                            card.name(),
                            card.cost(),
                            self.coins
                        ));
                    }
                    self.supply_pile_mut(card).unwrap().count -= 1;
                    self.coins -= card.cost();
                    self.buys -= 1;
                    self.bought_this_turn = true;
                    self.players[seat].discard.push(card);
                    self.log_public(Some(seat), format!("P{} buys {}", seat, card.name()));
                }
                PlayerCommand::EndBuys | PlayerCommand::Pass => {
                    self.log_public(Some(seat), format!("P{} ends Buy phase", seat));
                    self.end_turn_cleanup();
                }
                other => {
                    return Err(format!("Command {:?} is not valid in Buy phase.", other));
                }
            },
        }

        self.decision_count += 1;
        self.advance_automatic();
        Ok(())
    }

    fn play_single_treasure(&mut self, seat: usize, card: CardId) -> u16 {
        self.players[seat].in_play.push(card);
        self.coins += card.treasure_value();
        let mut merch = 0u16;
        if card == CardId::Silver && !self.silver_played_this_turn {
            self.silver_played_this_turn = true;
            if self.merchant_bonus > 0 {
                merch = self.merchant_bonus;
                self.coins += merch;
            }
        }
        merch
    }

    fn apply_pending(&mut self, step: PendingStep, cmd: PlayerCommand) -> Result<(), String> {
        match step {
            PendingStep::ChapelTrash { seat, remaining } => match cmd {
                PlayerCommand::Pass => {
                    self.log_public(Some(seat), format!("P{} finishes Chapel trashing", seat));
                    Ok(())
                }
                PlayerCommand::ChooseCard { card } => {
                    if !self.remove_one_from_hand(seat, card) {
                        return Err(format!("{} is not in your hand.", card.name()));
                    }
                    self.trash.push(card);
                    self.log_public(
                        Some(seat),
                        format!("P{} trashes {} (Chapel)", seat, card.name()),
                    );
                    if remaining > 1 && !self.players[seat].hand.is_empty() {
                        self.pending.push(PendingStep::ChapelTrash {
                            seat,
                            remaining: remaining - 1,
                        });
                    }
                    Ok(())
                }
                _ => Err("Choose a card from hand to trash, or Pass.".to_string()),
            },

            PendingStep::CellarDiscard { seat, discarded } => match cmd {
                PlayerCommand::Pass => {
                    if discarded > 0 {
                        let drawn = self.draw_cards(seat, discarded as usize);
                        self.log_public(
                            Some(seat),
                            format!("P{} finishes Cellar (draws {})", seat, drawn),
                        );
                    } else {
                        self.log_public(Some(seat), format!("P{} discards nothing (Cellar)", seat));
                    }
                    Ok(())
                }
                PlayerCommand::ChooseCard { card } => {
                    if !self.remove_one_from_hand(seat, card) {
                        return Err(format!("{} is not in your hand.", card.name()));
                    }
                    self.players[seat].discard.push(card);
                    self.log_public(
                        Some(seat),
                        format!("P{} discards {} (Cellar)", seat, card.name()),
                    );
                    let next_disc = discarded + 1;
                    if self.players[seat].hand.is_empty() {
                        let drawn = self.draw_cards(seat, next_disc as usize);
                        self.log_public(
                            Some(seat),
                            format!("P{} draws {} (Cellar)", seat, drawn),
                        );
                    } else {
                        self.pending.push(PendingStep::CellarDiscard {
                            seat,
                            discarded: next_disc,
                        });
                    }
                    Ok(())
                }
                _ => Err("Choose a card from hand to discard, or Pass.".to_string()),
            },

            PendingStep::HarbingerTopdeck { seat } => match cmd {
                PlayerCommand::Pass => {
                    self.log_public(Some(seat), format!("P{} skips Harbinger topdeck", seat));
                    Ok(())
                }
                PlayerCommand::ChooseCard { card } => {
                    let discard = &mut self.players[seat].discard;
                    let Some(pos) = discard.iter().position(|&c| c == card) else {
                        return Err(format!("{} is not in your discard pile.", card.name()));
                    };
                    discard.remove(pos);
                    self.players[seat].draw.push(card);
                    self.players[seat].known_top_count += 1;
                    self.log_secret(
                        seat,
                        format!("P{} puts a card from discard onto their deck (Harbinger)", seat),
                        format!("P{} topdecks {} (Harbinger)", seat, card.name()),
                    );
                    Ok(())
                }
                _ => Err("Choose a card from discard to topdeck, or Pass.".to_string()),
            },

            PendingStep::VassalPlay { seat, card } => match cmd {
                PlayerCommand::ChooseOption { index: 0 } => {
                    let popped = self.players[seat].discard.pop();
                    debug_assert_eq!(popped, Some(card));
                    self.players[seat].in_play.push(card);
                    self.log_public(
                        Some(seat),
                        format!("P{} plays {} via Vassal", seat, card.name()),
                    );
                    self.resolve_action(seat, card);
                    Ok(())
                }
                PlayerCommand::ChooseOption { index: 1 } | PlayerCommand::Pass => {
                    self.log_public(
                        Some(seat),
                        format!("P{} leaves {} in discard (Vassal)", seat, card.name()),
                    );
                    Ok(())
                }
                _ => Err("Choose whether to play the discarded Action or leave it.".to_string()),
            },

            PendingStep::PoacherDiscard { seat, remaining } => match cmd {
                PlayerCommand::ChooseCard { card } => {
                    if !self.remove_one_from_hand(seat, card) {
                        return Err(format!("{} is not in your hand.", card.name()));
                    }
                    self.players[seat].discard.push(card);
                    self.log_public(
                        Some(seat),
                        format!("P{} discards {} (Poacher)", seat, card.name()),
                    );
                    if remaining > 1 && !self.players[seat].hand.is_empty() {
                        self.pending.push(PendingStep::PoacherDiscard {
                            seat,
                            remaining: remaining - 1,
                        });
                    }
                    Ok(())
                }
                _ => Err("Choose a card from hand to discard for Poacher.".to_string()),
            },

            PendingStep::MoneylenderTrash { seat } => match cmd {
                PlayerCommand::ChooseOption { index: 0 } => {
                    if !self.remove_one_from_hand(seat, CardId::Copper) {
                        return Err("No Copper in hand to trash.".to_string());
                    }
                    self.trash.push(CardId::Copper);
                    self.coins += 3;
                    self.log_public(
                        Some(seat),
                        format!("P{} trashes Copper for +$3 (Moneylender)", seat),
                    );
                    Ok(())
                }
                PlayerCommand::ChooseOption { index: 1 } | PlayerCommand::Pass => {
                    self.log_public(
                        Some(seat),
                        format!("P{} declines to trash Copper (Moneylender)", seat),
                    );
                    Ok(())
                }
                _ => Err("Choose Trash Copper or Skip for Moneylender.".to_string()),
            },

            PendingStep::RemodelTrash { seat } => match cmd {
                PlayerCommand::ChooseCard { card } => {
                    if !self.remove_one_from_hand(seat, card) {
                        return Err(format!("{} is not in your hand.", card.name()));
                    }
                    self.trash.push(card);
                    let max_cost = card.cost() + 2;
                    self.log_public(
                        Some(seat),
                        format!("P{} trashes {} (Remodel)", seat, card.name()),
                    );
                    self.pending.push(PendingStep::GainFromSupply {
                        seat,
                        source: CardId::Remodel,
                        max_cost,
                        filter: SupplyFilter::Any,
                        destination: GainDestination::Discard,
                    });
                    Ok(())
                }
                _ => Err("Choose a card from hand to trash for Remodel.".to_string()),
            },

            PendingStep::MineTrash { seat } => match cmd {
                PlayerCommand::Pass => {
                    self.log_public(Some(seat), format!("P{} skips Mine", seat));
                    Ok(())
                }
                PlayerCommand::ChooseCard { card } => {
                    if !card.is_treasure() {
                        return Err(format!("Mine can only trash a Treasure ({} is not).", card.name()));
                    }
                    if !self.remove_one_from_hand(seat, card) {
                        return Err(format!("{} is not in your hand.", card.name()));
                    }
                    self.trash.push(card);
                    let max_cost = card.cost() + 3;
                    self.log_public(Some(seat), format!("P{} trashes {} (Mine)", seat, card.name()));
                    self.pending.push(PendingStep::GainFromSupply {
                        seat,
                        source: CardId::Mine,
                        max_cost,
                        filter: SupplyFilter::TreasureOnly,
                        destination: GainDestination::Hand,
                    });
                    Ok(())
                }
                _ => Err("Choose a Treasure from hand to trash for Mine, or Pass.".to_string()),
            },

            PendingStep::GainFromSupply {
                seat,
                source,
                max_cost,
                filter,
                destination,
            } => match cmd {
                PlayerCommand::ChooseCard { card } => {
                    if self.supply_count(card) == 0 {
                        return Err(format!("{} pile is empty.", card.name()));
                    }
                    if card.cost() > max_cost {
                        return Err(format!(
                            "{} costs ${}, exceeding limit ${}.",
                            card.name(),
                            card.cost(),
                            max_cost
                        ));
                    }
                    if filter == SupplyFilter::TreasureOnly && !card.is_treasure() {
                        return Err(format!("Must gain a Treasure card ({} is not).", card.name()));
                    }
                    self.supply_pile_mut(card).unwrap().count -= 1;
                    match destination {
                        GainDestination::Discard => {
                            self.players[seat].discard.push(card);
                            self.log_public(
                                Some(seat),
                                format!("P{} gains {} ({})", seat, card.name(), source.name()),
                            );
                        }
                        GainDestination::Hand => {
                            self.players[seat].hand.push(card);
                            self.log_public(
                                Some(seat),
                                format!(
                                    "P{} gains {} to hand ({})",
                                    seat,
                                    card.name(),
                                    source.name()
                                ),
                            );
                        }
                        GainDestination::TopOfDeck => {
                            self.players[seat].draw.push(card);
                            self.players[seat].known_top_count += 1;
                            self.log_public(
                                Some(seat),
                                format!(
                                    "P{} gains {} onto deck ({})",
                                    seat,
                                    card.name(),
                                    source.name()
                                ),
                            );
                        }
                    }
                    Ok(())
                }
                _ => Err(format!("Choose a Supply card to gain for {}.", source.name())),
            },

            PendingStep::ArtisanTopdeck { seat } => match cmd {
                PlayerCommand::ChooseCard { card } => {
                    if !self.remove_one_from_hand(seat, card) {
                        return Err(format!("{} is not in your hand.", card.name()));
                    }
                    self.players[seat].draw.push(card);
                    self.players[seat].known_top_count += 1;
                    self.log_secret(
                        seat,
                        format!("P{} puts a card from hand onto their deck (Artisan)", seat),
                        format!("P{} puts {} onto their deck (Artisan)", seat, card.name()),
                    );
                    Ok(())
                }
                _ => Err("Choose a card from hand to put onto your deck for Artisan.".to_string()),
            },

            PendingStep::ThroneRoomChoose { seat } => match cmd {
                PlayerCommand::Pass => {
                    self.log_public(Some(seat), format!("P{} skips Throne Room", seat));
                    Ok(())
                }
                PlayerCommand::ChooseCard { card } => {
                    if !card.is_action() {
                        return Err(format!("{} is not an Action card.", card.name()));
                    }
                    if !self.remove_one_from_hand(seat, card) {
                        return Err(format!("{} is not in your hand.", card.name()));
                    }
                    self.players[seat].in_play.push(card);
                    self.log_public(
                        Some(seat),
                        format!("P{} plays {} with Throne Room (1st time)", seat, card.name()),
                    );
                    // Push ReplayAction FIRST so the first execution's sub-prompts finish before the 2nd execution runs!
                    self.pending.push(PendingStep::ReplayAction { seat, card });
                    self.resolve_action(seat, card);
                    Ok(())
                }
                _ => Err("Choose an Action card from hand for Throne Room, or Pass.".to_string()),
            },

            PendingStep::LibraryPrompt { seat, drawn_action } => match cmd {
                PlayerCommand::ChooseOption { index: 0 } => {
                    self.players[seat].hand.push(drawn_action);
                    self.log_secret(
                        seat,
                        format!("P{} keeps a card (Library)", seat),
                        format!("P{} keeps {} (Library)", seat, drawn_action.name()),
                    );
                    self.continue_library(seat);
                    Ok(())
                }
                PlayerCommand::ChooseOption { index: 1 } => {
                    self.players[seat].set_aside.push(drawn_action);
                    self.log_public(
                        Some(seat),
                        format!("P{} sets aside {} (Library)", seat, drawn_action.name()),
                    );
                    self.continue_library(seat);
                    Ok(())
                }
                _ => Err("Choose Keep or Set Aside for Library.".to_string()),
            },

            PendingStep::SentryDecide {
                seat,
                mut remaining,
                mut kept,
            } => {
                let focus = remaining[0];
                match cmd {
                    PlayerCommand::ChooseOption { index: 0 } => {
                        remaining.remove(0);
                        self.trash.push(focus);
                        self.log_public(
                            Some(seat),
                            format!("P{} trashes {} (Sentry)", seat, focus.name()),
                        );
                        self.pending.push(PendingStep::SentryDecide {
                            seat,
                            remaining,
                            kept,
                        });
                        Ok(())
                    }
                    PlayerCommand::ChooseOption { index: 1 } => {
                        remaining.remove(0);
                        self.players[seat].discard.push(focus);
                        self.log_public(
                            Some(seat),
                            format!("P{} discards {} (Sentry)", seat, focus.name()),
                        );
                        self.pending.push(PendingStep::SentryDecide {
                            seat,
                            remaining,
                            kept,
                        });
                        Ok(())
                    }
                    PlayerCommand::ChooseOption { index: 2 } => {
                        remaining.remove(0);
                        kept.push(focus);
                        self.log_secret(
                            seat,
                            format!("P{} keeps a card to put back on deck (Sentry)", seat),
                            format!("P{} keeps {} for deck (Sentry)", seat, focus.name()),
                        );
                        self.pending.push(PendingStep::SentryDecide {
                            seat,
                            remaining,
                            kept,
                        });
                        Ok(())
                    }
                    _ => Err("Choose Trash, Discard, or Keep for Sentry.".to_string()),
                }
            }

            PendingStep::SentryOrder { seat, kept } => match cmd {
                PlayerCommand::ChooseOption { index: 0 } => {
                    // Put kept[0] on top (last in draw vec), kept[1] underneath
                    self.players[seat].draw.push(kept[1]);
                    self.players[seat].draw.push(kept[0]);
                    self.players[seat].known_top_count += 2;
                    self.log_secret(
                        seat,
                        format!("P{} puts 2 cards back on deck (Sentry)", seat),
                        format!(
                            "P{} puts {} on top, then {} (Sentry)",
                            seat,
                            kept[0].name(),
                            kept[1].name()
                        ),
                    );
                    Ok(())
                }
                PlayerCommand::ChooseOption { index: 1 } => {
                    // Put kept[1] on top (last in draw vec), kept[0] underneath
                    self.players[seat].draw.push(kept[0]);
                    self.players[seat].draw.push(kept[1]);
                    self.players[seat].known_top_count += 2;
                    self.log_secret(
                        seat,
                        format!("P{} puts 2 cards back on deck (Sentry)", seat),
                        format!(
                            "P{} puts {} on top, then {} (Sentry)",
                            seat,
                            kept[1].name(),
                            kept[0].name()
                        ),
                    );
                    Ok(())
                }
                _ => Err("Choose which card goes on top for Sentry.".to_string()),
            },

            PendingStep::MoatReact {
                attacker,
                target,
                attack_card,
            } => match cmd {
                PlayerCommand::ChooseOption { index: 0 } => {
                    self.log_public(
                        Some(target),
                        format!(
                            "P{} reveals Moat and blocks {}",
                            target,
                            attack_card.name()
                        ),
                    );
                    Ok(())
                }
                PlayerCommand::ChooseOption { index: 1 } | PlayerCommand::Pass => {
                    self.apply_attack_to_target(attacker, target, attack_card);
                    Ok(())
                }
                _ => Err("Choose whether to reveal Moat.".to_string()),
            },

            PendingStep::MilitiaDiscard { seat } => match cmd {
                PlayerCommand::ChooseCard { card } => {
                    if !self.remove_one_from_hand(seat, card) {
                        return Err(format!("{} is not in your hand.", card.name()));
                    }
                    self.players[seat].discard.push(card);
                    self.log_public(
                        Some(seat),
                        format!("P{} discards {} (Militia)", seat, card.name()),
                    );
                    if self.players[seat].hand.len() > 3 {
                        self.pending.push(PendingStep::MilitiaDiscard { seat });
                    }
                    Ok(())
                }
                _ => Err("Choose a card from hand to discard for Militia.".to_string()),
            },

            PendingStep::BureaucratTopdeck { seat } => match cmd {
                PlayerCommand::ChooseCard { card } => {
                    if !card.is_victory() {
                        return Err(format!("Must pick a Victory card ({} is not).", card.name()));
                    }
                    if !self.remove_one_from_hand(seat, card) {
                        return Err(format!("{} is not in your hand.", card.name()));
                    }
                    self.players[seat].draw.push(card);
                    self.players[seat].known_top_count += 1;
                    self.log_public(
                        Some(seat),
                        format!(
                            "P{} reveals {} and puts it onto their deck (Bureaucrat)",
                            seat,
                            card.name()
                        ),
                    );
                    Ok(())
                }
                _ => Err("Choose a Victory card from hand for Bureaucrat.".to_string()),
            },

            PendingStep::BanditChooseTrash { seat, revealed } => match cmd {
                PlayerCommand::ChooseCard { card } => {
                    let other = if revealed[0] == card {
                        revealed[1]
                    } else if revealed[1] == card {
                        revealed[0]
                    } else {
                        return Err(format!("{} was not among the revealed cards.", card.name()));
                    };
                    self.trash.push(card);
                    self.players[seat].discard.push(other);
                    self.log_public(
                        Some(seat),
                        format!(
                            "P{} trashes {} and discards {} (Bandit)",
                            seat,
                            card.name(),
                            other.name()
                        ),
                    );
                    Ok(())
                }
                _ => Err("Choose which revealed Treasure to trash for Bandit.".to_string()),
            },

            PendingStep::ReplayAction { .. } | PendingStep::AttackTarget { .. } => {
                unreachable!("Automatic steps must be drained by advance_automatic()")
            }
        }
    }

    fn resolve_action(&mut self, seat: usize, card: CardId) {
        match card {
            CardId::Cellar => {
                self.actions += 1;
                if !self.players[seat].hand.is_empty() {
                    self.pending.push(PendingStep::CellarDiscard { seat, discarded: 0 });
                }
            }
            CardId::Chapel => {
                if !self.players[seat].hand.is_empty() {
                    self.pending.push(PendingStep::ChapelTrash { seat, remaining: 4 });
                }
            }
            CardId::Moat => {
                self.draw_cards(seat, 2);
            }
            CardId::Harbinger => {
                self.draw_cards(seat, 1);
                self.actions += 1;
                if !self.players[seat].discard.is_empty() {
                    self.pending.push(PendingStep::HarbingerTopdeck { seat });
                }
            }
            CardId::Merchant => {
                self.draw_cards(seat, 1);
                self.actions += 1;
                self.merchant_bonus += 1;
            }
            CardId::Vassal => {
                self.coins += 2;
                if let Some(top) = self.pop_top_card(seat) {
                    self.players[seat].discard.push(top);
                    if top.is_action() {
                        self.log_public(
                            Some(seat),
                            format!("P{} discards {} (Vassal)", seat, top.name()),
                        );
                        self.pending.push(PendingStep::VassalPlay { seat, card: top });
                    } else {
                        self.log_public(
                            Some(seat),
                            format!("P{} discards {} (Vassal)", seat, top.name()),
                        );
                    }
                }
            }
            CardId::Village => {
                self.draw_cards(seat, 1);
                self.actions += 2;
            }
            CardId::Workshop => {
                self.pending.push(PendingStep::GainFromSupply {
                    seat,
                    source: CardId::Workshop,
                    max_cost: 4,
                    filter: SupplyFilter::Any,
                    destination: GainDestination::Discard,
                });
            }
            CardId::Bureaucrat => {
                if self.supply_count(CardId::Silver) > 0 {
                    self.supply_pile_mut(CardId::Silver).unwrap().count -= 1;
                    self.players[seat].draw.push(CardId::Silver);
                    self.players[seat].known_top_count += 1;
                    self.log_public(
                        Some(seat),
                        format!("P{} gains Silver onto their deck (Bureaucrat)", seat),
                    );
                }
                self.enqueue_attack_targets(seat, CardId::Bureaucrat);
            }
            CardId::Militia => {
                self.coins += 2;
                self.enqueue_attack_targets(seat, CardId::Militia);
            }
            CardId::Moneylender => {
                if self.players[seat].hand.contains(&CardId::Copper) {
                    self.pending.push(PendingStep::MoneylenderTrash { seat });
                }
            }
            CardId::Poacher => {
                self.draw_cards(seat, 1);
                self.actions += 1;
                self.coins += 1;
                let empty = self.empty_supply_piles();
                if empty > 0 && !self.players[seat].hand.is_empty() {
                    let rem = empty.min(self.players[seat].hand.len()) as u8;
                    self.pending.push(PendingStep::PoacherDiscard {
                        seat,
                        remaining: rem,
                    });
                }
            }
            CardId::Remodel => {
                if !self.players[seat].hand.is_empty() {
                    self.pending.push(PendingStep::RemodelTrash { seat });
                }
            }
            CardId::Smithy => {
                self.draw_cards(seat, 3);
            }
            CardId::ThroneRoom => {
                if self.players[seat].hand.iter().any(|c| c.is_action()) {
                    self.pending.push(PendingStep::ThroneRoomChoose { seat });
                }
            }
            CardId::Bandit => {
                if self.supply_count(CardId::Gold) > 0 {
                    self.supply_pile_mut(CardId::Gold).unwrap().count -= 1;
                    self.players[seat].discard.push(CardId::Gold);
                    self.log_public(Some(seat), format!("P{} gains Gold (Bandit)", seat));
                }
                self.enqueue_attack_targets(seat, CardId::Bandit);
            }
            CardId::CouncilRoom => {
                self.draw_cards(seat, 4);
                self.buys += 1;
                // Each other player draws 1 card in clockwise order (not an Attack).
                for offset in 1..self.num_players {
                    let other = (seat + offset) % self.num_players;
                    let drawn = self.draw_cards(other, 1);
                    if drawn > 0 {
                        self.log_public(
                            Some(other),
                            format!("P{} draws 1 card (Council Room)", other),
                        );
                    }
                }
            }
            CardId::Festival => {
                self.actions += 2;
                self.buys += 1;
                self.coins += 2;
            }
            CardId::Laboratory => {
                self.draw_cards(seat, 2);
                self.actions += 1;
            }
            CardId::Library => {
                self.continue_library(seat);
            }
            CardId::Market => {
                self.draw_cards(seat, 1);
                self.actions += 1;
                self.buys += 1;
                self.coins += 1;
            }
            CardId::Mine => {
                if self.players[seat].hand.iter().any(|c| c.is_treasure()) {
                    self.pending.push(PendingStep::MineTrash { seat });
                }
            }
            CardId::Sentry => {
                self.draw_cards(seat, 1);
                self.actions += 1;
                let mut revealed = Vec::with_capacity(2);
                for _ in 0..2 {
                    if let Some(c) = self.pop_top_card(seat) {
                        revealed.push(c);
                    }
                }
                if !revealed.is_empty() {
                    self.pending.push(PendingStep::SentryDecide {
                        seat,
                        remaining: revealed,
                        kept: Vec::new(),
                    });
                }
            }
            CardId::Witch => {
                self.draw_cards(seat, 2);
                self.enqueue_attack_targets(seat, CardId::Witch);
            }
            CardId::Artisan => {
                // Push ArtisanTopdeck FIRST (underneath), then GainFromSupply ON TOP so gain happens first!
                self.pending.push(PendingStep::ArtisanTopdeck { seat });
                self.pending.push(PendingStep::GainFromSupply {
                    seat,
                    source: CardId::Artisan,
                    max_cost: 5,
                    filter: SupplyFilter::Any,
                    destination: GainDestination::Hand,
                });
            }
            _ => unreachable!("Non-Action card {:?} resolved as Action", card),
        }
    }

    /// Pushes `AttackTarget` steps in REVERSE clockwise order onto the LIFO stack
    /// so opponents resolve in exact clockwise turn order: (attacker+1), (attacker+2), ...
    fn enqueue_attack_targets(&mut self, attacker: usize, attack_card: CardId) {
        for offset in (1..self.num_players).rev() {
            let target = (attacker + offset) % self.num_players;
            self.pending.push(PendingStep::AttackTarget {
                attacker,
                target,
                attack_card,
            });
        }
    }

    fn apply_attack_to_target(&mut self, _attacker: usize, target: usize, attack_card: CardId) {
        match attack_card {
            CardId::Witch => {
                if self.supply_count(CardId::Curse) > 0 {
                    self.supply_pile_mut(CardId::Curse).unwrap().count -= 1;
                    self.players[target].discard.push(CardId::Curse);
                    self.log_public(Some(target), format!("P{} gains Curse (Witch)", target));
                }
            }
            CardId::Militia => {
                if self.players[target].hand.len() > 3 {
                    self.pending.push(PendingStep::MilitiaDiscard { seat: target });
                }
            }
            CardId::Bureaucrat => {
                let vics: Vec<CardId> = unique_sorted(
                    &self.players[target]
                        .hand
                        .iter()
                        .copied()
                        .filter(|c| c.is_victory())
                        .collect::<Vec<_>>(),
                );
                if vics.is_empty() {
                    let hand_str = format_card_list(&self.players[target].hand);
                    self.log_public(
                        Some(target),
                        format!(
                            "P{} reveals hand ({}) — no Victory cards (Bureaucrat)",
                            target, hand_str
                        ),
                    );
                } else if vics.len() == 1 {
                    let v = vics[0];
                    self.remove_one_from_hand(target, v);
                    self.players[target].draw.push(v);
                    self.players[target].known_top_count += 1;
                    self.log_public(
                        Some(target),
                        format!(
                            "P{} reveals {} and puts it onto their deck (Bureaucrat)",
                            target,
                            v.name()
                        ),
                    );
                } else {
                    self.pending
                        .push(PendingStep::BureaucratTopdeck { seat: target });
                }
            }
            CardId::Bandit => {
                let mut revealed = Vec::with_capacity(2);
                for _ in 0..2 {
                    if let Some(c) = self.pop_top_card(target) {
                        revealed.push(c);
                    }
                }
                if revealed.is_empty() {
                    return;
                }
                let non_copper_treasures: Vec<usize> = revealed
                    .iter()
                    .enumerate()
                    .filter(|(_, c)| c.is_treasure() && **c != CardId::Copper)
                    .map(|(i, _)| i)
                    .collect();

                if non_copper_treasures.is_empty() {
                    let desc = format_card_list(&revealed);
                    for c in revealed {
                        self.players[target].discard.push(c);
                    }
                    self.log_public(
                        Some(target),
                        format!("P{} reveals {} and discards them (Bandit)", target, desc),
                    );
                } else if non_copper_treasures.len() == 2
                    && revealed[0] != revealed[1]
                {
                    let desc = format_card_list(&revealed);
                    self.log_public(
                        Some(target),
                        format!("P{} reveals {} (Bandit)", target, desc),
                    );
                    self.pending.push(PendingStep::BanditChooseTrash {
                        seat: target,
                        revealed: [revealed[0], revealed[1]],
                    });
                } else {
                    // Forced trash: either 1 valid Treasure or 2 identical non-Copper Treasures.
                    let trash_idx = non_copper_treasures[0];
                    let desc = format_card_list(&revealed);
                    let trashed = revealed.remove(trash_idx);
                    self.trash.push(trashed);
                    for c in revealed {
                        self.players[target].discard.push(c);
                    }
                    self.log_public(
                        Some(target),
                        format!(
                            "P{} reveals {}, trashes {} (Bandit)",
                            target,
                            desc,
                            trashed.name()
                        ),
                    );
                }
            }
            _ => {}
        }
    }

    fn continue_library(&mut self, seat: usize) {
        while self.players[seat].hand.len() < 7 {
            let Some(card) = self.pop_top_card(seat) else {
                break;
            };
            if card.is_action() {
                self.pending.push(PendingStep::LibraryPrompt {
                    seat,
                    drawn_action: card,
                });
                return;
            } else {
                self.players[seat].hand.push(card);
            }
        }
        // Library finished drawing: discard any set-aside skipped Actions.
        if !self.players[seat].set_aside.is_empty() {
            let skipped: Vec<CardId> = self.players[seat].set_aside.drain(..).collect();
            let desc = format_card_list(&skipped);
            for c in skipped {
                self.players[seat].discard.push(c);
            }
            self.log_public(
                Some(seat),
                format!("P{} discards set-aside {} (Library)", seat, desc),
            );
        }
    }

    fn advance_automatic(&mut self) {
        loop {
            if self.is_over() {
                return;
            }

            if let Some(top) = self.pending.last().cloned() {
                match top {
                    PendingStep::ReplayAction { seat, card } => {
                        self.pending.pop();
                        self.log_public(
                            Some(seat),
                            format!("P{} plays {} again (Throne Room)", seat, card.name()),
                        );
                        self.resolve_action(seat, card);
                        continue;
                    }
                    PendingStep::AttackTarget {
                        attacker,
                        target,
                        attack_card,
                    } => {
                        self.pending.pop();
                        if self.players[target].hand.contains(&CardId::Moat) {
                            self.pending.push(PendingStep::MoatReact {
                                attacker,
                                target,
                                attack_card,
                            });
                            self.active_seat = target;
                            return;
                        } else {
                            self.apply_attack_to_target(attacker, target, attack_card);
                            continue;
                        }
                    }
                    PendingStep::ChapelTrash { seat, remaining } => {
                        if remaining == 0 || self.players[seat].hand.is_empty() {
                            self.pending.pop();
                            continue;
                        }
                    }
                    PendingStep::CellarDiscard { seat, discarded } => {
                        if self.players[seat].hand.is_empty() {
                            self.pending.pop();
                            if discarded > 0 {
                                let drawn = self.draw_cards(seat, discarded as usize);
                                self.log_public(
                                    Some(seat),
                                    format!("P{} draws {} (Cellar)", seat, drawn),
                                );
                            }
                            continue;
                        }
                    }
                    PendingStep::HarbingerTopdeck { seat } => {
                        if self.players[seat].discard.is_empty() {
                            self.pending.pop();
                            continue;
                        }
                    }
                    PendingStep::PoacherDiscard { seat, remaining } => {
                        if remaining == 0 || self.players[seat].hand.is_empty() {
                            self.pending.pop();
                            continue;
                        }
                    }
                    PendingStep::MoneylenderTrash { seat } => {
                        if !self.players[seat].hand.contains(&CardId::Copper) {
                            self.pending.pop();
                            continue;
                        }
                    }
                    PendingStep::RemodelTrash { seat } => {
                        if self.players[seat].hand.is_empty() {
                            self.pending.pop();
                            continue;
                        }
                    }
                    PendingStep::MineTrash { seat } => {
                        if !self.players[seat].hand.iter().any(|c| c.is_treasure()) {
                            self.pending.pop();
                            continue;
                        }
                    }
                    PendingStep::GainFromSupply {
                        max_cost, filter, ..
                    } => {
                        if self.eligible_supply(max_cost, filter).is_empty() {
                            self.pending.pop();
                            continue;
                        }
                    }
                    PendingStep::ArtisanTopdeck { seat } => {
                        if self.players[seat].hand.is_empty() {
                            self.pending.pop();
                            continue;
                        }
                    }
                    PendingStep::ThroneRoomChoose { seat } => {
                        if !self.players[seat].hand.iter().any(|c| c.is_action()) {
                            self.pending.pop();
                            continue;
                        }
                    }
                    PendingStep::MilitiaDiscard { seat } => {
                        if self.players[seat].hand.len() <= 3 {
                            self.pending.pop();
                            continue;
                        }
                    }
                    PendingStep::SentryDecide {
                        seat,
                        ref remaining,
                        ref kept,
                    } => {
                        if remaining.is_empty() {
                            let kept_clone = kept.clone();
                            self.pending.pop();
                            if kept_clone.len() == 2 && kept_clone[0] != kept_clone[1] {
                                self.pending.push(PendingStep::SentryOrder {
                                    seat,
                                    kept: [kept_clone[0], kept_clone[1]],
                                });
                                self.active_seat = seat;
                                return;
                            } else if !kept_clone.is_empty() {
                                let n = kept_clone.len();
                                let desc = format_card_list(&kept_clone);
                                for c in kept_clone {
                                    self.players[seat].draw.push(c);
                                }
                                self.players[seat].known_top_count += n;
                                self.log_secret(
                                    seat,
                                    format!("P{} puts {} card(s) back on deck (Sentry)", seat, n),
                                    format!("P{} puts {} back on deck (Sentry)", seat, desc),
                                );
                            }
                            continue;
                        }
                    }
                    PendingStep::BureaucratTopdeck { seat } => {
                        if !self.players[seat].hand.iter().any(|c| c.is_victory()) {
                            self.pending.pop();
                            continue;
                        }
                    }
                    PendingStep::VassalPlay { .. }
                    | PendingStep::LibraryPrompt { .. }
                    | PendingStep::SentryOrder { .. }
                    | PendingStep::MoatReact { .. }
                    | PendingStep::BanditChooseTrash { .. } => {}
                }

                self.active_seat = top.actor_seat();
                return;
            }

            // No pending effects -> normal turn flow for turn_player.
            self.active_seat = self.turn_player;
            match self.phase {
                Phase::Action => {
                    let has_action = self.players[self.turn_player]
                        .hand
                        .iter()
                        .any(|c| c.is_action());
                    if self.actions == 0 || !has_action {
                        self.phase = Phase::Buy;
                        continue;
                    }
                    return;
                }
                Phase::Buy => {
                    let has_treasures = !self.bought_this_turn
                        && self.players[self.turn_player]
                            .hand
                            .iter()
                            .any(|c| c.is_treasure());
                    let can_buy_anything = self.buys > 0
                        && self
                            .supply
                            .iter()
                            .any(|p| p.count > 0 && p.card.cost() <= self.coins);
                    if self.buys == 0 || (!has_treasures && !can_buy_anything) {
                        self.end_turn_cleanup();
                        continue;
                    }
                    return;
                }
            }
        }
    }

    fn end_turn_cleanup(&mut self) {
        let seat = self.turn_player;
        self.turns_taken[seat] += 1;

        let p = &mut self.players[seat];
        p.discard.append(&mut p.in_play);
        p.discard.append(&mut p.hand);
        self.draw_cards(seat, 5);

        let natural_end = self.supply_count(CardId::Province) == 0
            || self.empty_supply_piles() >= self.empty_piles_to_end();
        let cap_reached = self.max_turns_per_player > 0
            && self.turns_taken.iter().all(|&t| t >= self.max_turns_per_player);

        if natural_end || cap_reached {
            let outcome = self.compute_outcome(!natural_end && cap_reached);
            self.outcome = Some(outcome);
            return;
        }

        self.turn_player = (seat + 1) % self.num_players;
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
        self.bought_this_turn = false;
    }

    fn compute_outcome(&self, truncated: bool) -> GameOutcome {
        let mut standings: Vec<PlayerScore> = (0..self.num_players)
            .map(|seat| PlayerScore {
                seat,
                vp: self.player_vp(seat),
                turns_taken: self.turns_taken[seat],
                rank: 0,
            })
            .collect();

        // Higher VP wins; ties broken by FEWER turns taken.
        standings.sort_by_key(|s| (Reverse(s.vp), s.turns_taken, s.seat));

        for i in 0..standings.len() {
            if i == 0 {
                standings[i].rank = 1;
            } else if standings[i].vp == standings[i - 1].vp
                && standings[i].turns_taken == standings[i - 1].turns_taken
            {
                standings[i].rank = standings[i - 1].rank;
            } else {
                standings[i].rank = i + 1;
            }
        }

        let winners: Vec<usize> = standings
            .iter()
            .filter(|s| s.rank == 1)
            .map(|s| s.seat)
            .collect();

        GameOutcome {
            truncated,
            winners,
            standings,
        }
    }

    fn remove_one_from_hand(&mut self, seat: usize, card: CardId) -> bool {
        let hand = &mut self.players[seat].hand;
        if let Some(pos) = hand.iter().position(|&c| c == card) {
            hand.remove(pos);
            true
        } else {
            false
        }
    }

    fn draw_cards(&mut self, seat: usize, count: usize) -> usize {
        let mut drawn = 0;
        for _ in 0..count {
            if let Some(c) = self.pop_top_card(seat) {
                self.players[seat].hand.push(c);
                drawn += 1;
            } else {
                break;
            }
        }
        drawn
    }

    fn pop_top_card(&mut self, seat: usize) -> Option<CardId> {
        if self.players[seat].draw.is_empty() {
            if self.players[seat].discard.is_empty() {
                return None;
            }
            let sc = self.shuffle_counts[seat];
            self.shuffle_counts[seat] += 1;
            let s = shuffle_seed(self.seed, seat, sc);
            let p = &mut self.players[seat];
            std::mem::swap(&mut p.draw, &mut p.discard);
            shuffle_cards(&mut p.draw, s);
            p.known_top_count = 0;
        }
        let p = &mut self.players[seat];
        let card = p.draw.pop()?;
        if p.known_top_count > 0 {
            p.known_top_count -= 1;
        }
        Some(card)
    }
}
