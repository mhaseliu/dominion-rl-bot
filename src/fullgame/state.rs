use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::fullgame::cards::CardId;

pub const DEFAULT_MAX_TURNS_PER_PLAYER: u16 = 120;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Phase {
    Action,
    Buy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GainDestination {
    Discard,
    Hand,
    TopOfDeck,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SupplyFilter {
    Any,
    TreasureOnly,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SupplyPile {
    pub card: CardId,
    pub count: u8,
    pub is_basic: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlayerState {
    pub hand: Vec<CardId>,
    /// Bottom of deck is index 0; top of deck (next card drawn) is `draw.last()`.
    pub draw: Vec<CardId>,
    /// Bottom of discard is index 0; publicly visible top of discard is `discard.last()`.
    pub discard: Vec<CardId>,
    pub in_play: Vec<CardId>,
    /// Temporary set-aside zone (e.g. Library skipped Actions, future Duration/Haven/etc.).
    pub set_aside: Vec<CardId>,
    /// Number of cards at the top of `draw` whose identity is known to this player.
    pub known_top_count: usize,
}

impl PlayerState {
    pub fn new_empty() -> Self {
        Self {
            hand: Vec::with_capacity(12),
            draw: Vec::with_capacity(32),
            discard: Vec::with_capacity(32),
            in_play: Vec::with_capacity(16),
            set_aside: Vec::with_capacity(8),
            known_top_count: 0,
        }
    }

    pub fn discard_top(&self) -> Option<CardId> {
        self.discard.last().copied()
    }

    pub fn total_cards(&self) -> usize {
        self.hand.len()
            + self.draw.len()
            + self.discard.len()
            + self.in_play.len()
            + self.set_aside.len()
    }

    pub fn owned_counts(&self) -> BTreeMap<CardId, u16> {
        let mut counts = BTreeMap::new();
        for &c in self
            .hand
            .iter()
            .chain(self.draw.iter())
            .chain(self.discard.iter())
            .chain(self.in_play.iter())
            .chain(self.set_aside.iter())
        {
            *counts.entry(c).or_insert(0) += 1;
        }
        counts
    }

    /// Computes exact VP including Gardens (1 VP per 10 owned cards, rounded down).
    /// `extra_owned` accounts for any cards temporarily held on the pending effect stack (e.g. Sentry/Bandit).
    pub fn vp_with_extra(&self, extra_cards: &[CardId]) -> i32 {
        let total = self.total_cards() + extra_cards.len();
        let gardens_bonus = (total / 10) as i32;
        let mut sum = 0i32;
        for &c in self
            .hand
            .iter()
            .chain(self.draw.iter())
            .chain(self.discard.iter())
            .chain(self.in_play.iter())
            .chain(self.set_aside.iter())
            .chain(extra_cards.iter())
        {
            sum += c.def().flat_vp;
            if c == CardId::Gardens {
                sum += gardens_bonus;
            }
        }
        sum
    }

    pub fn vp(&self) -> i32 {
        self.vp_with_extra(&[])
    }
}

/// Internal LIFO resolution stack item.
/// Every item carries its owning `seat` so Attacks/Reactions cleanly shift `active_seat`
/// to defending players in clockwise turn order and return to `turn_player` when done.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PendingStep {
    /// Chapel: trash up to `remaining` cards from hand (optional).
    ChapelTrash { seat: usize, remaining: u8 },
    /// Cellar: discard any number of cards; draws `discarded` cards on Pass or empty hand.
    CellarDiscard { seat: usize, discarded: u8 },
    /// Harbinger: optionally put a card from discard onto top of deck (secret).
    HarbingerTopdeck { seat: usize },
    /// Vassal: optionally play the discarded Action card.
    VassalPlay { seat: usize, card: CardId },
    /// Poacher: must discard `remaining` cards from hand.
    PoacherDiscard { seat: usize, remaining: u8 },
    /// Moneylender: optionally trash a Copper from hand for +$3.
    MoneylenderTrash { seat: usize },
    /// Remodel step 1: must trash a card from hand.
    RemodelTrash { seat: usize },
    /// Mine step 1: optionally trash a Treasure from hand.
    MineTrash { seat: usize },
    /// Generic gain from Supply (Workshop, Remodel gain, Mine gain to hand, Artisan gain to hand).
    GainFromSupply {
        seat: usize,
        source: CardId,
        max_cost: u16,
        filter: SupplyFilter,
        destination: GainDestination,
    },
    /// Artisan step 2: must put a card from hand onto top of deck (secret).
    ArtisanTopdeck { seat: usize },
    /// Throne Room: optionally choose an Action from hand to play twice.
    ThroneRoomChoose { seat: usize },
    /// Second execution of a Throne Room'd Action card (resolved after the first execution finishes).
    ReplayAction { seat: usize, card: CardId },
    /// Library draw loop: draws until 7 cards in hand; pauses when an Action is drawn.
    LibraryPrompt { seat: usize, drawn_action: CardId },
    /// Sentry step 1: decide Trash / Discard / Keep for `remaining[0]` while seeing all `remaining`.
    SentryDecide {
        seat: usize,
        remaining: Vec<CardId>,
        kept: Vec<CardId>,
    },
    /// Sentry step 2: choose which of 2 distinct kept cards goes on top (drawn first).
    SentryOrder { seat: usize, kept: [CardId; 2] },
    /// Attack dispatch for one defending `target`: checks Moat Reaction first, then applies attack.
    AttackTarget {
        attacker: usize,
        target: usize,
        attack_card: CardId,
    },
    /// Moat prompt: defender may reveal Moat from hand to block `attack_card`.
    MoatReact {
        attacker: usize,
        target: usize,
        attack_card: CardId,
    },
    /// Militia: defender discards down to 3 cards.
    MilitiaDiscard { seat: usize },
    /// Bureaucrat: defender puts a Victory card from hand onto top of deck (public).
    BureaucratTopdeck { seat: usize },
    /// Bandit: defender chooses which of 2 distinct revealed non-Copper Treasures to trash.
    BanditChooseTrash {
        seat: usize,
        revealed: [CardId; 2],
    },
}

impl PendingStep {
    pub fn actor_seat(&self) -> usize {
        match *self {
            PendingStep::ChapelTrash { seat, .. }
            | PendingStep::CellarDiscard { seat, .. }
            | PendingStep::HarbingerTopdeck { seat }
            | PendingStep::VassalPlay { seat, .. }
            | PendingStep::PoacherDiscard { seat, .. }
            | PendingStep::MoneylenderTrash { seat }
            | PendingStep::RemodelTrash { seat }
            | PendingStep::MineTrash { seat }
            | PendingStep::GainFromSupply { seat, .. }
            | PendingStep::ArtisanTopdeck { seat }
            | PendingStep::ThroneRoomChoose { seat }
            | PendingStep::ReplayAction { seat, .. }
            | PendingStep::LibraryPrompt { seat, .. }
            | PendingStep::SentryDecide { seat, .. }
            | PendingStep::SentryOrder { seat, .. }
            | PendingStep::MilitiaDiscard { seat }
            | PendingStep::BureaucratTopdeck { seat }
            | PendingStep::BanditChooseTrash { seat, .. } => seat,
            PendingStep::AttackTarget { target, .. } | PendingStep::MoatReact { target, .. } => {
                target
            }
        }
    }

    /// Returns any cards temporarily held on the pending stack belonging to `seat` (for VP & card conservation).
    pub fn held_cards_for(&self, seat: usize) -> Vec<CardId> {
        match self {
            PendingStep::LibraryPrompt {
                seat: s,
                drawn_action,
            } if *s == seat => vec![*drawn_action],
            PendingStep::SentryDecide {
                seat: s,
                remaining,
                kept,
            } if *s == seat => {
                let mut v = remaining.clone();
                v.extend_from_slice(kept);
                v
            }
            PendingStep::SentryOrder { seat: s, kept } if *s == seat => kept.to_vec(),
            PendingStep::BanditChooseTrash { seat: s, revealed } if *s == seat => revealed.to_vec(),
            _ => Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlayerScore {
    pub seat: usize,
    pub vp: i32,
    pub turns_taken: u16,
    pub rank: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GameOutcome {
    pub truncated: bool,
    pub winners: Vec<usize>,
    pub standings: Vec<PlayerScore>,
}

/// Self-describing log entry supporting private player notes (e.g., Harbinger / Artisan secret topdeck).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogEntry {
    pub turn: u16,
    pub actor: Option<usize>,
    pub public_text: String,
    pub private_override: Option<(usize, String)>,
}

impl LogEntry {
    pub fn public(turn: u16, actor: Option<usize>, text: String) -> Self {
        Self {
            turn,
            actor,
            public_text: text,
            private_override: None,
        }
    }

    pub fn secret(
        turn: u16,
        actor: usize,
        public_text: String,
        private_text: String,
    ) -> Self {
        Self {
            turn,
            actor: Some(actor),
            public_text,
            private_override: Some((actor, private_text)),
        }
    }

    pub fn text_for(&self, viewer_seat: Option<usize>, reveal_all: bool) -> String {
        if let Some((owner, ref priv_text)) = self.private_override {
            if reveal_all || viewer_seat == Some(owner) {
                return priv_text.clone();
            }
        }
        self.public_text.clone()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PromptOption {
    pub index: usize,
    pub label: String,
    pub style: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub card: Option<CardId>,
}

/// Typed, self-describing prompt sent to the frontend (or Bot) for the current `active_seat`.
/// Because the UI renders these generic prompt kinds, adding new cards/expansions requires no custom frontend code.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum DecisionPrompt {
    ActionPhase {
        playable_actions: Vec<CardId>,
    },
    BuyPhase {
        playable_treasures: Vec<CardId>,
        buyable_supply: Vec<CardId>,
    },
    SelectFromHand {
        source_card: CardId,
        message: String,
        eligible_cards: Vec<CardId>,
        can_pass: bool,
        pass_label: Option<String>,
    },
    SelectFromSupply {
        source_card: CardId,
        message: String,
        eligible_cards: Vec<CardId>,
        can_pass: bool,
        pass_label: Option<String>,
    },
    SelectFromZone {
        source_card: CardId,
        message: String,
        cards: Vec<CardId>,
        eligible_cards: Vec<CardId>,
        can_pass: bool,
        pass_label: Option<String>,
    },
    ChooseOption {
        source_card: CardId,
        message: String,
        focal_cards: Vec<CardId>,
        options: Vec<PromptOption>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum PlayerCommand {
    PlayAction { card: CardId },
    EndActions,
    PlayTreasure { card: CardId },
    PlayAllTreasures,
    BuyCard { card: CardId },
    EndBuys,
    ChooseCard { card: CardId },
    Pass,
    ChooseOption { index: usize },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FullGameState {
    pub seed: u64,
    pub num_players: usize,
    pub kingdom: Vec<CardId>,
    pub supply: Vec<SupplyPile>,
    pub trash: Vec<CardId>,
    pub players: Vec<PlayerState>,
    pub shuffle_counts: Vec<u64>,
    pub turn_player: usize,
    pub active_seat: usize,
    pub phase: Phase,
    pub actions: u16,
    pub buys: u16,
    pub coins: u16,
    pub merchant_bonus: u16,
    pub silver_played_this_turn: bool,
    pub bought_this_turn: bool,
    pub pending: Vec<PendingStep>,
    pub turns_taken: Vec<u16>,
    pub turn_number: u16,
    pub decision_count: u32,
    pub max_turns_per_player: u16,
    pub outcome: Option<GameOutcome>,
    pub log: Vec<LogEntry>,
}

impl FullGameState {
    pub fn is_over(&self) -> bool {
        self.outcome.is_some()
    }

    pub fn supply_count(&self, card: CardId) -> u8 {
        self.supply
            .iter()
            .find(|p| p.card == card)
            .map(|p| p.count)
            .unwrap_or(0)
    }

    pub fn supply_pile_mut(&mut self, card: CardId) -> Option<&mut SupplyPile> {
        self.supply.iter_mut().find(|p| p.card == card)
    }

    pub fn empty_supply_piles(&self) -> usize {
        self.supply.iter().filter(|p| p.count == 0).count()
    }

    pub fn empty_piles_to_end(&self) -> usize {
        if self.num_players >= 5 {
            4
        } else {
            3
        }
    }

    pub fn player_vp(&self, seat: usize) -> i32 {
        let mut extra = Vec::new();
        for step in &self.pending {
            extra.extend(step.held_cards_for(seat));
        }
        self.players[seat].vp_with_extra(&extra)
    }

    pub fn player_total_cards(&self, seat: usize) -> usize {
        let mut extra = 0usize;
        for step in &self.pending {
            extra += step.held_cards_for(seat).len();
        }
        self.players[seat].total_cards() + extra
    }

    pub fn player_owned_counts(&self, seat: usize) -> BTreeMap<CardId, u16> {
        let mut counts = self.players[seat].owned_counts();
        for step in &self.pending {
            for c in step.held_cards_for(seat) {
                *counts.entry(c).or_insert(0) += 1;
            }
        }
        counts
    }

    /// Verifies exact card conservation across Supply, Trash, all players, and pending stack.
    pub fn verify_card_conservation(&self) -> Result<(), String> {
        let mut actual: BTreeMap<CardId, usize> = BTreeMap::new();
        for pile in &self.supply {
            *actual.entry(pile.card).or_insert(0) += pile.count as usize;
        }
        for &c in &self.trash {
            *actual.entry(c).or_insert(0) += 1;
        }
        for seat in 0..self.num_players {
            for (c, cnt) in self.player_owned_counts(seat) {
                *actual.entry(c).or_insert(0) += cnt as usize;
            }
        }
        for pile in &self.supply {
            let mut expected = pile.card.initial_supply(self.num_players) as usize;
            if pile.card == CardId::Copper {
                expected += 7 * self.num_players;
            } else if pile.card == CardId::Estate {
                expected += 3 * self.num_players;
            }
            let got = actual.get(&pile.card).copied().unwrap_or(0);
            if got != expected {
                return Err(format!(
                    "Card conservation violated for {}: expected {}, got {}",
                    pile.card.name(),
                    expected,
                    got
                ));
            }
        }
        Ok(())
    }
}
