use serde::{Deserialize, Serialize};

use crate::card::{
    action_name_on_board, board_slot_of, Card, KINGDOM_1_BOARD, NUM_CARD_TYPES, NUM_PILES,
};

pub const DEFAULT_MAX_TURNS_PER_PLAYER: u16 = 100;
pub const NUM_PENDING_KINDS: usize = 19;

fn default_kingdom1_board() -> [Card; NUM_PILES] {
    KINGDOM_1_BOARD
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Phase {
    Action,
    Buy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GainFilter {
    Any,
    TreasureOnly,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GainDestination {
    Discard,
    Hand,
}

/// Complete Base Set (2nd Edition) pending-effect LIFO stack item (`Copy`, zero heap allocation).
/// Every variant carries its owning `seat` so Attacks/Reactions cleanly shift `active_seat`
/// to the defending player and restore `turn_player` when resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PendingEffect {
    /// Chapel: trash up to `remaining` cards from hand (optional: Pass stops early).
    ChapelTrash { seat: usize, remaining: u8 },
    /// Cellar: discard any number of cards; draws `discarded` cards ONLY after Pass or empty hand.
    CellarDiscard { seat: usize, discarded: u8 },
    /// Harbinger: look through discard pile; optionally place 1 card on top of deck (private).
    HarbingerTopdeck { seat: usize },
    /// Vassal: `card` (an Action) was discarded from top of deck; choose `card` to play it or Pass.
    VassalPlay { seat: usize, card: Card },
    /// Poacher: must discard `remaining` cards from hand (1 per empty Supply pile).
    PoacherDiscard { seat: usize, remaining: u8 },
    /// Generic Supply gain (Workshop, Remodel, Mine to hand, Artisan to hand).
    GainCard {
        seat: usize,
        max_cost: u16,
        filter: GainFilter,
        dest: GainDestination,
    },
    /// Moneylender: optionally trash a Copper from hand for +$3.
    MoneylenderTrash { seat: usize },
    /// Remodel step 1: mandatory trash a card from hand, then gain up to +$2.
    RemodelTrash { seat: usize },
    /// Mine step 1: optionally trash a Treasure from hand, then gain Treasure to hand up to +$3.
    MineTrash { seat: usize },
    /// Artisan step 2: mandatory place a card from hand onto top of deck (private).
    ArtisanTopdeck { seat: usize },
    /// Throne Room: optionally choose an Action from hand to play twice.
    ThroneRoomChoose { seat: usize },
    /// Internal automatic step: resolves the 2nd play of a Throne Room'd Action card.
    ReplayAction { seat: usize, card: Card },
    /// Library: drew an Action card while hand < 7; pick `drawn_action` to Keep or Pass to Skip (set aside).
    LibraryPrompt { seat: usize, drawn_action: Card },
    /// Sentry phase 1: choose looked-at cards to trash, or Pass to move remaining to `SentryDiscard`.
    SentryTrash {
        seat: usize,
        cards: [Card; 2],
        count: u8,
    },
    /// Sentry phase 2: choose remaining looked-at cards to discard, or Pass to topdeck rest.
    SentryDiscard {
        seat: usize,
        cards: [Card; 2],
        count: u8,
    },
    /// Sentry phase 3: 2 distinct cards kept; pick which card goes on very top of deck (private).
    SentryOrder { seat: usize, cards: [Card; 2] },
    /// Moat Reaction: defender may reveal Moat (`slot(Moat)`) to block `attack_card`, or Pass.
    MoatReact {
        seat: usize,
        attacker: usize,
        attack_card: Card,
    },
    /// Militia: defender must discard down to 3 cards in hand.
    MilitiaDiscard { seat: usize },
    /// Bureaucrat: defender must put a Victory card from hand onto top of deck.
    BureaucratTopdeck { seat: usize },
    /// Bandit: defender revealed both Silver and Gold; must pick which one to trash (other discarded).
    BanditChooseTrash { seat: usize, cards: [Card; 2] },
}

impl PendingEffect {
    #[inline]
    pub fn seat(&self) -> usize {
        match *self {
            PendingEffect::ChapelTrash { seat, .. }
            | PendingEffect::CellarDiscard { seat, .. }
            | PendingEffect::HarbingerTopdeck { seat }
            | PendingEffect::VassalPlay { seat, .. }
            | PendingEffect::PoacherDiscard { seat, .. }
            | PendingEffect::GainCard { seat, .. }
            | PendingEffect::MoneylenderTrash { seat }
            | PendingEffect::RemodelTrash { seat }
            | PendingEffect::MineTrash { seat }
            | PendingEffect::ArtisanTopdeck { seat }
            | PendingEffect::ThroneRoomChoose { seat }
            | PendingEffect::ReplayAction { seat, .. }
            | PendingEffect::LibraryPrompt { seat, .. }
            | PendingEffect::SentryTrash { seat, .. }
            | PendingEffect::SentryDiscard { seat, .. }
            | PendingEffect::SentryOrder { seat, .. }
            | PendingEffect::MoatReact { seat, .. }
            | PendingEffect::MilitiaDiscard { seat }
            | PendingEffect::BureaucratTopdeck { seat }
            | PendingEffect::BanditChooseTrash { seat, .. } => seat,
        }
    }

    /// 1-based index into observation pending one-hot (`1..=NUM_PENDING_KINDS`), or `0` for internal automatic steps.
    #[inline]
    pub fn kind_index(&self) -> usize {
        match self {
            PendingEffect::ChapelTrash { .. } => 1,
            PendingEffect::CellarDiscard { .. } => 2,
            PendingEffect::HarbingerTopdeck { .. } => 3,
            PendingEffect::VassalPlay { .. } => 4,
            PendingEffect::PoacherDiscard { .. } => 5,
            PendingEffect::GainCard { .. } => 6,
            PendingEffect::MoneylenderTrash { .. } => 7,
            PendingEffect::RemodelTrash { .. } => 8,
            PendingEffect::MineTrash { .. } => 9,
            PendingEffect::ArtisanTopdeck { .. } => 10,
            PendingEffect::ThroneRoomChoose { .. } => 11,
            PendingEffect::LibraryPrompt { .. } => 12,
            PendingEffect::SentryTrash { .. } => 13,
            PendingEffect::SentryDiscard { .. } => 14,
            PendingEffect::SentryOrder { .. } => 15,
            PendingEffect::MoatReact { .. } => 16,
            PendingEffect::MilitiaDiscard { .. } => 17,
            PendingEffect::BureaucratTopdeck { .. } => 18,
            PendingEffect::BanditChooseTrash { .. } => 19,
            PendingEffect::ReplayAction { .. } => 0,
        }
    }

    pub fn picks_remaining(&self, state: &GameState) -> u8 {
        match *self {
            PendingEffect::ChapelTrash { remaining, .. } => remaining,
            PendingEffect::CellarDiscard { discarded, .. } => discarded,
            PendingEffect::PoacherDiscard { remaining, .. } => remaining,
            PendingEffect::SentryTrash { count, .. }
            | PendingEffect::SentryDiscard { count, .. } => count,
            PendingEffect::MilitiaDiscard { seat } => {
                state.players[seat].hand.len().saturating_sub(3) as u8
            }
            PendingEffect::ReplayAction { .. } => 0,
            _ => 1,
        }
    }

    /// Cards temporarily popped out of a player's zones and currently held inside this pending effect.
    /// Included in strict card conservation and total-owned counts.
    pub fn held_cards(&self) -> (usize, [Option<Card>; 2]) {
        match *self {
            PendingEffect::LibraryPrompt { seat, drawn_action } => {
                (seat, [Some(drawn_action), None])
            }
            PendingEffect::SentryTrash { seat, cards, count }
            | PendingEffect::SentryDiscard { seat, cards, count } => {
                let c0 = if count >= 1 { Some(cards[0]) } else { None };
                let c1 = if count >= 2 { Some(cards[1]) } else { None };
                (seat, [c0, c1])
            }
            PendingEffect::SentryOrder { seat, cards }
            | PendingEffect::BanditChooseTrash { seat, cards } => {
                (seat, [Some(cards[0]), Some(cards[1])])
            }
            _ => (self.seat(), [None, None]),
        }
    }

    /// Cards highlighted as revealed/target on pile tokens for `observer_seat`.
    /// Private effects (`Sentry*`, `LibraryPrompt`) NEVER expose cards to the other seat.
    pub fn revealed_cards_for(&self, observer_seat: usize) -> [Option<Card>; 2] {
        match *self {
            // Publicly visible cards
            PendingEffect::VassalPlay { card, .. } => [Some(card), None],
            PendingEffect::MoatReact { attack_card, .. } => [Some(attack_card), None],
            PendingEffect::BanditChooseTrash { cards, .. } => [Some(cards[0]), Some(cards[1])],
            // Strictly private to owning seat
            PendingEffect::LibraryPrompt { seat, drawn_action } if seat == observer_seat => {
                [Some(drawn_action), None]
            }
            PendingEffect::SentryTrash { seat, cards, count }
            | PendingEffect::SentryDiscard { seat, cards, count }
                if seat == observer_seat =>
            {
                let c0 = if count >= 1 { Some(cards[0]) } else { None };
                let c1 = if count >= 2 { Some(cards[1]) } else { None };
                [c0, c1]
            }
            PendingEffect::SentryOrder { seat, cards } if seat == observer_seat => {
                [Some(cards[0]), Some(cards[1])]
            }
            _ => [None, None],
        }
    }

    pub fn label(&self, state: &GameState) -> String {
        match *self {
            PendingEffect::ChapelTrash { remaining, .. } => {
                format!("Chapel: trash up to {} more card(s) or Done", remaining)
            }
            PendingEffect::CellarDiscard { discarded, .. } => {
                format!(
                    "Cellar: discard cards ({} discarded so far) or Done to draw",
                    discarded
                )
            }
            PendingEffect::HarbingerTopdeck { .. } => {
                "Harbinger: pick a card from discard to topdeck or Pass".to_string()
            }
            PendingEffect::VassalPlay { card, .. } => {
                format!("Vassal: play discarded {} or Pass", card.name())
            }
            PendingEffect::PoacherDiscard { remaining, .. } => {
                format!("Poacher: must discard {} more card(s)", remaining)
            }
            PendingEffect::GainCard {
                max_cost,
                filter,
                dest,
                ..
            } => {
                let kind = match filter {
                    GainFilter::Any => "Supply card",
                    GainFilter::TreasureOnly => "Treasure",
                };
                let dst = match dest {
                    GainDestination::Discard => "discard",
                    GainDestination::Hand => "hand",
                };
                format!("Gain a {} costing up to ${} to {}", kind, max_cost, dst)
            }
            PendingEffect::MoneylenderTrash { .. } => {
                "Moneylender: trash a Copper for +$3 or Pass".to_string()
            }
            PendingEffect::RemodelTrash { .. } => {
                "Remodel: trash a card from hand".to_string()
            }
            PendingEffect::MineTrash { .. } => {
                "Mine: trash a Treasure from hand or Pass".to_string()
            }
            PendingEffect::ArtisanTopdeck { .. } => {
                "Artisan: put a card from hand onto top of deck".to_string()
            }
            PendingEffect::ThroneRoomChoose { .. } => {
                "Throne Room: choose an Action from hand to play twice or Pass".to_string()
            }
            PendingEffect::ReplayAction { card, .. } => {
                format!("Throne Room: replaying {}", card.name())
            }
            PendingEffect::LibraryPrompt { drawn_action, .. } => {
                format!(
                    "Library: keep {} in hand or Pass to set aside",
                    drawn_action.name()
                )
            }
            PendingEffect::SentryTrash { cards, count, .. } => {
                if count == 2 {
                    format!(
                        "Sentry (Trash): trash {} / {} or Done",
                        cards[0].name(),
                        cards[1].name()
                    )
                } else {
                    format!("Sentry (Trash): trash {} or Done", cards[0].name())
                }
            }
            PendingEffect::SentryDiscard { cards, count, .. } => {
                if count == 2 {
                    format!(
                        "Sentry (Discard): discard {} / {} or Done",
                        cards[0].name(),
                        cards[1].name()
                    )
                } else {
                    format!("Sentry (Discard): discard {} or Done", cards[0].name())
                }
            }
            PendingEffect::SentryOrder { cards, .. } => {
                format!(
                    "Sentry (Order): pick card to put on top ({} or {})",
                    cards[0].name(),
                    cards[1].name()
                )
            }
            PendingEffect::MoatReact { attack_card, .. } => {
                format!(
                    "Moat: reveal Moat to block {} or Pass",
                    attack_card.name()
                )
            }
            PendingEffect::MilitiaDiscard { seat } => {
                let rem = state.players[seat].hand.len().saturating_sub(3);
                format!("Militia: discard {} more card(s) down to 3", rem)
            }
            PendingEffect::BureaucratTopdeck { .. } => {
                "Bureaucrat: put a Victory card from hand onto top of deck".to_string()
            }
            PendingEffect::BanditChooseTrash { cards, .. } => {
                format!(
                    "Bandit: choose {} or {} to trash",
                    cards[0].name(),
                    cards[1].name()
                )
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Winner {
    Seat(usize),
    Draw,
}

/// Keeps natural game completions strictly separate from safety-cap truncations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GameOutcome {
    Natural {
        winner: Winner,
        vp: [i32; 2],
        turns_taken: [u16; 2],
    },
    Truncated {
        vp: [i32; 2],
        turns_taken: [u16; 2],
    },
}

impl GameOutcome {
    pub fn is_truncated(&self) -> bool {
        matches!(self, GameOutcome::Truncated { .. })
    }

    pub fn natural_winner(&self) -> Option<Winner> {
        match self {
            GameOutcome::Natural { winner, .. } => Some(*winner),
            GameOutcome::Truncated { .. } => None,
        }
    }

    /// Returns terminal reward (+1, 0, -1) for `seat` on natural completion, or None if truncated.
    pub fn terminal_reward(&self, seat: usize) -> Option<f32> {
        match self {
            GameOutcome::Natural { winner, .. } => Some(match winner {
                Winner::Seat(w) if *w == seat => 1.0,
                Winner::Seat(_) => -1.0,
                Winner::Draw => 0.0,
            }),
            GameOutcome::Truncated { .. } => None,
        }
    }

    /// Evaluation score for `seat` on natural completion (win=1.0, draw=0.5, loss=0.0).
    pub fn match_score(&self, seat: usize) -> Option<f64> {
        match self {
            GameOutcome::Natural { winner, .. } => Some(match winner {
                Winner::Seat(w) if *w == seat => 1.0,
                Winner::Seat(_) => 0.0,
                Winner::Draw => 0.5,
            }),
            GameOutcome::Truncated { .. } => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PlayerState {
    /// Back (`last()`) is the top of the draw pile.
    pub draw: Vec<Card>,
    /// Number of top cards of `draw` whose exact order is privately known to this player.
    pub known_top_count: usize,
    pub hand: Vec<Card>,
    /// Back (`last()`) is the publicly visible top card of the discard pile.
    pub discard: Vec<Card>,
    pub in_play: Vec<Card>,
    /// Temporary private set-aside zone (used by Library for skipped Action cards).
    #[serde(default)]
    pub set_aside: Vec<Card>,
}

impl PlayerState {
    pub fn new_empty() -> Self {
        Self {
            draw: Vec::with_capacity(20),
            known_top_count: 0,
            hand: Vec::with_capacity(10),
            discard: Vec::with_capacity(20),
            in_play: Vec::with_capacity(10),
            set_aside: Vec::with_capacity(4),
        }
    }

    /// Count cards in `zone` indexed by global `Card::id()` (`0..NUM_CARD_TYPES`).
    pub fn count_in_zone_by_card(zone: &[Card]) -> [u8; NUM_CARD_TYPES] {
        let mut counts = [0u8; NUM_CARD_TYPES];
        for &c in zone {
            counts[c.id()] += 1;
        }
        counts
    }

    /// Count cards in `zone` indexed by active board slot (`0..NUM_PILES`).
    pub fn count_on_board(zone: &[Card], board: &[Card; NUM_PILES]) -> [u8; NUM_PILES] {
        let by_card = Self::count_in_zone_by_card(zone);
        let mut out = [0u8; NUM_PILES];
        for slot in 0..NUM_PILES {
            out[slot] = by_card[board[slot].id()];
        }
        out
    }

    /// Total owned cards across all player zones (excluding any card held in `GameState.pending`).
    pub fn total_owned_by_card(&self) -> [u8; NUM_CARD_TYPES] {
        let mut counts = [0u8; NUM_CARD_TYPES];
        for &c in self
            .draw
            .iter()
            .chain(self.hand.iter())
            .chain(self.discard.iter())
            .chain(self.in_play.iter())
            .chain(self.set_aside.iter())
        {
            counts[c.id()] += 1;
        }
        counts
    }

    /// Total owned cards across player zones, indexed by active board slot (`0..NUM_PILES`).
    pub fn total_owned_on_board(&self, board: &[Card; NUM_PILES]) -> [u8; NUM_PILES] {
        let by_card = self.total_owned_by_card();
        let mut out = [0u8; NUM_PILES];
        for slot in 0..NUM_PILES {
            out[slot] = by_card[board[slot].id()];
        }
        out
    }

    pub fn total_cards(&self) -> usize {
        self.draw.len()
            + self.hand.len()
            + self.discard.len()
            + self.in_play.len()
            + self.set_aside.len()
    }

    /// Exact Victory Point total across player zones (including Gardens).
    pub fn vp(&self) -> i32 {
        let total = self.total_cards() as i32;
        let gardens_vp = total / 10;
        self.draw
            .iter()
            .chain(self.hand.iter())
            .chain(self.discard.iter())
            .chain(self.in_play.iter())
            .chain(self.set_aside.iter())
            .map(|&c| {
                if c == Card::Gardens {
                    gardens_vp
                } else {
                    c.fixed_vp()
                }
            })
            .sum()
    }

    pub fn discard_top(&self) -> Option<Card> {
        self.discard.last().copied()
    }

    /// Returns the privately known top card at depth `offset` (0 = very top of deck).
    pub fn known_top_card(&self, offset: usize) -> Option<Card> {
        if offset < self.known_top_count && offset < self.draw.len() {
            Some(self.draw[self.draw.len() - 1 - offset])
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GameState {
    pub seed: u64,
    /// Active 17-pile board (`[Copper..Curse, 10 Kingdom cards]`).
    /// Defaults to Kingdom #1 when deserializing legacy Kingdom #1 saved midgame JSON files.
    #[serde(default = "default_kingdom1_board")]
    pub board: [Card; NUM_PILES],
    /// Per-seat shuffle counters so Seat 0 and Seat 1 have independent deterministic RNG streams.
    pub shuffle_counts: [u64; 2],
    /// Remaining Supply copies indexed by active board slot (`0..NUM_PILES`).
    pub supply: [u8; NUM_PILES],
    pub trash: Vec<Card>,
    pub players: [PlayerState; 2],

    /// Whose turn it currently is (0 or 1).
    pub turn_player: usize,
    /// Whose decision is currently required (differs from `turn_player` during Attacks/Reactions).
    pub active_seat: usize,

    pub phase: Phase,
    pub actions: u16,
    pub buys: u16,
    pub coins: u16,
    pub merchant_bonus: u16,
    pub silver_played_this_turn: bool,

    pub pending: Vec<PendingEffect>,

    /// Completed turns per seat (used for fewer-turns tiebreak).
    pub turns_taken: [u16; 2],
    /// Current turn index (1-based for display: seat 0's first turn is turn 1).
    pub turn_number: u16,
    /// Total player decisions taken in this game.
    pub decision_count: u32,
    /// Safety cap on turns per player (0 disables cap).
    pub max_turns_per_player: u16,

    pub outcome: Option<GameOutcome>,
    /// Exact sequence of action indices (`0..NUM_ACTIONS`) taken since initial seed.
    pub action_log: Vec<u8>,
}

impl GameState {
    #[inline]
    pub fn slot_of(&self, card: Card) -> Option<usize> {
        board_slot_of(&self.board, card)
    }

    #[inline]
    pub fn card_at(&self, slot: usize) -> Card {
        self.board[slot]
    }

    #[inline]
    pub fn supply_of(&self, card: Card) -> u8 {
        self.slot_of(card).map(|s| self.supply[s]).unwrap_or(0)
    }

    #[inline]
    pub fn action_name(&self, action: usize) -> &'static str {
        action_name_on_board(&self.board, action)
    }

    pub fn empty_supply_piles(&self) -> u8 {
        self.supply.iter().filter(|&&c| c == 0).count() as u8
    }

    pub fn is_over(&self) -> bool {
        self.outcome.is_some()
    }

    pub fn trash_counts_on_board(&self) -> [u8; NUM_PILES] {
        PlayerState::count_on_board(&self.trash, &self.board)
    }

    /// Exact total owned cards for `seat`, INCLUDING cards temporarily held in `self.pending`.
    /// Prevents any leak or dip in opponent total-owned counts during Sentry/Library/Bandit.
    pub fn total_owned_by_card(&self, seat: usize) -> [u8; NUM_CARD_TYPES] {
        let mut counts = self.players[seat].total_owned_by_card();
        for eff in &self.pending {
            let (owner, held) = eff.held_cards();
            if owner == seat {
                for c in held.into_iter().flatten() {
                    counts[c.id()] += 1;
                }
            }
        }
        counts
    }

    pub fn total_owned_on_board(&self, seat: usize) -> [u8; NUM_PILES] {
        let by_card = self.total_owned_by_card(seat);
        let mut out = [0u8; NUM_PILES];
        for slot in 0..NUM_PILES {
            out[slot] = by_card[self.board[slot].id()];
        }
        out
    }

    /// Exact VP for `seat`, including `set_aside` and any cards temporarily held in `self.pending`.
    pub fn player_vp(&self, seat: usize) -> i32 {
        let counts = self.total_owned_by_card(seat);
        let total_cards: i32 = counts.iter().map(|&n| n as i32).sum();
        let gardens_vp = total_cards / 10;
        let mut vp = 0i32;
        for card in Card::ALL_CATALOG {
            let n = counts[card.id()] as i32;
            if n == 0 {
                continue;
            }
            if card == Card::Gardens {
                vp += n * gardens_vp;
            } else {
                vp += n * card.fixed_vp();
            }
        }
        vp
    }

    /// Verifies strict per-card-type card conservation across Supply, Trash, both players' zones,
    /// and any cards temporarily held in `self.pending`, and ensures no off-board cards ever appear.
    pub fn check_card_conservation(&self) -> Result<(), String> {
        let trash = PlayerState::count_in_zone_by_card(&self.trash);
        let p0 = self.total_owned_by_card(0);
        let p1 = self.total_owned_by_card(1);

        let mut on_board = [false; NUM_CARD_TYPES];
        for slot in 0..NUM_PILES {
            let card = self.board[slot];
            let cid = card.id();
            on_board[cid] = true;
            let actual =
                self.supply[slot] as u16 + trash[cid] as u16 + p0[cid] as u16 + p1[cid] as u16;
            let expected = card.total_copies_2p() as u16;
            if actual != expected {
                return Err(format!(
                    "Card conservation violated for {}: actual={}, expected={}",
                    card.name(),
                    actual,
                    expected
                ));
            }
        }
        for card in Card::ALL_CATALOG {
            let cid = card.id();
            if !on_board[cid] && (trash[cid] > 0 || p0[cid] > 0 || p1[cid] > 0) {
                return Err(format!(
                    "Off-board card {} found in game state (trash={}, p0={}, p1={})",
                    card.name(),
                    trash[cid],
                    p0[cid],
                    p1[cid]
                ));
            }
        }
        Ok(())
    }
}
