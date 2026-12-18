use rand_chacha::rand_core::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

pub const NUM_BASIC_PILES: usize = 7;
pub const NUM_KINGDOM_PILES: usize = 10;
pub const NUM_PILES: usize = NUM_BASIC_PILES + NUM_KINGDOM_PILES; // 17 active supply piles on any board
pub const ACTION_PASS: usize = NUM_PILES; // 17
pub const NUM_ACTIONS: usize = NUM_PILES + 1; // 18
pub const NUM_CARD_TYPES: usize = 33; // Complete Base Set (2nd Edition): 7 Basic + 26 Kingdom
pub const NUM_STATIC_CARD_FEATS: usize = 23;

/// Global catalog of the complete Dominion Base Set (2nd Edition) cards.
///
/// Card discriminant = permanent global `Card::id()` (used by neural network card-ID embeddings).
/// Active Supply board slots (`0..17`) are tracked separately on `GameState.board`:
/// - Slots `0..7` are always the 7 Basic Supply cards in canonical order (`Copper..Curse`).
/// - Slots `7..17` are any 10 unique Kingdom cards for the current game.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum Card {
    // Basic Supply (always board slots 0..=6)
    Copper = 0,
    Silver = 1,
    Gold = 2,
    Estate = 3,
    Duchy = 4,
    Province = 5,
    Curse = 6,

    // Kingdom cards — original 12 preserved at exact IDs 7..=18
    Chapel = 7,
    Cellar = 8,
    Harbinger = 9,
    Merchant = 10,
    Vassal = 11,
    Village = 12,
    Poacher = 13,
    Smithy = 14,
    Festival = 15,
    Market = 16,
    Workshop = 17,
    Gardens = 18,

    // Remaining 14 Base Set (2nd Edition) Kingdom cards (IDs 19..=32)
    Moat = 19,
    Bureaucrat = 20,
    Militia = 21,
    Moneylender = 22,
    Remodel = 23,
    ThroneRoom = 24,
    Bandit = 25,
    CouncilRoom = 26,
    Laboratory = 27,
    Library = 28,
    Mine = 29,
    Sentry = 30,
    Witch = 31,
    Artisan = 32,
}

pub const BASIC_CARDS: [Card; NUM_BASIC_PILES] = [
    Card::Copper,
    Card::Silver,
    Card::Gold,
    Card::Estate,
    Card::Duchy,
    Card::Province,
    Card::Curse,
];

pub const ALL_KINGDOM_CARDS: [Card; 26] = [
    Card::Chapel,
    Card::Cellar,
    Card::Harbinger,
    Card::Merchant,
    Card::Vassal,
    Card::Village,
    Card::Poacher,
    Card::Smithy,
    Card::Festival,
    Card::Market,
    Card::Workshop,
    Card::Gardens,
    Card::Moat,
    Card::Bureaucrat,
    Card::Militia,
    Card::Moneylender,
    Card::Remodel,
    Card::ThroneRoom,
    Card::Bandit,
    Card::CouncilRoom,
    Card::Laboratory,
    Card::Library,
    Card::Mine,
    Card::Sentry,
    Card::Witch,
    Card::Artisan,
];

/// Frozen Kingdom #1 (Engine board: Chapel, Village, Smithy, Festival, Market, etc.).
pub const KINGDOM_1_CARDS: [Card; NUM_KINGDOM_PILES] = [
    Card::Chapel,
    Card::Cellar,
    Card::Harbinger,
    Card::Merchant,
    Card::Vassal,
    Card::Village,
    Card::Poacher,
    Card::Smithy,
    Card::Festival,
    Card::Market,
];

/// Frozen Kingdom #2 (Workshop–Gardens 3-pile rush board; replaces Chapel & Festival).
pub const KINGDOM_2_CARDS: [Card; NUM_KINGDOM_PILES] = [
    Card::Workshop,
    Card::Cellar,
    Card::Harbinger,
    Card::Merchant,
    Card::Vassal,
    Card::Village,
    Card::Poacher,
    Card::Smithy,
    Card::Gardens,
    Card::Market,
];

/// Official Base Set 2E "First Game" preset (classic benchmark board).
pub const FIRST_GAME_CARDS: [Card; NUM_KINGDOM_PILES] = [
    Card::Cellar,
    Card::Market,
    Card::Merchant,
    Card::Militia,
    Card::Mine,
    Card::Moat,
    Card::Remodel,
    Card::Smithy,
    Card::Village,
    Card::Workshop,
];

/// Attack + Reaction + Engine diagnostic board (Witch, Militia, Bandit, Moat, Chapel, Throne Room, Lab).
pub const ATTACK_ENGINE_CARDS: [Card; NUM_KINGDOM_PILES] = [
    Card::Chapel,
    Card::Moat,
    Card::Village,
    Card::Militia,
    Card::Smithy,
    Card::ThroneRoom,
    Card::Bandit,
    Card::Laboratory,
    Card::Market,
    Card::Witch,
];

/// Remaining new-card coverage board (Bureaucrat, Moneylender, Remodel, ThroneRoom, CouncilRoom, Lab, Library, Mine, Sentry, Artisan).
pub const FULL_COVERAGE_CARDS: [Card; NUM_KINGDOM_PILES] = [
    Card::Bureaucrat,
    Card::Moneylender,
    Card::Remodel,
    Card::ThroneRoom,
    Card::CouncilRoom,
    Card::Laboratory,
    Card::Library,
    Card::Mine,
    Card::Sentry,
    Card::Artisan,
];

pub const fn make_board(kingdom: [Card; NUM_KINGDOM_PILES]) -> [Card; NUM_PILES] {
    [
        Card::Copper,
        Card::Silver,
        Card::Gold,
        Card::Estate,
        Card::Duchy,
        Card::Province,
        Card::Curse,
        kingdom[0],
        kingdom[1],
        kingdom[2],
        kingdom[3],
        kingdom[4],
        kingdom[5],
        kingdom[6],
        kingdom[7],
        kingdom[8],
        kingdom[9],
    ]
}

pub const KINGDOM_1_BOARD: [Card; NUM_PILES] = make_board(KINGDOM_1_CARDS);
pub const KINGDOM_2_BOARD: [Card; NUM_PILES] = make_board(KINGDOM_2_CARDS);
pub const FIRST_GAME_BOARD: [Card; NUM_PILES] = make_board(FIRST_GAME_CARDS);
pub const ATTACK_ENGINE_BOARD: [Card; NUM_PILES] = make_board(ATTACK_ENGINE_CARDS);
pub const FULL_COVERAGE_BOARD: [Card; NUM_PILES] = make_board(FULL_COVERAGE_CARDS);

pub fn board_from_name(name: &str) -> Option<[Card; NUM_PILES]> {
    match name.trim().to_ascii_lowercase().as_str() {
        "kingdom1" | "kingdom_1" | "k1" | "engine" => Some(KINGDOM_1_BOARD),
        "kingdom2" | "kingdom_2" | "k2" | "gardens" | "workshop_gardens" => Some(KINGDOM_2_BOARD),
        "first_game" | "firstgame" | "fg" => Some(FIRST_GAME_BOARD),
        "attack_engine" | "witch_board" | "attacks" => Some(ATTACK_ENGINE_BOARD),
        "full_coverage" | "coverage" | "sentry_artisan" => Some(FULL_COVERAGE_BOARD),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KingdomSplit {
    Any,
    /// ~99% of all C(26, 10) Base 2E kingdoms, strictly disjoint from `Test`.
    Train,
    /// ~1% (~53,000) untouched held-out Base 2E kingdoms, strictly disjoint from `Train` and dev presets.
    Test,
}

#[inline]
fn splitmix64_card(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Canonical 26-bit mask identifying the unordered 10-card kingdom set of `board`.
pub fn kingdom_bitmask(board: &[Card; NUM_PILES]) -> u32 {
    let mut mask = 0u32;
    for &c in &board[NUM_BASIC_PILES..] {
        debug_assert!(!c.is_basic());
        mask |= 1u32 << (c.id() - NUM_BASIC_PILES);
    }
    mask
}

/// Deterministic, order-invariant membership test for the untouched held-out test split (~1% of C(26,10)).
/// Explicitly excludes our fixed development/calibration boards so dev and test sets never overlap.
pub fn is_heldout_test_kingdom(board: &[Card; NUM_PILES]) -> bool {
    let mask = kingdom_bitmask(board);
    if mask == kingdom_bitmask(&KINGDOM_1_BOARD)
        || mask == kingdom_bitmask(&KINGDOM_2_BOARD)
        || mask == kingdom_bitmask(&FIRST_GAME_BOARD)
        || mask == kingdom_bitmask(&ATTACK_ENGINE_BOARD)
        || mask == kingdom_bitmask(&FULL_COVERAGE_BOARD)
    {
        return false;
    }
    splitmix64_card((mask as u64) ^ 0x5445_5354_5350_4C49) % 100 == 0
}

/// Deterministically samples a valid 10-card Base Set 2E kingdom board from `seed` within `split`.
/// Cards are sorted by (cost, id) for canonical readability; the Transformer is permutation-invariant.
pub fn sample_random_board(seed: u64, split: KingdomSplit) -> [Card; NUM_PILES] {
    let mut rng = ChaCha8Rng::seed_from_u64(splitmix64_card(seed ^ 0x4B49_4E47_444F_4D53));
    loop {
        let mut pool = ALL_KINGDOM_CARDS;
        let n = pool.len();
        for i in 0..NUM_KINGDOM_PILES {
            let rem = (n - i) as u64;
            let threshold = u64::MAX - (u64::MAX % rem);
            let offset = loop {
                let r = rng.next_u64();
                if r < threshold {
                    break (r % rem) as usize;
                }
            };
            pool.swap(i, i + offset);
        }
        let mut chosen = [Card::Chapel; NUM_KINGDOM_PILES];
        chosen.copy_from_slice(&pool[..NUM_KINGDOM_PILES]);
        chosen.sort_by_key(|c| (c.cost(), c.id()));
        let board = make_board(chosen);
        let in_test = is_heldout_test_kingdom(&board);
        match split {
            KingdomSplit::Any => return board,
            KingdomSplit::Train if !in_test => return board,
            KingdomSplit::Test if in_test => return board,
            _ => continue,
        }
    }
}

pub fn validate_board(board: &[Card; NUM_PILES]) -> Result<(), String> {
    for (i, &expected) in BASIC_CARDS.iter().enumerate() {
        if board[i] != expected {
            return Err(format!(
                "Basic supply slot {} must be {}, got {}",
                i,
                expected.name(),
                board[i].name()
            ));
        }
    }
    let mut seen = [false; NUM_CARD_TYPES];
    for &c in board.iter() {
        if seen[c.id()] {
            return Err(format!("Duplicate card {} on board", c.name()));
        }
        seen[c.id()] = true;
    }
    for &c in &board[NUM_BASIC_PILES..] {
        if c.is_basic() {
            return Err(format!(
                "Basic card {} cannot appear in kingdom slots",
                c.name()
            ));
        }
    }
    Ok(())
}

#[inline]
pub fn board_slot_of(board: &[Card; NUM_PILES], card: Card) -> Option<usize> {
    let cid = card.id();
    if cid < NUM_BASIC_PILES {
        debug_assert_eq!(board[cid], card);
        return Some(cid);
    }
    for slot in NUM_BASIC_PILES..NUM_PILES {
        if board[slot] == card {
            return Some(slot);
        }
    }
    None
}

impl Card {
    pub const ALL_CATALOG: [Card; NUM_CARD_TYPES] = [
        Card::Copper,
        Card::Silver,
        Card::Gold,
        Card::Estate,
        Card::Duchy,
        Card::Province,
        Card::Curse,
        Card::Chapel,
        Card::Cellar,
        Card::Harbinger,
        Card::Merchant,
        Card::Vassal,
        Card::Village,
        Card::Poacher,
        Card::Smithy,
        Card::Festival,
        Card::Market,
        Card::Workshop,
        Card::Gardens,
        Card::Moat,
        Card::Bureaucrat,
        Card::Militia,
        Card::Moneylender,
        Card::Remodel,
        Card::ThroneRoom,
        Card::Bandit,
        Card::CouncilRoom,
        Card::Laboratory,
        Card::Library,
        Card::Mine,
        Card::Sentry,
        Card::Witch,
        Card::Artisan,
    ];

    /// Global catalog ID (`0..NUM_CARD_TYPES`). Do NOT use as a board slot index for Kingdom cards!
    #[inline]
    pub const fn id(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_id(id: usize) -> Option<Card> {
        if id < NUM_CARD_TYPES {
            Some(Self::ALL_CATALOG[id])
        } else {
            None
        }
    }

    #[inline]
    pub const fn is_basic(self) -> bool {
        (self as u8) < (NUM_BASIC_PILES as u8)
    }

    pub const fn name(self) -> &'static str {
        match self {
            Card::Copper => "Copper",
            Card::Silver => "Silver",
            Card::Gold => "Gold",
            Card::Estate => "Estate",
            Card::Duchy => "Duchy",
            Card::Province => "Province",
            Card::Curse => "Curse",
            Card::Chapel => "Chapel",
            Card::Cellar => "Cellar",
            Card::Harbinger => "Harbinger",
            Card::Merchant => "Merchant",
            Card::Vassal => "Vassal",
            Card::Village => "Village",
            Card::Poacher => "Poacher",
            Card::Smithy => "Smithy",
            Card::Festival => "Festival",
            Card::Market => "Market",
            Card::Workshop => "Workshop",
            Card::Gardens => "Gardens",
            Card::Moat => "Moat",
            Card::Bureaucrat => "Bureaucrat",
            Card::Militia => "Militia",
            Card::Moneylender => "Moneylender",
            Card::Remodel => "Remodel",
            Card::ThroneRoom => "Throne Room",
            Card::Bandit => "Bandit",
            Card::CouncilRoom => "Council Room",
            Card::Laboratory => "Laboratory",
            Card::Library => "Library",
            Card::Mine => "Mine",
            Card::Sentry => "Sentry",
            Card::Witch => "Witch",
            Card::Artisan => "Artisan",
        }
    }

    pub fn from_name(s: &str) -> Option<Card> {
        let norm: String = s
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .map(|c| c.to_ascii_lowercase())
            .collect();
        Self::ALL_CATALOG.iter().copied().find(|c| {
            let cn: String = c
                .name()
                .chars()
                .filter(|ch| ch.is_ascii_alphanumeric())
                .map(|ch| ch.to_ascii_lowercase())
                .collect();
            cn == norm
        })
    }

    #[inline]
    pub const fn cost(self) -> u16 {
        match self {
            Card::Copper | Card::Curse => 0,
            Card::Estate | Card::Chapel | Card::Cellar | Card::Moat => 2,
            Card::Silver
            | Card::Harbinger
            | Card::Merchant
            | Card::Vassal
            | Card::Village
            | Card::Workshop => 3,
            Card::Bureaucrat
            | Card::Gardens
            | Card::Militia
            | Card::Moneylender
            | Card::Poacher
            | Card::Remodel
            | Card::Smithy
            | Card::ThroneRoom => 4,
            Card::Duchy
            | Card::Bandit
            | Card::CouncilRoom
            | Card::Festival
            | Card::Laboratory
            | Card::Library
            | Card::Market
            | Card::Mine
            | Card::Sentry
            | Card::Witch => 5,
            Card::Gold | Card::Artisan => 6,
            Card::Province => 8,
        }
    }

    #[inline]
    pub const fn is_action(self) -> bool {
        !self.is_basic() && !matches!(self, Card::Gardens)
    }

    #[inline]
    pub const fn is_treasure(self) -> bool {
        matches!(self, Card::Copper | Card::Silver | Card::Gold)
    }

    #[inline]
    pub const fn is_victory(self) -> bool {
        matches!(
            self,
            Card::Estate | Card::Duchy | Card::Province | Card::Gardens
        )
    }

    #[inline]
    pub const fn is_curse(self) -> bool {
        matches!(self, Card::Curse)
    }

    #[inline]
    pub const fn is_attack(self) -> bool {
        matches!(
            self,
            Card::Bureaucrat | Card::Militia | Card::Bandit | Card::Witch
        )
    }

    #[inline]
    pub const fn is_reaction(self) -> bool {
        matches!(self, Card::Moat)
    }

    #[inline]
    pub const fn treasure_value(self) -> u16 {
        match self {
            Card::Copper => 1,
            Card::Silver => 2,
            Card::Gold => 3,
            _ => 0,
        }
    }

    /// Fixed VP printed on the card (0 for Gardens, whose variable VP is computed in `PlayerState::vp`).
    #[inline]
    pub const fn fixed_vp(self) -> i32 {
        match self {
            Card::Estate => 1,
            Card::Duchy => 3,
            Card::Province => 6,
            Card::Curse => -1,
            _ => 0,
        }
    }

    /// Initial 2-player Supply pile counts (Base Set 2nd Edition).
    /// Victory Kingdom cards (Gardens) start with 8 copies in 2-player games.
    #[inline]
    pub const fn initial_supply_2p(self) -> u8 {
        match self {
            Card::Copper => 46,
            Card::Silver => 40,
            Card::Gold => 30,
            Card::Estate | Card::Duchy | Card::Province | Card::Gardens => 8,
            Card::Curse => 10,
            _ => 10,
        }
    }

    /// Total copies in the entire 2-player game (Supply + both starting decks).
    #[inline]
    pub const fn total_copies_2p(self) -> u8 {
        match self {
            Card::Copper => 46 + 14,
            Card::Estate => 8 + 6,
            _ => self.initial_supply_2p(),
        }
    }

    /// Static card-semantics feature vector for neural network pile tokens (`NUM_STATIC_CARD_FEATS = 23`).
    pub const fn static_features(self) -> [f32; NUM_STATIC_CARD_FEATS] {
        let plus_cards: f32 = match self {
            Card::Harbinger
            | Card::Merchant
            | Card::Village
            | Card::Poacher
            | Card::Market
            | Card::Sentry => 1.0,
            Card::Moat | Card::Laboratory | Card::Witch => 2.0,
            Card::Smithy => 3.0,
            Card::CouncilRoom => 4.0,
            _ => 0.0,
        };
        let plus_actions: f32 = match self {
            Card::Cellar
            | Card::Harbinger
            | Card::Merchant
            | Card::Poacher
            | Card::Market
            | Card::Laboratory
            | Card::Sentry => 1.0,
            Card::Village | Card::Festival => 2.0,
            _ => 0.0,
        };
        let plus_buys: f32 = match self {
            Card::Festival | Card::Market | Card::CouncilRoom => 1.0,
            _ => 0.0,
        };
        let plus_coins: f32 = match self {
            Card::Copper | Card::Poacher | Card::Market => 1.0,
            Card::Silver | Card::Vassal | Card::Festival | Card::Militia => 2.0,
            Card::Gold => 3.0,
            _ => 0.0,
        };
        let is_trasher: f32 = if matches!(
            self,
            Card::Chapel | Card::Moneylender | Card::Remodel | Card::Mine | Card::Sentry
        ) {
            1.0
        } else {
            0.0
        };
        let is_discard_draw: f32 = if matches!(self, Card::Cellar) { 1.0 } else { 0.0 };
        let is_topdecker: f32 = if matches!(
            self,
            Card::Harbinger | Card::Bureaucrat | Card::Sentry | Card::Artisan
        ) {
            1.0
        } else {
            0.0
        };
        let is_vassal: f32 = if matches!(self, Card::Vassal) { 1.0 } else { 0.0 };
        let is_merchant: f32 = if matches!(self, Card::Merchant) { 1.0 } else { 0.0 };
        let is_gainer: f32 = if matches!(
            self,
            Card::Workshop
                | Card::Bureaucrat
                | Card::Remodel
                | Card::Bandit
                | Card::Mine
                | Card::Artisan
        ) {
            1.0
        } else {
            0.0
        };
        let is_alt_vp: f32 = if matches!(self, Card::Gardens) { 1.0 } else { 0.0 };
        let is_attack: f32 = if self.is_attack() { 1.0 } else { 0.0 };
        let is_upgrade: f32 = if matches!(self, Card::Remodel | Card::Mine) {
            1.0
        } else {
            0.0
        };
        let is_throne: f32 = if matches!(self, Card::ThroneRoom) { 1.0 } else { 0.0 };
        let is_draw_to_7: f32 = if matches!(self, Card::Library) { 1.0 } else { 0.0 };
        let is_opp_draw: f32 = if matches!(self, Card::CouncilRoom) {
            1.0
        } else {
            0.0
        };

        [
            self.cost() as f32 / 8.0,
            if self.is_action() { 1.0 } else { 0.0 },
            if self.is_treasure() { 1.0 } else { 0.0 },
            if self.is_victory() { 1.0 } else { 0.0 },
            if self.is_curse() { 1.0 } else { 0.0 },
            if self.is_reaction() { 1.0 } else { 0.0 },
            plus_cards / 4.0,
            plus_actions / 2.0,
            plus_buys,
            plus_coins / 3.0,
            self.fixed_vp() as f32 / 6.0,
            is_trasher,
            is_discard_draw,
            is_topdecker,
            is_vassal,
            is_merchant,
            is_gainer,
            is_alt_vp,
            is_attack,
            is_upgrade,
            is_throne,
            is_draw_to_7,
            is_opp_draw,
        ]
    }
}

pub fn action_name_on_board(board: &[Card; NUM_PILES], action: usize) -> &'static str {
    if action == ACTION_PASS {
        "Pass/Done"
    } else if action < NUM_PILES {
        board[action].name()
    } else {
        "Invalid"
    }
}
