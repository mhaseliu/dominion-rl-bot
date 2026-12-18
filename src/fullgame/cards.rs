use serde::{Deserialize, Serialize};

/// All cards supported by the extensible full-game engine.
/// Currently populated with the complete Dominion Base Set (2nd Edition):
/// 7 Basic cards + 26 Kingdom cards = 33 cards.
/// Future expansions append new variants and CardDef entries without changing engine/UI structure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CardId {
    // ---- Basic Supply (7) ----
    Copper,
    Silver,
    Gold,
    Estate,
    Duchy,
    Province,
    Curse,

    // ---- Base Set 2E Kingdom Cards (26) ----
    // Cost 2
    Cellar,
    Chapel,
    Moat,
    // Cost 3
    Harbinger,
    Merchant,
    Vassal,
    Village,
    Workshop,
    // Cost 4
    Bureaucrat,
    Gardens,
    Militia,
    Moneylender,
    Poacher,
    Remodel,
    Smithy,
    ThroneRoom,
    // Cost 5
    Bandit,
    CouncilRoom,
    Festival,
    Laboratory,
    Library,
    Market,
    Mine,
    Sentry,
    Witch,
    // Cost 6
    Artisan,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CardType {
    Treasure,
    Victory,
    Curse,
    Action,
    Attack,
    Reaction,
    // Expansion-ready placeholder type
    Duration,
}

#[derive(Debug, Clone, Serialize)]
pub struct CardDef {
    pub id: CardId,
    pub name: &'static str,
    pub expansion: &'static str,
    pub cost: u16,
    pub types: &'static [CardType],
    pub palette: &'static str,
    pub short_text: &'static str,
    pub full_text: &'static str,
    pub treasure_value: u16,
    pub flat_vp: i32,
}

impl CardId {
    pub const BASIC_CARDS: [CardId; 7] = [
        CardId::Copper,
        CardId::Silver,
        CardId::Gold,
        CardId::Estate,
        CardId::Duchy,
        CardId::Province,
        CardId::Curse,
    ];

    pub const BASE2E_KINGDOM: [CardId; 26] = [
        CardId::Cellar,
        CardId::Chapel,
        CardId::Moat,
        CardId::Harbinger,
        CardId::Merchant,
        CardId::Vassal,
        CardId::Village,
        CardId::Workshop,
        CardId::Bureaucrat,
        CardId::Gardens,
        CardId::Militia,
        CardId::Moneylender,
        CardId::Poacher,
        CardId::Remodel,
        CardId::Smithy,
        CardId::ThroneRoom,
        CardId::Bandit,
        CardId::CouncilRoom,
        CardId::Festival,
        CardId::Laboratory,
        CardId::Library,
        CardId::Market,
        CardId::Mine,
        CardId::Sentry,
        CardId::Witch,
        CardId::Artisan,
    ];

    pub const ALL: [CardId; 33] = [
        CardId::Copper,
        CardId::Silver,
        CardId::Gold,
        CardId::Estate,
        CardId::Duchy,
        CardId::Province,
        CardId::Curse,
        CardId::Cellar,
        CardId::Chapel,
        CardId::Moat,
        CardId::Harbinger,
        CardId::Merchant,
        CardId::Vassal,
        CardId::Village,
        CardId::Workshop,
        CardId::Bureaucrat,
        CardId::Gardens,
        CardId::Militia,
        CardId::Moneylender,
        CardId::Poacher,
        CardId::Remodel,
        CardId::Smithy,
        CardId::ThroneRoom,
        CardId::Bandit,
        CardId::CouncilRoom,
        CardId::Festival,
        CardId::Laboratory,
        CardId::Library,
        CardId::Market,
        CardId::Mine,
        CardId::Sentry,
        CardId::Witch,
        CardId::Artisan,
    ];

    pub fn def(self) -> &'static CardDef {
        match self {
            CardId::Copper => &DEF_COPPER,
            CardId::Silver => &DEF_SILVER,
            CardId::Gold => &DEF_GOLD,
            CardId::Estate => &DEF_ESTATE,
            CardId::Duchy => &DEF_DUCHY,
            CardId::Province => &DEF_PROVINCE,
            CardId::Curse => &DEF_CURSE,
            CardId::Cellar => &DEF_CELLAR,
            CardId::Chapel => &DEF_CHAPEL,
            CardId::Moat => &DEF_MOAT,
            CardId::Harbinger => &DEF_HARBINGER,
            CardId::Merchant => &DEF_MERCHANT,
            CardId::Vassal => &DEF_VASSAL,
            CardId::Village => &DEF_VILLAGE,
            CardId::Workshop => &DEF_WORKSHOP,
            CardId::Bureaucrat => &DEF_BUREAUCRAT,
            CardId::Gardens => &DEF_GARDENS,
            CardId::Militia => &DEF_MILITIA,
            CardId::Moneylender => &DEF_MONEYLENDER,
            CardId::Poacher => &DEF_POACHER,
            CardId::Remodel => &DEF_REMODEL,
            CardId::Smithy => &DEF_SMITHY,
            CardId::ThroneRoom => &DEF_THRONE_ROOM,
            CardId::Bandit => &DEF_BANDIT,
            CardId::CouncilRoom => &DEF_COUNCIL_ROOM,
            CardId::Festival => &DEF_FESTIVAL,
            CardId::Laboratory => &DEF_LABORATORY,
            CardId::Library => &DEF_LIBRARY,
            CardId::Market => &DEF_MARKET,
            CardId::Mine => &DEF_MINE,
            CardId::Sentry => &DEF_SENTRY,
            CardId::Witch => &DEF_WITCH,
            CardId::Artisan => &DEF_ARTISAN,
        }
    }

    pub fn name(self) -> &'static str {
        self.def().name
    }

    pub fn cost(self) -> u16 {
        self.def().cost
    }

    pub fn has_type(self, t: CardType) -> bool {
        self.def().types.contains(&t)
    }

    pub fn is_action(self) -> bool {
        self.has_type(CardType::Action)
    }

    pub fn is_treasure(self) -> bool {
        self.has_type(CardType::Treasure)
    }

    pub fn is_victory(self) -> bool {
        self.has_type(CardType::Victory)
    }

    pub fn is_attack(self) -> bool {
        self.has_type(CardType::Attack)
    }

    pub fn is_reaction(self) -> bool {
        self.has_type(CardType::Reaction)
    }

    pub fn is_basic(self) -> bool {
        matches!(
            self,
            CardId::Copper
                | CardId::Silver
                | CardId::Gold
                | CardId::Estate
                | CardId::Duchy
                | CardId::Province
                | CardId::Curse
        )
    }

    pub fn treasure_value(self) -> u16 {
        self.def().treasure_value
    }

    /// Standard Dominion 2nd Edition Supply pile counts for N players (2..=4, with 5..=6 support).
    pub fn initial_supply(self, num_players: usize) -> u8 {
        let victory_count = match num_players {
            0..=2 => 8,
            3..=4 => 12,
            5 => 15,
            _ => 18,
        };
        match self {
            CardId::Copper => {
                // Base Set has 60 Coppers total (120 for 5-6P); each player starts with 7.
                let box_coppers = if num_players <= 4 { 60usize } else { 120usize };
                box_coppers.saturating_sub(7 * num_players) as u8
            }
            CardId::Silver => if num_players <= 4 { 40 } else { 80 },
            CardId::Gold => if num_players <= 4 { 30 } else { 60 },
            CardId::Estate | CardId::Duchy | CardId::Province => victory_count,
            CardId::Curse => ((num_players.saturating_sub(1)) * 10).max(10) as u8,
            other if other.is_victory() => victory_count, // e.g., Gardens: 8 in 2P, 12 in 3-4P
            _ => 10,
        }
    }

    pub fn from_id_str(s: &str) -> Option<CardId> {
        let norm = s.trim().to_ascii_lowercase().replace([' ', '_', '-'], "");
        CardId::ALL.iter().copied().find(|&c| {
            let n = c.name().to_ascii_lowercase().replace([' ', '_', '-'], "");
            n == norm
        })
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct KingdomPreset {
    pub id: &'static str,
    pub name: &'static str,
    pub description: &'static str,
    pub cards: &'static [CardId],
}

pub const KINGDOM_PRESETS: &[KingdomPreset] = &[
    KingdomPreset {
        id: "first_game",
        name: "First Game (Base 2E)",
        description: "Classic starter board with Militia, Moat, Remodel, Mine, Village, Smithy, and Market.",
        cards: &[
            CardId::Cellar,
            CardId::Market,
            CardId::Merchant,
            CardId::Militia,
            CardId::Mine,
            CardId::Moat,
            CardId::Remodel,
            CardId::Smithy,
            CardId::Village,
            CardId::Workshop,
        ],
    },
    KingdomPreset {
        id: "size_distortion",
        name: "Size Distortion (Base 2E)",
        description: "Chapel & Sentry thinning vs. Workshop-Gardens rush, plus Witch, Bandit, and Artisan.",
        cards: &[
            CardId::Artisan,
            CardId::Bandit,
            CardId::Bureaucrat,
            CardId::Chapel,
            CardId::Festival,
            CardId::Gardens,
            CardId::Sentry,
            CardId::ThroneRoom,
            CardId::Witch,
            CardId::Workshop,
        ],
    },
    KingdomPreset {
        id: "deck_top",
        name: "Deck Top (Base 2E)",
        description: "Topdeck manipulation with Harbinger, Sentry, Vassal, Bureaucrat, and Artisan.",
        cards: &[
            CardId::Artisan,
            CardId::Bureaucrat,
            CardId::CouncilRoom,
            CardId::Festival,
            CardId::Harbinger,
            CardId::Laboratory,
            CardId::Moneylender,
            CardId::Sentry,
            CardId::Vassal,
            CardId::Village,
        ],
    },
    KingdomPreset {
        id: "sleight_of_hand",
        name: "Sleight of Hand (Base 2E)",
        description: "Hand-size tension: Militia & Poacher discards alongside Library, Council Room, and Throne Room.",
        cards: &[
            CardId::Cellar,
            CardId::CouncilRoom,
            CardId::Festival,
            CardId::Gardens,
            CardId::Harbinger,
            CardId::Library,
            CardId::Militia,
            CardId::Poacher,
            CardId::Smithy,
            CardId::ThroneRoom,
        ],
    },
    KingdomPreset {
        id: "improvements",
        name: "Improvements (Base 2E)",
        description: "Trashing and upgrading with Remodel, Mine, Moneylender, and Artisan while fending off Witch.",
        cards: &[
            CardId::Artisan,
            CardId::Cellar,
            CardId::Market,
            CardId::Merchant,
            CardId::Mine,
            CardId::Moat,
            CardId::Moneylender,
            CardId::Poacher,
            CardId::Remodel,
            CardId::Witch,
        ],
    },
    KingdomPreset {
        id: "silver_and_gold",
        name: "Silver & Gold (Base 2E)",
        description: "Treasure-focused board with Merchant, Mine, Bandit, Bureaucrat, and Chapel.",
        cards: &[
            CardId::Bandit,
            CardId::Bureaucrat,
            CardId::Chapel,
            CardId::Harbinger,
            CardId::Laboratory,
            CardId::Merchant,
            CardId::Mine,
            CardId::Moneylender,
            CardId::ThroneRoom,
            CardId::Vassal,
        ],
    },
    KingdomPreset {
        id: "rl_pilot_k1",
        name: "RL Pilot (Kingdom #1)",
        description: "The 10-card engine kingdom used for the RL self-play pilot (no Attacks).",
        cards: &[
            CardId::Cellar,
            CardId::Chapel,
            CardId::Festival,
            CardId::Harbinger,
            CardId::Market,
            CardId::Merchant,
            CardId::Poacher,
            CardId::Smithy,
            CardId::Vassal,
            CardId::Village,
        ],
    },
];

pub fn find_preset(id: &str) -> Option<&'static KingdomPreset> {
    KINGDOM_PRESETS.iter().find(|p| p.id == id)
}

pub fn all_card_defs() -> Vec<&'static CardDef> {
    CardId::ALL.iter().map(|c| c.def()).collect()
}

// ============================================================================
// Card Definitions (Base Set 2nd Edition)
// ============================================================================

static DEF_COPPER: CardDef = CardDef {
    id: CardId::Copper,
    name: "Copper",
    expansion: "Base 2E",
    cost: 0,
    types: &[CardType::Treasure],
    palette: "Treasure",
    short_text: "+$1",
    full_text: "+$1",
    treasure_value: 1,
    flat_vp: 0,
};

static DEF_SILVER: CardDef = CardDef {
    id: CardId::Silver,
    name: "Silver",
    expansion: "Base 2E",
    cost: 3,
    types: &[CardType::Treasure],
    palette: "Treasure",
    short_text: "+$2",
    full_text: "+$2",
    treasure_value: 2,
    flat_vp: 0,
};

static DEF_GOLD: CardDef = CardDef {
    id: CardId::Gold,
    name: "Gold",
    expansion: "Base 2E",
    cost: 6,
    types: &[CardType::Treasure],
    palette: "Treasure",
    short_text: "+$3",
    full_text: "+$3",
    treasure_value: 3,
    flat_vp: 0,
};

static DEF_ESTATE: CardDef = CardDef {
    id: CardId::Estate,
    name: "Estate",
    expansion: "Base 2E",
    cost: 2,
    types: &[CardType::Victory],
    palette: "Victory",
    short_text: "1 VP",
    full_text: "1 Victory Point",
    treasure_value: 0,
    flat_vp: 1,
};

static DEF_DUCHY: CardDef = CardDef {
    id: CardId::Duchy,
    name: "Duchy",
    expansion: "Base 2E",
    cost: 5,
    types: &[CardType::Victory],
    palette: "Victory",
    short_text: "3 VP",
    full_text: "3 Victory Points",
    treasure_value: 0,
    flat_vp: 3,
};

static DEF_PROVINCE: CardDef = CardDef {
    id: CardId::Province,
    name: "Province",
    expansion: "Base 2E",
    cost: 8,
    types: &[CardType::Victory],
    palette: "Victory",
    short_text: "6 VP",
    full_text: "6 Victory Points",
    treasure_value: 0,
    flat_vp: 6,
};

static DEF_CURSE: CardDef = CardDef {
    id: CardId::Curse,
    name: "Curse",
    expansion: "Base 2E",
    cost: 0,
    types: &[CardType::Curse],
    palette: "Curse",
    short_text: "−1 VP",
    full_text: "−1 Victory Point",
    treasure_value: 0,
    flat_vp: -1,
};

static DEF_CELLAR: CardDef = CardDef {
    id: CardId::Cellar,
    name: "Cellar",
    expansion: "Base 2E",
    cost: 2,
    types: &[CardType::Action],
    palette: "Action",
    short_text: "+1 Act · Discard→Draw",
    full_text: "+1 Action. Discard any number of cards, then draw that many.",
    treasure_value: 0,
    flat_vp: 0,
};

static DEF_CHAPEL: CardDef = CardDef {
    id: CardId::Chapel,
    name: "Chapel",
    expansion: "Base 2E",
    cost: 2,
    types: &[CardType::Action],
    palette: "Action",
    short_text: "Trash up to 4 cards",
    full_text: "Trash up to 4 cards from your hand.",
    treasure_value: 0,
    flat_vp: 0,
};

static DEF_MOAT: CardDef = CardDef {
    id: CardId::Moat,
    name: "Moat",
    expansion: "Base 2E",
    cost: 2,
    types: &[CardType::Action, CardType::Reaction],
    palette: "Action-Reaction",
    short_text: "+2 Cards · Block Attack",
    full_text: "+2 Cards. When another player plays an Attack card, you may first reveal this from your hand, to be unaffected by it.",
    treasure_value: 0,
    flat_vp: 0,
};

static DEF_HARBINGER: CardDef = CardDef {
    id: CardId::Harbinger,
    name: "Harbinger",
    expansion: "Base 2E",
    cost: 3,
    types: &[CardType::Action],
    palette: "Action",
    short_text: "+1C · +1A · Topdeck",
    full_text: "+1 Card, +1 Action. Look through your discard pile. You may put a card from it onto your deck.",
    treasure_value: 0,
    flat_vp: 0,
};

static DEF_MERCHANT: CardDef = CardDef {
    id: CardId::Merchant,
    name: "Merchant",
    expansion: "Base 2E",
    cost: 3,
    types: &[CardType::Action],
    palette: "Action",
    short_text: "+1C · +1A · +$1 Silver",
    full_text: "+1 Card, +1 Action. The first time you play a Silver this turn, +$1.",
    treasure_value: 0,
    flat_vp: 0,
};

static DEF_VASSAL: CardDef = CardDef {
    id: CardId::Vassal,
    name: "Vassal",
    expansion: "Base 2E",
    cost: 3,
    types: &[CardType::Action],
    palette: "Action",
    short_text: "+$2 · Discard→Play",
    full_text: "+$2. Discard the top card of your deck. If it's an Action card, you may play it.",
    treasure_value: 0,
    flat_vp: 0,
};

static DEF_VILLAGE: CardDef = CardDef {
    id: CardId::Village,
    name: "Village",
    expansion: "Base 2E",
    cost: 3,
    types: &[CardType::Action],
    palette: "Action",
    short_text: "+1 Card · +2 Actions",
    full_text: "+1 Card, +2 Actions.",
    treasure_value: 0,
    flat_vp: 0,
};

static DEF_WORKSHOP: CardDef = CardDef {
    id: CardId::Workshop,
    name: "Workshop",
    expansion: "Base 2E",
    cost: 3,
    types: &[CardType::Action],
    palette: "Action",
    short_text: "Gain card ≤ $4",
    full_text: "Gain a card costing up to $4.",
    treasure_value: 0,
    flat_vp: 0,
};

static DEF_BUREAUCRAT: CardDef = CardDef {
    id: CardId::Bureaucrat,
    name: "Bureaucrat",
    expansion: "Base 2E",
    cost: 4,
    types: &[CardType::Action, CardType::Attack],
    palette: "Action-Attack",
    short_text: "Silver→Deck · Attack",
    full_text: "Gain a Silver onto your deck. Each other player reveals a Victory card from their hand and puts it onto their deck (or reveals a hand with no Victory cards).",
    treasure_value: 0,
    flat_vp: 0,
};

static DEF_GARDENS: CardDef = CardDef {
    id: CardId::Gardens,
    name: "Gardens",
    expansion: "Base 2E",
    cost: 4,
    types: &[CardType::Victory],
    palette: "Victory",
    short_text: "1 VP per 10 cards",
    full_text: "Worth 1 VP per 10 cards you have (round down).",
    treasure_value: 0,
    flat_vp: 0,
};

static DEF_MILITIA: CardDef = CardDef {
    id: CardId::Militia,
    name: "Militia",
    expansion: "Base 2E",
    cost: 4,
    types: &[CardType::Action, CardType::Attack],
    palette: "Action-Attack",
    short_text: "+$2 · Discard to 3",
    full_text: "+$2. Each other player discards down to 3 cards in hand.",
    treasure_value: 0,
    flat_vp: 0,
};

static DEF_MONEYLENDER: CardDef = CardDef {
    id: CardId::Moneylender,
    name: "Moneylender",
    expansion: "Base 2E",
    cost: 4,
    types: &[CardType::Action],
    palette: "Action",
    short_text: "Trash Copper → +$3",
    full_text: "You may trash a Copper from your hand for +$3.",
    treasure_value: 0,
    flat_vp: 0,
};

static DEF_POACHER: CardDef = CardDef {
    id: CardId::Poacher,
    name: "Poacher",
    expansion: "Base 2E",
    cost: 4,
    types: &[CardType::Action],
    palette: "Action",
    short_text: "+1C · +1A · +$1 · Disc",
    full_text: "+1 Card, +1 Action, +$1. Discard a card per empty Supply pile.",
    treasure_value: 0,
    flat_vp: 0,
};

static DEF_REMODEL: CardDef = CardDef {
    id: CardId::Remodel,
    name: "Remodel",
    expansion: "Base 2E",
    cost: 4,
    types: &[CardType::Action],
    palette: "Action",
    short_text: "Trash → Gain +$2",
    full_text: "Trash a card from your hand. Gain a card costing up to $2 more than it.",
    treasure_value: 0,
    flat_vp: 0,
};

static DEF_SMITHY: CardDef = CardDef {
    id: CardId::Smithy,
    name: "Smithy",
    expansion: "Base 2E",
    cost: 4,
    types: &[CardType::Action],
    palette: "Action",
    short_text: "+3 Cards",
    full_text: "+3 Cards.",
    treasure_value: 0,
    flat_vp: 0,
};

static DEF_THRONE_ROOM: CardDef = CardDef {
    id: CardId::ThroneRoom,
    name: "Throne Room",
    expansion: "Base 2E",
    cost: 4,
    types: &[CardType::Action],
    palette: "Action",
    short_text: "Play an Action twice",
    full_text: "You may play an Action card from your hand twice.",
    treasure_value: 0,
    flat_vp: 0,
};

static DEF_BANDIT: CardDef = CardDef {
    id: CardId::Bandit,
    name: "Bandit",
    expansion: "Base 2E",
    cost: 5,
    types: &[CardType::Action, CardType::Attack],
    palette: "Action-Attack",
    short_text: "Gain Gold · Trash Treas",
    full_text: "Gain a Gold. Each other player reveals the top 2 cards of their deck, trashes a revealed Treasure other than Copper, and discards the rest.",
    treasure_value: 0,
    flat_vp: 0,
};

static DEF_COUNCIL_ROOM: CardDef = CardDef {
    id: CardId::CouncilRoom,
    name: "Council Room",
    expansion: "Base 2E",
    cost: 5,
    types: &[CardType::Action],
    palette: "Action",
    short_text: "+4C · +1B · Others +1C",
    full_text: "+4 Cards, +1 Buy. Each other player draws a card.",
    treasure_value: 0,
    flat_vp: 0,
};

static DEF_FESTIVAL: CardDef = CardDef {
    id: CardId::Festival,
    name: "Festival",
    expansion: "Base 2E",
    cost: 5,
    types: &[CardType::Action],
    palette: "Action",
    short_text: "+2A · +1B · +$2",
    full_text: "+2 Actions, +1 Buy, +$2.",
    treasure_value: 0,
    flat_vp: 0,
};

static DEF_LABORATORY: CardDef = CardDef {
    id: CardId::Laboratory,
    name: "Laboratory",
    expansion: "Base 2E",
    cost: 5,
    types: &[CardType::Action],
    palette: "Action",
    short_text: "+2 Cards · +1 Action",
    full_text: "+2 Cards, +1 Action.",
    treasure_value: 0,
    flat_vp: 0,
};

static DEF_LIBRARY: CardDef = CardDef {
    id: CardId::Library,
    name: "Library",
    expansion: "Base 2E",
    cost: 5,
    types: &[CardType::Action],
    palette: "Action",
    short_text: "Draw to 7 (skip Act)",
    full_text: "Draw until you have 7 cards in hand, skipping any Action cards you choose to; set those aside, discarding them afterwards.",
    treasure_value: 0,
    flat_vp: 0,
};

static DEF_MARKET: CardDef = CardDef {
    id: CardId::Market,
    name: "Market",
    expansion: "Base 2E",
    cost: 5,
    types: &[CardType::Action],
    palette: "Action",
    short_text: "+1C · +1A · +1B · +$1",
    full_text: "+1 Card, +1 Action, +1 Buy, +$1.",
    treasure_value: 0,
    flat_vp: 0,
};

static DEF_MINE: CardDef = CardDef {
    id: CardId::Mine,
    name: "Mine",
    expansion: "Base 2E",
    cost: 5,
    types: &[CardType::Action],
    palette: "Action",
    short_text: "Trash Treas → +$3 Hand",
    full_text: "You may trash a Treasure from your hand. Gain a Treasure to your hand costing up to $3 more than it.",
    treasure_value: 0,
    flat_vp: 0,
};

static DEF_SENTRY: CardDef = CardDef {
    id: CardId::Sentry,
    name: "Sentry",
    expansion: "Base 2E",
    cost: 5,
    types: &[CardType::Action],
    palette: "Action",
    short_text: "+1C · +1A · Look top 2",
    full_text: "+1 Card, +1 Action. Look at the top 2 cards of your deck. Trash and/or discard any number of them. Put the rest back on top in any order.",
    treasure_value: 0,
    flat_vp: 0,
};

static DEF_WITCH: CardDef = CardDef {
    id: CardId::Witch,
    name: "Witch",
    expansion: "Base 2E",
    cost: 5,
    types: &[CardType::Action, CardType::Attack],
    palette: "Action-Attack",
    short_text: "+2 Cards · Give Curse",
    full_text: "+2 Cards. Each other player gains a Curse.",
    treasure_value: 0,
    flat_vp: 0,
};

static DEF_ARTISAN: CardDef = CardDef {
    id: CardId::Artisan,
    name: "Artisan",
    expansion: "Base 2E",
    cost: 6,
    types: &[CardType::Action],
    palette: "Action",
    short_text: "Gain ≤$5 Hand · Topdeck",
    full_text: "Gain a card to your hand costing up to $5. Put a card from your hand onto your deck.",
    treasure_value: 0,
    flat_vp: 0,
};
