use dominion::bots::{Bot, BotKind, RandomBot};
use dominion::card::{
    is_heldout_test_kingdom, sample_random_board, Card, KingdomSplit, ACTION_PASS,
    ATTACK_ENGINE_BOARD, FIRST_GAME_BOARD, FULL_COVERAGE_BOARD, KINGDOM_1_BOARD, KINGDOM_2_BOARD,
    NUM_PILES,
};
use dominion::obs::Observation;
use dominion::state::{
    GainDestination, GainFilter, GameOutcome, GameState, PendingEffect, Phase, PlayerState, Winner,
};

/// Helper to build a clean custom state on any 17-pile board for targeted unit tests.
fn blank_custom_state_on_board(board: [Card; NUM_PILES], seed: u64) -> GameState {
    let mut supply = [0u8; NUM_PILES];
    for (slot, &c) in board.iter().enumerate() {
        supply[slot] = c.initial_supply_2p();
    }
    GameState {
        seed,
        board,
        shuffle_counts: [0, 0],
        supply,
        trash: Vec::new(),
        players: [PlayerState::new_empty(), PlayerState::new_empty()],
        turn_player: 0,
        active_seat: 0,
        phase: Phase::Action,
        actions: 1,
        buys: 1,
        coins: 0,
        merchant_bonus: 0,
        silver_played_this_turn: false,
        pending: Vec::new(),
        turns_taken: [0, 0],
        turn_number: 1,
        decision_count: 0,
        max_turns_per_player: 100,
        outcome: None,
        action_log: Vec::new(),
    }
}

fn blank_custom_state(seed: u64) -> GameState {
    blank_custom_state_on_board(KINGDOM_1_BOARD, seed)
}

#[inline]
fn slot(st: &GameState, c: Card) -> usize {
    st.slot_of(c).expect("card must be on board")
}

#[test]
fn test_seeded_replay_exact_determinism() {
    for seed in [1u64, 42, 999, 123456] {
        let mut st = GameState::new(seed);
        while !st.is_over() {
            let bot = if st.active_seat == 0 {
                BotKind::Engine
            } else {
                BotKind::BigMoneySmithy
            };
            let a = bot.choose_action(&st);
            st.step(a).unwrap();
        }
        let replayed =
            GameState::replay(seed, st.max_turns_per_player, &st.action_log).expect("replay ok");
        assert_eq!(st, replayed, "Replay must match original GameState bit-for-bit");
    }
}

#[test]
fn test_card_conservation_random_and_bot_games() {
    // 25 random-policy games + 25 bot games, checking exact per-card conservation at EVERY step.
    for seed in 0..25u64 {
        let mut st = GameState::new_with_cap(seed, 40);
        let rng_bot = RandomBot::new(seed + 7777);
        st.check_card_conservation().unwrap();
        while !st.is_over() {
            let a = rng_bot.choose_action(&st);
            st.step(a).unwrap();
            st.check_card_conservation().unwrap();
        }
    }
    for seed in 100..125u64 {
        let mut st = GameState::new(seed);
        st.check_card_conservation().unwrap();
        while !st.is_over() {
            let bot = if st.active_seat == 0 {
                BotKind::Engine
            } else {
                BotKind::BigMoney
            };
            let a = bot.choose_action(&st);
            st.step(a).unwrap();
            st.check_card_conservation().unwrap();
        }
    }
}

#[test]
fn test_vassal_hitting_chapel_resolves_chapel_before_turn_resumes() {
    let mut st = blank_custom_state(7);
    st.players[0].hand = vec![Card::Vassal, Card::Estate, Card::Copper, Card::Silver];
    // Top of deck (back of vec) is Chapel.
    st.players[0].draw = vec![Card::Gold, Card::Chapel];
    st.players[1].hand = vec![Card::Copper; 5];
    st.actions = 1;

    // 1. Play Vassal -> +$2, discards Chapel from top of deck, pushes VassalPlay { Chapel }.
    st.step(slot(&st, Card::Vassal)).unwrap();
    assert_eq!(st.coins, 2);
    assert_eq!(st.actions, 0);
    assert_eq!(st.pending.last(), Some(&PendingEffect::VassalPlay { seat: 0, card: Card::Chapel }));
    assert_eq!(st.players[0].discard.last(), Some(&Card::Chapel));

    // Legal actions during VassalPlay: ONLY Chapel (play) and Pass (decline).
    let mask = st.legal_action_mask();
    assert!(mask[slot(&st, Card::Chapel)]);
    assert!(mask[ACTION_PASS]);
    assert!(!mask[slot(&st, Card::Estate)]);

    // 2. Choose to play Chapel via Vassal -> must enter ChapelTrash { remaining: 4 } BEFORE Buy phase!
    st.step(slot(&st, Card::Chapel)).unwrap();
    assert_eq!(st.phase, Phase::Action);
    assert_eq!(st.pending.last(), Some(&PendingEffect::ChapelTrash { seat: 0, remaining: 4 }));
    assert!(st.players[0].in_play.contains(&Card::Chapel));
    assert!(st.players[0].discard.is_empty());

    // 3. Trash Estate, then Copper, then stop early with Pass.
    st.step(slot(&st, Card::Estate)).unwrap();
    assert_eq!(st.pending.last(), Some(&PendingEffect::ChapelTrash { seat: 0, remaining: 3 }));
    st.step(slot(&st, Card::Copper)).unwrap();
    assert_eq!(st.pending.last(), Some(&PendingEffect::ChapelTrash { seat: 0, remaining: 2 }));
    st.step(ACTION_PASS).unwrap();

    // 4. Chapel resolved; actions == 0 -> automatically transitioned to Buy phase with Treasure autoplay!
    assert!(st.pending.is_empty());
    assert_eq!(st.phase, Phase::Buy);
    assert_eq!(st.trash, vec![Card::Estate, Card::Copper]);
    // $2 from Vassal + $2 from auto-played Silver = $4!
    assert_eq!(st.coins, 4);
}

#[test]
fn test_cellar_waits_for_all_discards_before_drawing_and_reshuffles() {
    let mut st = blank_custom_state(11);
    st.players[0].hand = vec![Card::Cellar, Card::Estate, Card::Copper, Card::Silver];
    // Only 1 card left in draw pile; discard starts empty.
    st.players[0].draw = vec![Card::Gold];
    st.players[1].hand = vec![Card::Copper; 5];

    // Play Cellar -> +1 Action, enters CellarDiscard { discarded: 0 }.
    st.step(slot(&st, Card::Cellar)).unwrap();
    assert_eq!(st.actions, 1);
    assert_eq!(st.pending.last(), Some(&PendingEffect::CellarDiscard { seat: 0, discarded: 0 }));
    assert_eq!(st.players[0].hand.len(), 3);

    // Discard Estate -> MUST NOT draw yet!
    st.step(slot(&st, Card::Estate)).unwrap();
    assert_eq!(st.pending.last(), Some(&PendingEffect::CellarDiscard { seat: 0, discarded: 1 }));
    assert_eq!(st.players[0].hand.len(), 2);
    assert_eq!(st.players[0].draw.len(), 1);

    // Discard Copper -> STILL MUST NOT draw yet!
    st.step(slot(&st, Card::Copper)).unwrap();
    assert_eq!(st.pending.last(), Some(&PendingEffect::CellarDiscard { seat: 0, discarded: 2 }));
    assert_eq!(st.players[0].hand.len(), 1);
    assert_eq!(st.players[0].draw.len(), 1);

    // Pass -> NOW draws 2 cards: draws Gold first, then reshuffles [Estate, Copper] to draw the 2nd!
    st.step(ACTION_PASS).unwrap();
    assert!(st.pending.is_empty());
    assert_eq!(st.players[0].hand.len() + st.players[0].in_play.len() - 1, 3);
    // Notice after Cellar resolves, no Action cards remain in hand (Silver, Gold, Estate/Copper),
    // so it auto-entered Buy phase and auto-played Silver + Gold (+ Copper if drawn)!
    assert_eq!(st.phase, Phase::Buy);
    assert!(st.players[0].in_play.contains(&Card::Gold));
    assert!(st.players[0].in_play.contains(&Card::Silver));
    assert_eq!(st.shuffle_counts[0], 1, "Cellar draw must have triggered 1 reshuffle");
}

#[test]
fn test_merchant_triggers_only_on_first_silver() {
    // 2 Merchants + 2 Silvers => 2*2 + 2 = 6 coins (NOT 8!)
    let mut st = blank_custom_state(19);
    st.players[0].hand = vec![Card::Merchant, Card::Merchant, Card::Silver, Card::Silver];
    st.players[0].draw = vec![Card::Estate, Card::Estate]; // Merchants draw 2 Estates
    st.players[1].hand = vec![Card::Copper; 5];

    st.step(slot(&st, Card::Merchant)).unwrap();
    assert_eq!(st.merchant_bonus, 1);
    st.step(slot(&st, Card::Merchant)).unwrap();
    // No actions left in hand -> auto-enters Buy phase & auto-plays both Silvers.
    assert_eq!(st.phase, Phase::Buy);
    assert_eq!(st.merchant_bonus, 2);
    assert!(st.silver_played_this_turn);
    assert_eq!(st.coins, 6, "2 Silvers ($4) + 2 Merchants triggering ONCE (+$2) = $6");

    // 1 Merchant + 0 Silvers => +$0 bonus
    let mut st2 = blank_custom_state(20);
    st2.players[0].hand = vec![Card::Merchant, Card::Copper, Card::Gold];
    st2.players[0].draw = vec![Card::Estate];
    st2.players[1].hand = vec![Card::Copper; 5];
    st2.step(slot(&st2, Card::Merchant)).unwrap();
    assert_eq!(st2.phase, Phase::Buy);
    assert!(!st2.silver_played_this_turn);
    assert_eq!(st2.coins, 4, "Copper ($1) + Gold ($3), no Silver -> $0 Merchant bonus");
}

#[test]
fn test_poacher_discards_one_per_empty_supply_pile_mandatory() {
    let mut st = blank_custom_state(25);
    let est = slot(&st, Card::Estate);
    let fest = slot(&st, Card::Festival);
    st.supply[est] = 0;
    st.supply[fest] = 0; // 2 empty supply piles
    st.players[0].hand = vec![Card::Poacher, Card::Copper, Card::Silver, Card::Gold];
    st.players[0].draw = vec![Card::Estate];
    st.players[1].hand = vec![Card::Copper; 5];

    st.step(slot(&st, Card::Poacher)).unwrap();
    assert_eq!(st.coins, 1);
    assert_eq!(st.actions, 1);
    assert_eq!(st.pending.last(), Some(&PendingEffect::PoacherDiscard { seat: 0, remaining: 2 }));

    // Pass must be ILLEGAL during Poacher mandatory discard.
    let mask = st.legal_action_mask();
    assert!(!mask[ACTION_PASS]);
    assert!(mask[est]);

    st.step(est).unwrap();
    assert_eq!(st.pending.last(), Some(&PendingEffect::PoacherDiscard { seat: 0, remaining: 1 }));
    st.step(slot(&st, Card::Copper)).unwrap();

    // After discarding 2 cards (Estate, Copper), Silver + Gold remain and auto-play in Buy phase:
    // $1 (Poacher) + $2 (Silver) + $3 (Gold) = $6.
    assert!(st.pending.is_empty());
    assert_eq!(st.phase, Phase::Buy);
    assert_eq!(st.coins, 6);
}

#[test]
fn test_end_of_turn_province_ending_allows_extra_buys_and_fewer_turns_tiebreak() {
    // Case 1: Seat 0 buys the LAST Province with 2 Buys remaining -> game does NOT end until Buy phase ends,
    // and on tied VP (both 6 VP), Seat 1 took fewer turns (0 vs 1) -> Seat 1 wins!
    let mut st = blank_custom_state(33);
    let prov = slot(&st, Card::Province);
    st.supply[prov] = 1;
    st.players[0].hand = vec![];
    st.players[0].draw = vec![Card::Copper; 5];
    st.players[1].hand = vec![Card::Province]; // Seat 1 has 6 VP
    st.phase = Phase::Buy;
    st.buys = 2;
    st.coins = 10;

    // Seat 0 buys the 8th (last) Province -> still has 1 Buy and $2 left, so game MUST NOT end yet!
    st.step(prov).unwrap();
    assert!(!st.is_over(), "Game must wait until end of turn to end");
    assert_eq!(st.buys, 1);
    assert_eq!(st.coins, 2);

    // Seat 0 passes the 2nd buy -> ends turn at 6 VP vs Seat 1's 6 VP; turns_taken = [1, 0] -> Seat 1 wins!
    st.step(ACTION_PASS).unwrap();
    assert_eq!(
        st.outcome,
        Some(GameOutcome::Natural {
            winner: Winner::Seat(1),
            vp: [6, 6],
            turns_taken: [1, 0],
        })
    );

    // Case 2: Seat 1 buys the last Province on equal turns [1, 1] with tied VP [6, 6] -> True Draw!
    let mut st2 = blank_custom_state(34);
    let prov2 = slot(&st2, Card::Province);
    st2.supply[prov2] = 1;
    st2.turns_taken = [1, 0];
    st2.turn_player = 1;
    st2.active_seat = 1;
    st2.phase = Phase::Buy;
    st2.buys = 1;
    st2.coins = 8;
    st2.players[0].hand = vec![Card::Province]; // 6 VP
    st2.players[1].draw = vec![Card::Copper; 5];

    st2.step(prov2).unwrap();
    assert_eq!(
        st2.outcome,
        Some(GameOutcome::Natural {
            winner: Winner::Draw,
            vp: [6, 6],
            turns_taken: [1, 1],
        })
    );
    assert_eq!(st2.outcome.unwrap().terminal_reward(0), Some(0.0));
    assert_eq!(st2.outcome.unwrap().terminal_reward(1), Some(0.0));
}

#[test]
fn test_three_pile_ending() {
    let mut st = blank_custom_state(44);
    let est = slot(&st, Card::Estate);
    let fest = slot(&st, Card::Festival);
    let vil = slot(&st, Card::Village);
    st.supply[est] = 0;
    st.supply[fest] = 0;
    st.supply[vil] = 1;
    st.phase = Phase::Buy;
    st.buys = 1;
    st.coins = 3;
    st.players[0].draw = vec![Card::Copper; 5];
    st.players[0].hand = vec![Card::Duchy]; // 3 VP
    st.players[1].hand = vec![Card::Estate]; // 1 VP

    st.step(vil).unwrap();
    assert_eq!(
        st.outcome,
        Some(GameOutcome::Natural {
            winner: Winner::Seat(0),
            vp: [3, 1],
            turns_taken: [1, 0],
        })
    );
}

#[test]
fn test_information_leak_invariance_cellar() {
    // Plan Phase 1 required test:
    // Change one privately discarded card under Cellar while keeping discard count (2)
    // and visible top discard card (Silver) identical -> Opponent's entire observation
    // and legal-action mask MUST stay bit-for-bit identical!
    let make_base = || {
        let mut st = blank_custom_state(101);
        st.players[0].hand = vec![Card::Cellar, Card::Estate, Card::Copper, Card::Silver, Card::Village];
        st.players[0].draw = vec![Card::Gold, Card::Market, Card::Smithy];
        st.players[1].hand = vec![Card::Copper; 5];
        st.step(slot(&st, Card::Cellar)).unwrap();
        st
    };

    // Variant A: P0 discards Estate, then Silver (top discard = Silver, discarded = 2)
    let mut st_a = make_base();
    st_a.step(slot(&st_a, Card::Estate)).unwrap();
    st_a.step(slot(&st_a, Card::Silver)).unwrap();

    // Variant B: P0 discards Copper, then Silver (top discard = Silver, discarded = 2)
    let mut st_b = make_base();
    st_b.step(slot(&st_b, Card::Copper)).unwrap();
    st_b.step(slot(&st_b, Card::Silver)).unwrap();

    // Sanity: P0's own observations MUST differ (P0 knows which card they kept/discarded).
    let obs_p0_a = Observation::from_state(&st_a, 0);
    let obs_p0_b = Observation::from_state(&st_b, 0);
    assert_ne!(obs_p0_a, obs_p0_b);

    // Critical check: P1's ENTIRE observation and legal-action mask MUST be identical!
    let obs_p1_a = Observation::from_state(&st_a, 1);
    let obs_p1_b = Observation::from_state(&st_b, 1);
    assert_eq!(obs_p1_a, obs_p1_b);
    assert_eq!(obs_p1_a.legal_mask, obs_p1_b.legal_mask);

    // Also finish Cellar drawing (with identical top cards of draw pile) and verify P1's obs STILL matches!
    st_a.step(ACTION_PASS).unwrap();
    st_b.step(ACTION_PASS).unwrap();
    let obs_p1_a_after = Observation::from_state(&st_a, 1);
    let obs_p1_b_after = Observation::from_state(&st_b, 1);
    assert_eq!(obs_p1_a_after, obs_p1_b_after);
    assert_eq!(obs_p1_a_after.legal_mask, obs_p1_b_after.legal_mask);
}

#[test]
fn test_information_leak_invariance_harbinger() {
    // Plan Phase 1 required test:
    // Change which non-top discard card Harbinger puts on top of the deck while preserving
    // the public discard top (Silver) -> Opponent's entire observation and mask stay identical!
    let make_base = || {
        let mut st = blank_custom_state(202);
        st.players[0].hand = vec![Card::Harbinger, Card::Village];
        st.players[0].draw = vec![Card::Gold, Card::Smithy]; // Harbinger draws Smithy
        // Discard pile bottom -> top: [Estate, Copper, Silver] (public top = Silver)
        st.players[0].discard = vec![Card::Estate, Card::Copper, Card::Silver];
        st.players[1].hand = vec![Card::Copper; 5];
        st.step(slot(&st, Card::Harbinger)).unwrap();
        assert_eq!(st.pending.last(), Some(&PendingEffect::HarbingerTopdeck { seat: 0 }));
        st
    };

    // Variant A: P0 topdecks Estate (Silver remains on top of discard)
    let mut st_a = make_base();
    st_a.step(slot(&st_a, Card::Estate)).unwrap();
    assert_eq!(st_a.players[0].discard_top(), Some(Card::Silver));
    assert_eq!(st_a.players[0].known_top_card(0), Some(Card::Estate));

    // Variant B: P0 topdecks Copper (Silver remains on top of discard)
    let mut st_b = make_base();
    st_b.step(slot(&st_b, Card::Copper)).unwrap();
    assert_eq!(st_b.players[0].discard_top(), Some(Card::Silver));
    assert_eq!(st_b.players[0].known_top_card(0), Some(Card::Copper));

    // P0's own observation MUST reflect the privately known top card difference.
    let obs_p0_a = Observation::from_state(&st_a, 0);
    let obs_p0_b = Observation::from_state(&st_b, 0);
    assert_ne!(obs_p0_a, obs_p0_b);

    // P1's ENTIRE observation and legal-action mask MUST remain identical!
    let obs_p1_a = Observation::from_state(&st_a, 1);
    let obs_p1_b = Observation::from_state(&st_b, 1);
    assert_eq!(obs_p1_a, obs_p1_b);
    assert_eq!(obs_p1_a.legal_mask, obs_p1_b.legal_mask);
}

#[test]
fn test_safety_cap_truncation_kept_separate_from_draws() {
    let mut st = GameState::new_with_cap(555, 2);
    // Always pass every turn -> hits 2-turn safety cap without emptying any pile.
    while !st.is_over() {
        st.step(ACTION_PASS).unwrap();
    }
    let outcome = st.outcome.unwrap();
    assert!(outcome.is_truncated());
    assert_eq!(outcome.natural_winner(), None);
    assert_eq!(outcome.terminal_reward(0), None, "Truncated cutoff must not emit a draw reward");
}

#[test]
fn test_vassal_nested_and_edge_cases() {
    // 1. Vassal hitting Village when actions == 0 grants +2 Actions and resumes Action phase!
    let mut st = blank_custom_state(301);
    st.players[0].hand = vec![Card::Vassal, Card::Festival];
    st.players[0].draw = vec![Card::Copper, Card::Silver, Card::Village]; // top is Village
    st.players[1].hand = vec![Card::Copper; 5];

    st.step(slot(&st, Card::Vassal)).unwrap();
    assert_eq!(st.actions, 0);
    assert_eq!(st.coins, 2);
    st.step(slot(&st, Card::Village)).unwrap(); // play Village via Vassal
    assert!(st.pending.is_empty());
    assert_eq!(st.phase, Phase::Action, "Village (+2 Actions) via Vassal must resume Action phase");
    assert_eq!(st.actions, 2);
    assert!(st.players[0].hand.contains(&Card::Silver)); // Village drew Silver

    // 2. Vassal hitting non-Action (Gold) leaves Gold in discard without prompting.
    let mut st2 = blank_custom_state(302);
    st2.players[0].hand = vec![Card::Vassal, Card::Copper];
    st2.players[0].draw = vec![Card::Gold];
    st2.players[1].hand = vec![Card::Copper; 5];

    st2.step(slot(&st2, Card::Vassal)).unwrap();
    assert!(st2.pending.is_empty());
    assert_eq!(st2.players[0].discard, vec![Card::Gold]);
    assert_eq!(st2.phase, Phase::Buy);
    assert_eq!(st2.coins, 3); // $2 Vassal + $1 auto-played Copper

    // 3. Vassal hitting Vassal hitting Chapel (double nested pending stack).
    let mut st3 = blank_custom_state(303);
    st3.players[0].hand = vec![Card::Vassal, Card::Estate, Card::Silver];
    st3.players[0].draw = vec![Card::Chapel, Card::Vassal]; // top is Vassal, next is Chapel
    st3.players[1].hand = vec![Card::Copper; 5];

    st3.step(slot(&st3, Card::Vassal)).unwrap();
    assert_eq!(st3.pending.last(), Some(&PendingEffect::VassalPlay { seat: 0, card: Card::Vassal }));
    st3.step(slot(&st3, Card::Vassal)).unwrap(); // play 2nd Vassal -> discards Chapel!
    assert_eq!(st3.coins, 4);
    assert_eq!(st3.pending.last(), Some(&PendingEffect::VassalPlay { seat: 0, card: Card::Chapel }));
    st3.step(slot(&st3, Card::Chapel)).unwrap(); // play Chapel
    assert_eq!(st3.pending.last(), Some(&PendingEffect::ChapelTrash { seat: 0, remaining: 4 }));
    st3.step(slot(&st3, Card::Estate)).unwrap();
    st3.step(ACTION_PASS).unwrap();
    assert!(st3.pending.is_empty());
    assert_eq!(st3.phase, Phase::Buy);
    assert_eq!(st3.trash, vec![Card::Estate]);
    assert_eq!(st3.coins, 6); // $4 from two Vassals + $2 from auto-played Silver
}

#[test]
fn test_harbinger_empty_discard_and_poacher_short_hand_and_basic_actions() {
    // 1. Harbinger whose +1 Card triggers reshuffle leaves discard empty -> auto-skips prompt.
    let mut st = blank_custom_state(401);
    st.players[0].hand = vec![Card::Harbinger];
    st.players[0].draw = vec![];
    st.players[0].discard = vec![Card::Silver];
    st.players[1].hand = vec![Card::Copper; 5];

    st.step(slot(&st, Card::Harbinger)).unwrap();
    assert!(st.pending.is_empty(), "Harbinger must skip prompt when discard is empty after draw");
    assert_eq!(st.phase, Phase::Buy);
    assert_eq!(st.coins, 2);

    // 2. Poacher with 2 empty piles but only 1 card left in hand after draw -> discards 1 and finishes.
    let mut st2 = blank_custom_state(402);
    let est2 = slot(&st2, Card::Estate);
    let cur2 = slot(&st2, Card::Curse);
    st2.supply[est2] = 0;
    st2.supply[cur2] = 0;
    st2.players[0].hand = vec![Card::Poacher];
    st2.players[0].draw = vec![Card::Gold];
    st2.players[1].hand = vec![Card::Copper; 5];

    st2.step(slot(&st2, Card::Poacher)).unwrap();
    assert_eq!(st2.pending.last(), Some(&PendingEffect::PoacherDiscard { seat: 0, remaining: 2 }));
    st2.step(slot(&st2, Card::Gold)).unwrap(); // hand now empty -> auto-completes Poacher!
    assert!(st2.pending.is_empty());
    assert_eq!(st2.phase, Phase::Buy);
    assert_eq!(st2.coins, 1);

    // 3. Village, Festival, Market, Smithy exact gains (+Cards/+Actions/+Buys/+$).
    let mut st3 = blank_custom_state(403);
    st3.players[0].hand = vec![Card::Village, Card::Festival, Card::Market, Card::Smithy];
    st3.players[0].draw = vec![
        Card::Copper, Card::Silver, Card::Gold,
        Card::Estate, Card::Estate,
    ];
    st3.players[1].hand = vec![Card::Copper; 5];

    st3.step(slot(&st3, Card::Village)).unwrap(); // +1 card (Estate), +2 actions -> actions=2
    assert_eq!(st3.actions, 2);
    st3.step(slot(&st3, Card::Festival)).unwrap(); // +2 actions, +1 buy, +$2 -> actions=3, buys=2, coins=2
    assert_eq!((st3.actions, st3.buys, st3.coins), (3, 2, 2));
    st3.step(slot(&st3, Card::Market)).unwrap(); // +1 card (Estate), +1 action, +1 buy, +$1 -> actions=3, buys=3, coins=3
    assert_eq!((st3.actions, st3.buys, st3.coins), (3, 3, 3));
    st3.step(slot(&st3, Card::Smithy)).unwrap(); // +3 cards (Gold, Silver, Copper) -> actions=2, no more actions in hand -> Buy + autoplay (+$6)
    assert_eq!(st3.phase, Phase::Buy);
    assert_eq!(st3.buys, 3);
    assert_eq!(st3.coins, 9); // $2 Festival + $1 Market + $6 Treasures
}

#[test]
fn test_random_opening_exploring_starts_validity_and_conservation() {
    let mut saw_chapel = false;
    let mut saw_festival = false;
    for seed in 1000..1120u64 {
        let st = GameState::new_with_random_opening(seed, 100);
        assert!(!st.is_over());
        assert_eq!(st.turns_taken, [2, 2]);
        assert_eq!(st.turn_number, 3);
        st.check_card_conservation().unwrap();
        for seat in 0..2 {
            assert_eq!(st.players[seat].total_cards(), 12);
            let owned = st.players[seat].total_owned_by_card();
            assert_eq!(owned[Card::Copper.id()], 7);
            assert_eq!(owned[Card::Curse.id()], 0);
            if owned[Card::Chapel.id()] > 0 {
                saw_chapel = true;
            }
            if owned[Card::Festival.id()] > 0 {
                saw_festival = true;
            }
        }
    }
    assert!(saw_chapel && saw_festival, "Random openings must cover Chapel and Festival");
}

#[test]
fn test_workshop_mandatory_gain_and_vassal_interaction() {
    let mut st = blank_custom_state_on_board(KINGDOM_2_BOARD, 501);
    st.players[0].hand = vec![Card::Workshop, Card::Silver, Card::Copper];
    st.players[0].draw = vec![Card::Copper; 5];
    st.players[1].hand = vec![Card::Copper; 5];

    let ws_slot = slot(&st, Card::Workshop);
    let gd_slot = slot(&st, Card::Gardens);
    let mk_slot = slot(&st, Card::Market);
    let init_gardens = st.supply[gd_slot];
    assert_eq!(init_gardens, 8, "Gardens must start with 8 copies in 2-player games");

    // Playing Workshop pushes mandatory GainCard { max_cost: 4 }
    st.step(ws_slot).unwrap();
    assert_eq!(
        st.pending.last(),
        Some(&PendingEffect::GainCard {
            seat: 0,
            max_cost: 4,
            filter: GainFilter::Any,
            dest: GainDestination::Discard,
        })
    );
    let mask = st.legal_action_mask();
    assert!(!mask[ACTION_PASS], "Workshop gain is mandatory when <= $4 piles exist");
    assert!(mask[gd_slot], "Gardens ($4) must be gainable via Workshop");
    assert!(!mask[mk_slot], "Market ($5) must NOT be gainable via Workshop");

    // Gain Gardens -> goes to discard, costs 0 coins and 0 buys, enters Buy phase with $3 and 1 Buy!
    st.step(gd_slot).unwrap();
    assert!(st.pending.is_empty());
    assert_eq!(st.supply[gd_slot], 7);
    assert_eq!(st.players[0].discard.last(), Some(&Card::Gardens));
    assert_eq!(st.phase, Phase::Buy);
    assert_eq!(st.buys, 1);
    assert_eq!(st.coins, 3);

    // Vassal hitting Workshop resolves Workshop before entering Buy phase!
    let mut st2 = blank_custom_state_on_board(KINGDOM_2_BOARD, 502);
    st2.players[0].hand = vec![Card::Vassal, Card::Copper];
    st2.players[0].draw = vec![Card::Workshop];
    st2.players[1].hand = vec![Card::Copper; 5];
    st2.step(slot(&st2, Card::Vassal)).unwrap();
    assert_eq!(st2.pending.last(), Some(&PendingEffect::VassalPlay { seat: 0, card: Card::Workshop }));
    st2.step(slot(&st2, Card::Workshop)).unwrap();
    assert_eq!(
        st2.pending.last(),
        Some(&PendingEffect::GainCard {
            seat: 0,
            max_cost: 4,
            filter: GainFilter::Any,
            dest: GainDestination::Discard,
        })
    );
    st2.step(slot(&st2, Card::Gardens)).unwrap();
    assert!(st2.pending.is_empty());
    assert_eq!(st2.phase, Phase::Buy);
    assert_eq!(st2.coins, 3); // $2 Vassal + $1 Copper

    // If all <= $4 piles are empty, Workshop auto-completes without prompting.
    let mut st3 = blank_custom_state_on_board(KINGDOM_2_BOARD, 503);
    for s in 0..NUM_PILES {
        if st3.board[s].cost() <= 4 {
            st3.supply[s] = 0;
        }
    }
    st3.players[0].hand = vec![Card::Workshop, Card::Gold];
    st3.players[1].hand = vec![Card::Copper; 5];
    st3.step(slot(&st3, Card::Workshop)).unwrap();
    assert!(st3.pending.is_empty());
    assert_eq!(st3.phase, Phase::Buy);
    assert_eq!(st3.coins, 3);
}

#[test]
fn test_gardens_scoring_and_kingdom2_conservation_and_obs_card_ids() {
    assert!(!Card::Gardens.is_action(), "Gardens is Victory only, not Action");
    assert!(Card::Gardens.is_victory());
    assert_eq!(Card::Gardens.initial_supply_2p(), 8);

    // Verify exact floor(total_cards / 10) per Gardens across boundaries (9, 10, 19, 20, 30, 39, 40)
    for (total, expected_per_garden) in [(9usize, 0i32), (10, 1), (19, 1), (20, 2), (30, 3), (39, 3), (40, 4)] {
        let mut p = PlayerState::new_empty();
        p.hand = vec![Card::Gardens; 3];
        p.draw = vec![Card::Copper; total - 3];
        assert_eq!(p.total_cards(), total);
        assert_eq!(p.vp(), 3 * expected_per_garden, "total={}", total);
    }

    // Run random + GardensRush vs BMS games on Kingdom #2 checking conservation & card_ids at every step
    for seed in 0..15u64 {
        let mut st = GameState::new_with_board(KINGDOM_2_BOARD, seed, 50);
        let obs = Observation::from_state(&st, 0);
        for s in 0..NUM_PILES {
            assert_eq!(obs.card_ids[s] as usize, KINGDOM_2_BOARD[s].id());
        }
        let rbot = RandomBot::new(seed + 999);
        st.check_card_conservation().unwrap();
        while !st.is_over() {
            let a = if seed % 2 == 0 {
                rbot.choose_action(&st)
            } else if st.active_seat == 0 {
                BotKind::GardensRush.choose_action(&st)
            } else {
                BotKind::BigMoneySmithy.choose_action(&st)
            };
            st.step(a).unwrap();
            st.check_card_conservation().unwrap();
        }
        let replayed = GameState::replay_with_board(
            KINGDOM_2_BOARD,
            seed,
            st.max_turns_per_player,
            &st.action_log,
        )
        .expect("Kingdom 2 replay must succeed");
        assert_eq!(st, replayed);
    }
}

#[test]
fn test_attacks_and_moat_reactions_shift_active_seat() {
    // 1. Witch + Moat reaction: revealing Moat blocks Curse; declining grants Curse.
    let mut st = blank_custom_state_on_board(ATTACK_ENGINE_BOARD, 601);
    st.players[0].hand = vec![Card::Witch, Card::Copper];
    st.players[0].draw = vec![Card::Silver, Card::Gold];
    st.players[1].hand = vec![Card::Moat, Card::Copper, Card::Copper, Card::Estate, Card::Estate];

    st.step(slot(&st, Card::Witch)).unwrap();
    assert_eq!(st.turn_player, 0);
    assert_eq!(st.active_seat, 1, "Moat reaction must shift active_seat to defender");
    assert_eq!(
        st.pending.last(),
        Some(&PendingEffect::MoatReact {
            seat: 1,
            attacker: 0,
            attack_card: Card::Witch
        })
    );

    // Branch A: Seat 1 reveals Moat -> blocks Curse, Moat stays in Seat 1's hand, control returns to Seat 0.
    let mut st_block = st.clone();
    st_block.step(slot(&st_block, Card::Moat)).unwrap();
    assert!(st_block.pending.is_empty());
    assert_eq!(st_block.active_seat, 0);
    assert_eq!(st_block.supply_of(Card::Curse), 10);
    assert!(st_block.players[1].hand.contains(&Card::Moat));
    assert_eq!(st_block.phase, Phase::Buy);
    assert_eq!(st_block.coins, 6); // Copper + Silver + Gold

    // Branch B: Seat 1 declines Moat (Pass) -> Seat 1 gains a Curse!
    let mut st_hit = st.clone();
    st_hit.step(ACTION_PASS).unwrap();
    assert!(st_hit.pending.is_empty());
    assert_eq!(st_hit.active_seat, 0);
    assert_eq!(st_hit.supply_of(Card::Curse), 9);
    assert_eq!(st_hit.players[1].discard.last(), Some(&Card::Curse));

    // 2. Militia: Seat 1 must discard down to 3 cards (`active_seat == 1`), Pass is illegal.
    let mut st_mil = blank_custom_state_on_board(FIRST_GAME_BOARD, 602);
    st_mil.players[0].hand = vec![Card::Militia, Card::Silver];
    st_mil.players[1].hand = vec![Card::Estate, Card::Estate, Card::Copper, Card::Silver, Card::Gold];
    st_mil.step(slot(&st_mil, Card::Militia)).unwrap();
    assert_eq!(st_mil.coins, 2);
    assert_eq!(st_mil.active_seat, 1);
    assert_eq!(st_mil.pending.last(), Some(&PendingEffect::MilitiaDiscard { seat: 1 }));
    assert!(!st_mil.legal_action_mask()[ACTION_PASS]);
    st_mil.step(slot(&st_mil, Card::Estate)).unwrap();
    assert_eq!(st_mil.active_seat, 1);
    st_mil.step(slot(&st_mil, Card::Estate)).unwrap();
    assert!(st_mil.pending.is_empty());
    assert_eq!(st_mil.active_seat, 0);
    assert_eq!(st_mil.players[1].hand.len(), 3);
    assert_eq!(st_mil.phase, Phase::Buy);
    assert_eq!(st_mil.coins, 4); // $2 Militia + $2 Silver

    // 3. Bureaucrat: attacker gains Silver to top of deck; defender with 2 Victory types must pick one.
    let mut st_bur = blank_custom_state_on_board(FULL_COVERAGE_BOARD, 603);
    st_bur.players[0].hand = vec![Card::Bureaucrat];
    st_bur.players[0].draw = vec![Card::Copper];
    st_bur.players[1].hand = vec![Card::Estate, Card::Duchy, Card::Copper, Card::Copper, Card::Copper];
    st_bur.players[1].draw = vec![Card::Silver];
    st_bur.step(slot(&st_bur, Card::Bureaucrat)).unwrap();
    assert_eq!(st_bur.players[0].known_top_card(0), Some(Card::Silver));
    assert_eq!(st_bur.active_seat, 1);
    assert_eq!(st_bur.pending.last(), Some(&PendingEffect::BureaucratTopdeck { seat: 1 }));
    let bmask = st_bur.legal_action_mask();
    assert!(bmask[slot(&st_bur, Card::Estate)] && bmask[slot(&st_bur, Card::Duchy)]);
    assert!(!bmask[slot(&st_bur, Card::Copper)] && !bmask[ACTION_PASS]);
    st_bur.step(slot(&st_bur, Card::Estate)).unwrap();
    assert_eq!(st_bur.players[1].known_top_card(0), Some(Card::Estate));
    assert_eq!(st_bur.players[1].hand.len(), 4);

    // 4. Bandit: attacker gains Gold to discard; defender revealing [Silver, Gold] picks which to trash,
    // and Copper is NEVER trashed.
    let mut st_ban = blank_custom_state_on_board(ATTACK_ENGINE_BOARD, 604);
    st_ban.players[0].hand = vec![Card::Bandit, Card::Copper];
    st_ban.players[1].hand = vec![Card::Copper; 5];
    st_ban.players[1].draw = vec![Card::Silver, Card::Gold]; // top 2 are Gold, Silver
    st_ban.step(slot(&st_ban, Card::Bandit)).unwrap();
    assert_eq!(st_ban.players[0].discard.last(), Some(&Card::Gold));
    assert_eq!(st_ban.active_seat, 1);
    assert!(matches!(st_ban.pending.last(), Some(PendingEffect::BanditChooseTrash { seat: 1, .. })));
    st_ban.step(slot(&st_ban, Card::Silver)).unwrap(); // trash Silver, discard Gold
    assert_eq!(st_ban.trash, vec![Card::Silver]);
    assert_eq!(st_ban.players[1].discard, vec![Card::Gold]);
    assert_eq!(st_ban.active_seat, 0);

    // Bandit revealing [Copper, Estate] trashes nothing!
    let mut st_ban2 = blank_custom_state_on_board(ATTACK_ENGINE_BOARD, 605);
    st_ban2.players[0].hand = vec![Card::Bandit, Card::Copper];
    st_ban2.players[1].hand = vec![Card::Copper; 5];
    st_ban2.players[1].draw = vec![Card::Estate, Card::Copper];
    st_ban2.step(slot(&st_ban2, Card::Bandit)).unwrap();
    assert!(st_ban2.trash.is_empty());
    assert_eq!(st_ban2.players[1].discard.len(), 2);
}

#[test]
fn test_moneylender_remodel_mine_artisan_council_room_laboratory() {
    // 1. Moneylender: trash Copper -> +$3
    let mut st = blank_custom_state_on_board(FULL_COVERAGE_BOARD, 701);
    st.players[0].hand = vec![Card::Moneylender, Card::Copper, Card::Silver];
    st.players[1].hand = vec![Card::Copper; 5];
    st.step(slot(&st, Card::Moneylender)).unwrap();
    assert_eq!(st.pending.last(), Some(&PendingEffect::MoneylenderTrash { seat: 0 }));
    st.step(slot(&st, Card::Copper)).unwrap();
    assert_eq!(st.trash, vec![Card::Copper]);
    assert_eq!(st.phase, Phase::Buy);
    assert_eq!(st.coins, 5); // $3 Moneylender + $2 Silver

    // 2. Remodel: trash Estate ($2) -> gain card costing up to $4 (e.g., Throne Room)
    let mut st_rem = blank_custom_state_on_board(FULL_COVERAGE_BOARD, 702);
    st_rem.players[0].hand = vec![Card::Remodel, Card::Estate, Card::Copper];
    st_rem.players[1].hand = vec![Card::Copper; 5];
    st_rem.step(slot(&st_rem, Card::Remodel)).unwrap();
    assert!(!st_rem.legal_action_mask()[ACTION_PASS]);
    st_rem.step(slot(&st_rem, Card::Estate)).unwrap();
    let rmask = st_rem.legal_action_mask();
    assert!(rmask[slot(&st_rem, Card::ThroneRoom)]);
    assert!(!rmask[slot(&st_rem, Card::Laboratory)]); // $5 > $4
    st_rem.step(slot(&st_rem, Card::ThroneRoom)).unwrap();
    assert_eq!(st_rem.trash, vec![Card::Estate]);
    assert_eq!(st_rem.players[0].discard.last(), Some(&Card::ThroneRoom));

    // 3. Mine: trash Silver ($3) -> gain Gold ($6) DIRECTLY TO HAND -> auto-played in Buy phase!
    let mut st_mine = blank_custom_state_on_board(FULL_COVERAGE_BOARD, 703);
    st_mine.players[0].hand = vec![Card::Mine, Card::Silver, Card::Estate];
    st_mine.players[1].hand = vec![Card::Copper; 5];
    st_mine.step(slot(&st_mine, Card::Mine)).unwrap();
    let mmask = st_mine.legal_action_mask();
    assert!(mmask[slot(&st_mine, Card::Silver)] && mmask[ACTION_PASS]);
    assert!(!mmask[slot(&st_mine, Card::Estate)]);
    st_mine.step(slot(&st_mine, Card::Silver)).unwrap();
    let gmask = st_mine.legal_action_mask();
    assert!(gmask[slot(&st_mine, Card::Gold)]);
    assert!(!gmask[slot(&st_mine, Card::Laboratory)]); // TreasureOnly!
    st_mine.step(slot(&st_mine, Card::Gold)).unwrap();
    assert_eq!(st_mine.phase, Phase::Buy);
    assert_eq!(st_mine.coins, 3, "Gold gained to hand via Mine must auto-play for $3");

    // 4. Artisan: gain card <= $5 TO HAND, then mandatory topdeck from hand (private!)
    let mut st_art = blank_custom_state_on_board(FULL_COVERAGE_BOARD, 704);
    st_art.actions = 2; // stays in Action phase after Artisan so neither Copper nor Estate auto-plays
    st_art.players[0].hand = vec![Card::Artisan, Card::Estate, Card::Copper];
    st_art.players[0].draw = vec![Card::Silver];
    st_art.players[1].hand = vec![Card::Copper; 5];
    st_art.step(slot(&st_art, Card::Artisan)).unwrap();
    assert!(st_art.legal_action_mask()[slot(&st_art, Card::Laboratory)]);
    assert!(!st_art.legal_action_mask()[slot(&st_art, Card::Gold)]); // $6 > $5
    st_art.step(slot(&st_art, Card::Laboratory)).unwrap();
    assert_eq!(st_art.pending.last(), Some(&PendingEffect::ArtisanTopdeck { seat: 0 }));
    assert!(st_art.players[0].hand.contains(&Card::Laboratory));
    // Test info-leak invariance between topdecking Estate vs Copper while still in Action phase!
    let mut st_art_a = st_art.clone();
    let mut st_art_b = st_art.clone();
    st_art_a.step(slot(&st_art_a, Card::Estate)).unwrap();
    st_art_b.step(slot(&st_art_b, Card::Copper)).unwrap();
    assert_eq!(st_art_a.players[0].known_top_card(0), Some(Card::Estate));
    assert_eq!(st_art_b.players[0].known_top_card(0), Some(Card::Copper));
    assert_ne!(Observation::from_state(&st_art_a, 0), Observation::from_state(&st_art_b, 0));
    assert_eq!(Observation::from_state(&st_art_a, 1), Observation::from_state(&st_art_b, 1));

    // 5. Laboratory (+2 Cards, +1 Action) + Council Room (+4 Cards, +1 Buy, opp +1 Card; NOT blocked by Moat!)
    let mut st_cr = blank_custom_state_on_board(FULL_COVERAGE_BOARD, 705);
    st_cr.players[0].hand = vec![Card::Laboratory, Card::CouncilRoom];
    st_cr.players[0].draw = vec![Card::Copper; 6];
    st_cr.players[1].hand = vec![Card::Copper; 5];
    st_cr.players[1].draw = vec![Card::Gold];
    st_cr.step(slot(&st_cr, Card::Laboratory)).unwrap();
    assert_eq!(st_cr.actions, 1);
    assert_eq!(st_cr.players[0].hand.len(), 3); // CouncilRoom + 2 Copper
    st_cr.step(slot(&st_cr, Card::CouncilRoom)).unwrap();
    assert_eq!(st_cr.phase, Phase::Buy);
    assert_eq!(st_cr.buys, 2);
    assert_eq!(st_cr.coins, 6);
    assert_eq!(st_cr.players[1].hand.len(), 6, "Opponent must draw 1 card from Council Room");
    assert!(st_cr.players[1].hand.contains(&Card::Gold));
}

#[test]
fn test_throne_room_double_play_nested_and_attacks() {
    // 1. Nested Throne Room -> Throne Room -> (Laboratory twice, Militia twice interrupting defender!)
    let mut st = blank_custom_state_on_board(ATTACK_ENGINE_BOARD, 801);
    // Keep exact card conservation counts: start from blank board then pull played cards out of supply!
    let take = |s: &mut GameState, c: Card, n: u8| {
        let sl = s.slot_of(c).unwrap();
        s.supply[sl] -= n;
    };
    take(&mut st, Card::ThroneRoom, 2);
    take(&mut st, Card::Laboratory, 1);
    take(&mut st, Card::Militia, 1);
    take(&mut st, Card::Copper, 14);
    take(&mut st, Card::Estate, 6);
    st.players[0].hand = vec![Card::ThroneRoom, Card::ThroneRoom, Card::Laboratory, Card::Militia];
    st.players[0].draw = vec![Card::Copper; 9];
    st.players[1].hand = vec![Card::Estate, Card::Estate, Card::Estate, Card::Copper, Card::Copper];
    st.players[1].draw = vec![Card::Estate, Card::Estate, Card::Estate, Card::Copper, Card::Copper, Card::Copper];
    // Adjust supply back to standard conservation: Copper total=60 (46+14), Estate total=14 (8+6)
    st.supply[slot(&st, Card::Copper)] = 46;
    st.supply[slot(&st, Card::Estate)] = 8;
    st.check_card_conservation().unwrap();

    // Play TR #1 -> choose TR #2
    st.step(slot(&st, Card::ThroneRoom)).unwrap();
    st.step(slot(&st, Card::ThroneRoom)).unwrap();
    st.check_card_conservation().unwrap();
    // TR #2 play #1 -> choose Laboratory (plays twice: +4 cards, +2 actions!)
    st.step(slot(&st, Card::Laboratory)).unwrap();
    assert_eq!(st.actions, 2);
    // TR #2 play #2 -> choose Militia (plays twice: +$4 total, interrupts Seat 1 on play #1 down to 3 cards!)
    assert_eq!(st.pending.last(), Some(&PendingEffect::ThroneRoomChoose { seat: 0 }));
    st.step(slot(&st, Card::Militia)).unwrap();
    assert_eq!(st.coins, 2);
    assert_eq!(st.active_seat, 1);
    st.step(slot(&st, Card::Estate)).unwrap();
    st.step(slot(&st, Card::Estate)).unwrap();
    // After play #1 finishes, ReplayAction(Militia) triggers play #2 -> +$2 more (total $4), Seat 1 already at 3 cards!
    assert!(st.pending.is_empty());
    assert_eq!(st.active_seat, 0);
    assert_eq!(st.phase, Phase::Buy);
    assert_eq!(st.players[1].hand.len(), 3);
    assert_eq!(st.coins, 4 + 4); // $4 from 2x Militia + 4 drawn Coppers
    st.check_card_conservation().unwrap();
}

#[test]
fn test_library_skip_actions_reshuffle_and_info_hiding() {
    let mut st = blank_custom_state_on_board(FULL_COVERAGE_BOARD, 901);
    // Hand starts with [Library, Copper, Copper] -> after playing Library, hand has 2 Coppers (needs 5 more to hit 7).
    // Draw pile (top -> bottom): Laboratory (skip!), Silver (auto), Sentry (skip!), Gold (auto).
    // Discard pile: [Copper, Copper, Copper] -> triggers reshuffle WITHOUT shuffling skipped [Laboratory, Sentry]!
    st.players[0].hand = vec![Card::Library, Card::Copper, Card::Copper];
    st.players[0].draw = vec![Card::Gold, Card::Sentry, Card::Silver, Card::Laboratory];
    st.players[0].discard = vec![Card::Copper, Card::Copper, Card::Copper];
    st.players[1].hand = vec![Card::Copper; 5];

    st.step(slot(&st, Card::Library)).unwrap();
    assert_eq!(
        st.pending.last(),
        Some(&PendingEffect::LibraryPrompt {
            seat: 0,
            drawn_action: Card::Laboratory
        })
    );
    // Info hiding check: opponent's observation must NOT expose drawn_action on pile features!
    let opp_obs_mid = Observation::from_state(&st, 1);
    assert_eq!(opp_obs_mid.pile_feats[slot(&st, Card::Laboratory)][36], 0.0);

    // Skip Laboratory (Pass) -> auto-draws Silver, then stops on Sentry!
    st.step(ACTION_PASS).unwrap();
    assert_eq!(st.players[0].set_aside, vec![Card::Laboratory]);
    assert_eq!(
        st.pending.last(),
        Some(&PendingEffect::LibraryPrompt {
            seat: 0,
            drawn_action: Card::Sentry
        })
    );
    // Skip Sentry (Pass) -> auto-draws Gold, reshuffles discard [3 Coppers] (NOT set_aside!), draws 3 Coppers to hit 7!
    st.step(ACTION_PASS).unwrap();
    assert!(st.pending.is_empty());
    assert!(st.players[0].set_aside.is_empty());
    assert_eq!(st.shuffle_counts[0], 1);
    assert_eq!(st.players[0].discard, vec![Card::Laboratory, Card::Sentry]);
    assert_eq!(st.phase, Phase::Buy);
    // 5 Coppers + 1 Silver + 1 Gold = $10 auto-played!
    assert_eq!(st.coins, 10);
}

#[test]
fn test_sentry_trash_discard_order_and_information_leak_invariance() {
    let make_sentry_state = || {
        let mut st = blank_custom_state_on_board(FULL_COVERAGE_BOARD, 950);
        st.players[0].hand = vec![Card::Sentry, Card::Laboratory];
        // Draw bottom -> top: [Estate, Gold, Silver] -> Sentry +1 Card draws Silver, then looks at [Gold, Estate]
        st.players[0].draw = vec![Card::Estate, Card::Gold, Card::Silver];
        st.players[1].hand = vec![Card::Copper; 5];
        st.step(slot(&st, Card::Sentry)).unwrap();
        st
    };

    // 1. Test Trash -> Discard -> empty
    let mut st1 = make_sentry_state();
    assert!(matches!(st1.pending.last(), Some(PendingEffect::SentryTrash { seat: 0, count: 2, .. })));
    // Trash Estate, stop trashing (Pass), keep Gold (Pass -> auto-topdeck Gold)
    st1.step(slot(&st1, Card::Estate)).unwrap();
    st1.step(ACTION_PASS).unwrap(); // finish trash -> SentryDiscard [Gold]
    assert!(matches!(st1.pending.last(), Some(PendingEffect::SentryDiscard { seat: 0, count: 1, .. })));
    st1.step(ACTION_PASS).unwrap(); // finish discard -> auto-topdeck Gold!
    assert!(st1.pending.is_empty());
    assert_eq!(st1.trash, vec![Card::Estate]);
    assert_eq!(st1.players[0].known_top_card(0), Some(Card::Gold));

    // 2. Plan Phase 1 canonical Sentry information-leak test:
    // Keep BOTH [Gold, Estate], then choose Order A (Gold on top) vs Order B (Estate on top).
    // P0's observation MUST differ; P1's ENTIRE observation & legal_mask MUST stay bit-for-bit identical!
    let mut st_keep = make_sentry_state();
    // Mid-Sentry observation of P1 must NOT leak revealed cards either!
    let obs_p1_mid = Observation::from_state(&st_keep, 1);
    assert_eq!(obs_p1_mid.pile_feats[slot(&st_keep, Card::Gold)][36], 0.0);
    assert_eq!(obs_p1_mid.pile_feats[slot(&st_keep, Card::Estate)][36], 0.0);

    st_keep.step(ACTION_PASS).unwrap(); // trash none
    st_keep.step(ACTION_PASS).unwrap(); // discard none -> SentryOrder
    assert!(matches!(st_keep.pending.last(), Some(PendingEffect::SentryOrder { seat: 0, .. })));

    let mut st_a = st_keep.clone();
    let mut st_b = st_keep.clone();
    st_a.step(slot(&st_a, Card::Gold)).unwrap(); // Gold on top, Estate second
    st_b.step(slot(&st_b, Card::Estate)).unwrap(); // Estate on top, Gold second

    assert_eq!(st_a.players[0].known_top_card(0), Some(Card::Gold));
    assert_eq!(st_a.players[0].known_top_card(1), Some(Card::Estate));
    assert_eq!(st_b.players[0].known_top_card(0), Some(Card::Estate));
    assert_eq!(st_b.players[0].known_top_card(1), Some(Card::Gold));

    assert_ne!(Observation::from_state(&st_a, 0), Observation::from_state(&st_b, 0));
    let obs_p1_a = Observation::from_state(&st_a, 1);
    let obs_p1_b = Observation::from_state(&st_b, 1);
    assert_eq!(obs_p1_a, obs_p1_b, "Changing P0's private Sentry order must not leak to P1");
    assert_eq!(obs_p1_a.legal_mask, obs_p1_b.legal_mask);
}

#[test]
fn test_random_26_card_kingdoms_conservation_replay_and_disjoint_split() {
    // 1. Verify Train vs Test splits are 100% disjoint and cover all 26 kingdom cards.
    let mut seen_cards = [false; 33];
    for s in 0..300u64 {
        let tr = sample_random_board(s, KingdomSplit::Train);
        assert!(!is_heldout_test_kingdom(&tr), "Train board leaked into test split");
        for &c in &tr[7..] {
            seen_cards[c.id()] = true;
        }
    }
    for s in 0..100u64 {
        let te = sample_random_board(s, KingdomSplit::Test);
        assert!(is_heldout_test_kingdom(&te), "Test board must satisfy test split predicate");
    }
    for cid in 7..33 {
        assert!(seen_cards[cid], "Kingdom card id {} never sampled", cid);
    }

    // 2. Run 40 full games across random Base 2E kingdoms (20 random-policy + 20 BigMoneyBest vs BigMoney)
    // checking exact card conservation at EVERY single decision and deterministic replay!
    for seed in 0..40u64 {
        let board = if seed == 0 {
            FIRST_GAME_BOARD
        } else if seed == 1 {
            ATTACK_ENGINE_BOARD
        } else if seed == 2 {
            FULL_COVERAGE_BOARD
        } else {
            sample_random_board(seed + 50_000, KingdomSplit::Train)
        };
        let mut st = GameState::new_with_board(board, seed + 10_000, 45);
        let rbot = RandomBot::new(seed + 12345);
        st.check_card_conservation().unwrap();
        while !st.is_over() {
            let a = if seed % 2 == 0 {
                rbot.choose_action(&st)
            } else if st.active_seat == 0 {
                BotKind::BigMoneyBest.choose_action(&st)
            } else {
                BotKind::BigMoney.choose_action(&st)
            };
            st.step(a).unwrap();
            st.check_card_conservation().unwrap();
        }
        let replayed = GameState::replay_with_board(
            board,
            seed + 10_000,
            st.max_turns_per_player,
            &st.action_log,
        )
        .expect("26-card replay must succeed");
        assert_eq!(st, replayed);
    }
}

