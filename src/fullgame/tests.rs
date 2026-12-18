use crate::fullgame::bots::FullBotKind;
use crate::fullgame::cards::{CardId, KINGDOM_PRESETS};
use crate::fullgame::engine::random_kingdom;
use crate::fullgame::state::{
    DecisionPrompt, FullGameState, Phase, PlayerCommand,
};

fn test_kingdom_with(required: &[CardId]) -> Vec<CardId> {
    let mut k: Vec<CardId> = required.to_vec();
    for &c in &CardId::BASE2E_KINGDOM {
        if k.len() == 10 {
            break;
        }
        if !k.contains(&c) {
            k.push(c);
        }
    }
    k
}

#[test]
fn supply_scaling_2p_3p_4p_including_gardens() {
    let k = test_kingdom_with(&[CardId::Gardens]);

    let g2 = FullGameState::new(2, k.clone(), 1).unwrap();
    assert_eq!(g2.supply_count(CardId::Copper), 46);
    assert_eq!(g2.supply_count(CardId::Estate), 8);
    assert_eq!(g2.supply_count(CardId::Duchy), 8);
    assert_eq!(g2.supply_count(CardId::Province), 8);
    assert_eq!(g2.supply_count(CardId::Gardens), 8);
    assert_eq!(g2.supply_count(CardId::Curse), 10);
    g2.verify_card_conservation().unwrap();

    let g3 = FullGameState::new(3, k.clone(), 1).unwrap();
    assert_eq!(g3.supply_count(CardId::Copper), 39);
    assert_eq!(g3.supply_count(CardId::Estate), 12);
    assert_eq!(g3.supply_count(CardId::Duchy), 12);
    assert_eq!(g3.supply_count(CardId::Province), 12);
    assert_eq!(g3.supply_count(CardId::Gardens), 12);
    assert_eq!(g3.supply_count(CardId::Curse), 20);
    g3.verify_card_conservation().unwrap();

    let g4 = FullGameState::new(4, k, 1).unwrap();
    assert_eq!(g4.supply_count(CardId::Copper), 32);
    assert_eq!(g4.supply_count(CardId::Estate), 12);
    assert_eq!(g4.supply_count(CardId::Province), 12);
    assert_eq!(g4.supply_count(CardId::Gardens), 12);
    assert_eq!(g4.supply_count(CardId::Curse), 30);
    g4.verify_card_conservation().unwrap();
}

#[test]
fn manual_treasures_and_play_all_treasures_with_merchant() {
    let k = test_kingdom_with(&[CardId::Merchant]);
    let mut g = FullGameState::new(2, k, 10).unwrap();
    // Set P0 to Action phase with Merchant + Copper + Silver + Silver
    g.phase = Phase::Action;
    g.actions = 1;
    g.buys = 1;
    g.coins = 0;
    g.players[0].hand = vec![
        CardId::Merchant,
        CardId::Copper,
        CardId::Silver,
        CardId::Silver,
    ];
    g.players[0].draw = vec![CardId::Estate; 5];

    g.submit(0, PlayerCommand::PlayAction { card: CardId::Merchant })
        .unwrap();
    // Auto-advanced to Buy phase since no Actions left in hand
    assert_eq!(g.phase, Phase::Buy);
    assert_eq!(g.merchant_bonus, 1);

    // PlayAllTreasures gives Copper ($1) + Silver ($2 + $1 Merchant) + Silver ($2) = $6
    g.submit(0, PlayerCommand::PlayAllTreasures).unwrap();
    assert_eq!(g.coins, 6);

    // Buy Silver, then trying to play a treasure after buying must error
    g.players[0].hand.push(CardId::Copper);
    g.buys = 2;
    g.submit(0, PlayerCommand::BuyCard { card: CardId::Silver })
        .unwrap();
    assert!(g
        .submit(0, PlayerCommand::PlayTreasure { card: CardId::Copper })
        .is_err());
}

#[test]
fn witch_and_moat_3p_clockwise_order_and_last_curse() {
    let k = test_kingdom_with(&[CardId::Witch, CardId::Moat]);
    let mut g = FullGameState::new(3, k, 77).unwrap();
    // Only 1 Curse left in Supply! P0 plays Witch.
    // P1 holds Moat and blocks -> P2 should get the single remaining Curse!
    g.supply_pile_mut(CardId::Curse).unwrap().count = 1;
    g.phase = Phase::Action;
    g.actions = 1;
    g.players[0].hand = vec![CardId::Witch, CardId::Copper];
    g.players[1].hand = vec![CardId::Moat, CardId::Copper, CardId::Copper, CardId::Estate, CardId::Estate];
    g.players[2].hand = vec![CardId::Copper; 5];

    g.submit(0, PlayerCommand::PlayAction { card: CardId::Witch })
        .unwrap();

    // P1 must be prompted to reveal Moat
    assert_eq!(g.active_seat, 1);
    assert!(matches!(
        g.current_prompt(),
        Some(DecisionPrompt::ChooseOption {
            source_card: CardId::Moat,
            ..
        })
    ));
    // P1 reveals Moat (option 0)
    g.submit(1, PlayerCommand::ChooseOption { index: 0 })
        .unwrap();

    // P1 received 0 Curses, P2 received the 1 remaining Curse, turn returned to P0
    assert!(!g.players[1].discard.contains(&CardId::Curse));
    assert!(g.players[2].discard.contains(&CardId::Curse));
    assert_eq!(g.supply_count(CardId::Curse), 0);
    assert_eq!(g.active_seat, 0);
}

#[test]
fn militia_3p_discard_down_to_3_in_turn_order() {
    let k = test_kingdom_with(&[CardId::Militia]);
    let mut g = FullGameState::new(3, k, 99).unwrap();
    g.phase = Phase::Action;
    g.actions = 1;
    g.players[0].hand = vec![CardId::Militia, CardId::Copper];
    g.players[1].hand = vec![
        CardId::Estate,
        CardId::Estate,
        CardId::Copper,
        CardId::Copper,
        CardId::Copper,
    ];
    g.players[2].hand = vec![CardId::Estate, CardId::Copper, CardId::Copper, CardId::Silver];

    g.submit(0, PlayerCommand::PlayAction { card: CardId::Militia })
        .unwrap();
    assert_eq!(g.coins, 2);
    // P1 discards 2 cards
    assert_eq!(g.active_seat, 1);
    g.submit(1, PlayerCommand::ChooseCard { card: CardId::Estate }).unwrap();
    assert_eq!(g.active_seat, 1);
    g.submit(1, PlayerCommand::ChooseCard { card: CardId::Estate }).unwrap();
    assert_eq!(g.players[1].hand.len(), 3);

    // Now P2 discards 1 card
    assert_eq!(g.active_seat, 2);
    g.submit(2, PlayerCommand::ChooseCard { card: CardId::Estate }).unwrap();
    assert_eq!(g.players[2].hand.len(), 3);

    // Control returns to P0
    assert_eq!(g.active_seat, 0);
    assert!(g.players[1].discard.contains(&CardId::Estate));
    assert!(g.players[2].discard.contains(&CardId::Estate));
}

#[test]
fn bureaucrat_reveals_hand_when_no_victory_and_prompts_when_multiple_victory_types() {
    let k = test_kingdom_with(&[CardId::Bureaucrat]);
    let mut g = FullGameState::new(3, k, 55).unwrap();
    g.phase = Phase::Action;
    g.actions = 1;
    g.players[0].hand = vec![CardId::Bureaucrat, CardId::Copper];
    // P1 has NO victory cards -> auto-reveals hand
    g.players[1].hand = vec![CardId::Copper; 5];
    // P2 has Estate + Duchy -> prompted to choose which Victory card to topdeck
    g.players[2].hand = vec![CardId::Estate, CardId::Duchy, CardId::Copper, CardId::Copper, CardId::Copper];

    g.submit(0, PlayerCommand::PlayAction { card: CardId::Bureaucrat }).unwrap();
    // P0 gained Silver onto top of deck
    assert_eq!(g.players[0].draw.last(), Some(&CardId::Silver));
    // P1 skipped automatically with reveal log; P2 must now choose between Estate & Duchy
    assert_eq!(g.active_seat, 2);
    assert!(g.log.iter().any(|e| e.public_text.contains("no Victory cards")));

    g.submit(2, PlayerCommand::ChooseCard { card: CardId::Estate }).unwrap();
    assert_eq!(g.players[2].draw.last(), Some(&CardId::Estate));
    assert_eq!(g.active_seat, 0);
}

#[test]
fn throne_room_nested_and_double_execution() {
    let k = test_kingdom_with(&[CardId::ThroneRoom, CardId::Smithy, CardId::Festival]);
    let mut g = FullGameState::new(2, k, 5).unwrap();
    g.phase = Phase::Action;
    g.actions = 1;
    g.players[0].hand = vec![CardId::ThroneRoom, CardId::ThroneRoom, CardId::Festival];
    g.players[0].draw = vec![CardId::Copper; 6];

    // Play Throne Room #1 -> choose Throne Room #2
    g.submit(
        0,
        PlayerCommand::PlayAction {
            card: CardId::ThroneRoom,
        },
    )
    .unwrap();
    g.submit(
        0,
        PlayerCommand::ChooseCard {
            card: CardId::ThroneRoom,
        },
    )
    .unwrap();
    // 1st resolution of Throne Room #2 -> choose Festival (plays Festival twice: +4A +2B +$4)
    g.submit(
        0,
        PlayerCommand::ChooseCard {
            card: CardId::Festival,
        },
    )
    .unwrap();
    // 2nd resolution of Throne Room #2 auto-skips (no Actions left in hand) -> Buy phase!
    assert_eq!(g.actions, 4);
    assert_eq!(g.buys, 3); // 1 starting + 2 from Festival x2
    assert_eq!(g.coins, 4);
    assert_eq!(g.phase, Phase::Buy);
}

#[test]
fn sentry_trash_discard_keep_and_reorder() {
    let k = test_kingdom_with(&[CardId::Sentry]);
    let mut g = FullGameState::new(2, k, 12).unwrap();
    g.phase = Phase::Action;
    g.actions = 1;
    g.players[0].hand = vec![CardId::Sentry];
    // Top of deck is last(): draws Estate (+1 Card), then Sentry inspects Gold (top) and Silver (2nd).
    g.players[0].draw = vec![CardId::Copper, CardId::Silver, CardId::Gold, CardId::Estate];

    g.submit(0, PlayerCommand::PlayAction { card: CardId::Sentry })
        .unwrap();
    assert_eq!(g.players[0].hand, vec![CardId::Estate]);
    // Keep Gold (index 2), Keep Silver (index 2)
    g.submit(0, PlayerCommand::ChooseOption { index: 2 }).unwrap();
    g.submit(0, PlayerCommand::ChooseOption { index: 2 }).unwrap();
    // Reorder: put Silver (index 1) on top!
    g.submit(0, PlayerCommand::ChooseOption { index: 1 }).unwrap();

    assert_eq!(g.players[0].draw.last(), Some(&CardId::Silver));
    assert_eq!(g.players[0].draw[g.players[0].draw.len() - 2], CardId::Gold);
    assert_eq!(g.players[0].known_top_count, 2);
}

#[test]
fn library_skips_action_and_discards_set_aside() {
    let k = test_kingdom_with(&[CardId::Library, CardId::Village]);
    let mut g = FullGameState::new(2, k, 20).unwrap();
    g.phase = Phase::Action;
    g.actions = 1;
    g.players[0].hand = vec![CardId::Library, CardId::Copper, CardId::Copper];
    // Top of deck is last(): draws Copper, Village (prompt!), Copper, Copper, Copper, Copper
    g.players[0].draw = vec![
        CardId::Gold,
        CardId::Copper,
        CardId::Copper,
        CardId::Copper,
        CardId::Copper,
        CardId::Village,
        CardId::Copper,
    ];
    g.players[0].discard.clear();

    g.submit(0, PlayerCommand::PlayAction { card: CardId::Library })
        .unwrap();
    assert_eq!(g.players[0].hand.len(), 3); // 2 starting + 1 Copper drawn before Village
    // Set aside Village (option 1)
    g.submit(0, PlayerCommand::ChooseOption { index: 1 }).unwrap();

    assert_eq!(g.players[0].hand.len(), 7);
    assert!(g.players[0].set_aside.is_empty());
    assert_eq!(g.players[0].discard, vec![CardId::Village]);
}

#[test]
fn bandit_mine_remodel_artisan_bureaucrat_moneylender_workshop_council_room() {
    // Bandit: defender chooses between Gold and Silver
    let k = test_kingdom_with(&[
        CardId::Bandit,
        CardId::Mine,
        CardId::Remodel,
        CardId::Artisan,
        CardId::Bureaucrat,
        CardId::Moneylender,
        CardId::Workshop,
        CardId::CouncilRoom,
        CardId::Gardens,
    ]);
    let mut g = FullGameState::new(2, k, 33).unwrap();
    g.phase = Phase::Action;
    g.actions = 10;
    g.players[0].hand = vec![
        CardId::Bandit,
        CardId::Mine,
        CardId::Remodel,
        CardId::Artisan,
        CardId::Moneylender,
        CardId::Workshop,
        CardId::CouncilRoom,
        CardId::Copper,
        CardId::Copper,
        CardId::Estate,
    ];
    g.players[1].draw = vec![CardId::Silver, CardId::Gold];
    g.players[1].discard.clear();

    // 1. Bandit -> P0 gains Gold, P1 chooses Silver to trash
    g.submit(0, PlayerCommand::PlayAction { card: CardId::Bandit }).unwrap();
    assert!(g.players[0].discard.contains(&CardId::Gold));
    assert_eq!(g.active_seat, 1);
    g.submit(1, PlayerCommand::ChooseCard { card: CardId::Silver }).unwrap();
    assert!(g.trash.contains(&CardId::Silver));
    assert!(g.players[1].discard.contains(&CardId::Gold));
    assert_eq!(g.active_seat, 0);

    // 2. Moneylender -> trash Copper for +$3
    g.submit(0, PlayerCommand::PlayAction { card: CardId::Moneylender }).unwrap();
    g.submit(0, PlayerCommand::ChooseOption { index: 0 }).unwrap();
    assert_eq!(g.coins, 3);

    // 3. Mine -> trash Copper, gain Silver directly to hand!
    g.submit(0, PlayerCommand::PlayAction { card: CardId::Mine }).unwrap();
    g.submit(0, PlayerCommand::ChooseCard { card: CardId::Copper }).unwrap();
    g.submit(0, PlayerCommand::ChooseCard { card: CardId::Silver }).unwrap();
    assert!(g.players[0].hand.contains(&CardId::Silver));

    // 4. Remodel -> trash Estate ($2), gain Gardens ($4)
    g.submit(0, PlayerCommand::PlayAction { card: CardId::Remodel }).unwrap();
    g.submit(0, PlayerCommand::ChooseCard { card: CardId::Estate }).unwrap();
    g.submit(0, PlayerCommand::ChooseCard { card: CardId::Gardens }).unwrap();
    assert!(g.players[0].discard.contains(&CardId::Gardens));

    // 5. Workshop -> gain Gardens ($4)
    g.submit(0, PlayerCommand::PlayAction { card: CardId::Workshop }).unwrap();
    g.submit(0, PlayerCommand::ChooseCard { card: CardId::Gardens }).unwrap();

    // 6. Artisan -> gain Bandit ($5) to hand, put Silver onto top of deck
    g.submit(0, PlayerCommand::PlayAction { card: CardId::Artisan }).unwrap();
    g.submit(0, PlayerCommand::ChooseCard { card: CardId::Bandit }).unwrap();
    assert!(g.players[0].hand.contains(&CardId::Bandit));
    g.submit(0, PlayerCommand::ChooseCard { card: CardId::Silver }).unwrap();
    assert_eq!(g.players[0].draw.last(), Some(&CardId::Silver));

    // 7. Council Room -> +1 Buy and P1 draws 1 card
    let p1_before = g.players[1].hand.len();
    g.submit(0, PlayerCommand::PlayAction { card: CardId::CouncilRoom }).unwrap();
    assert_eq!(g.buys, 2);
    assert_eq!(g.players[1].hand.len(), p1_before + 1);

    // Gardens VP scales with floor(total_cards / 10)
    let total = g.player_total_cards(0);
    let owned_gardens = *g.player_owned_counts(0).get(&CardId::Gardens).unwrap_or(&0) as i32;
    assert_eq!(owned_gardens, 2);
    assert!(g.player_vp(0) >= owned_gardens * (total / 10) as i32);
}

#[test]
fn bots_complete_2p_3p_4p_games_across_all_presets_and_random_kingdoms_with_conservation() {
    let bots = [
        FullBotKind::Tactical,
        FullBotKind::BigMoneyAction,
        FullBotKind::BigMoney,
        FullBotKind::Tactical,
    ];

    for (idx, preset) in KINGDOM_PRESETS.iter().enumerate() {
        let num_players = 2 + (idx % 3); // tests 2P, 3P, and 4P!
        let mut g = FullGameState::new(num_players, preset.cards.to_vec(), 1000 + idx as u64)
            .expect("preset kingdom valid");
        let mut steps = 0usize;
        while !g.is_over() {
            let seat = g.active_seat;
            let cmd = bots[seat].choose_command(&g);
            g.submit(seat, cmd)
                .unwrap_or_else(|e| panic!("Bot made illegal move in {}: {}", preset.id, e));
            steps += 1;
            if steps % 50 == 0 {
                g.verify_card_conservation().unwrap();
            }
            assert!(steps < 20_000, "Game stuck in {}", preset.id);
        }
        g.verify_card_conservation().unwrap();
        let outcome = g.outcome.as_ref().unwrap();
        assert!(!outcome.winners.is_empty());
        assert_eq!(outcome.standings.len(), num_players);
    }

    // Also run 6 seeded random 4-player kingdoms
    for seed in 1..=6u64 {
        let k = random_kingdom(seed * 999);
        let mut g = FullGameState::new(4, k, seed * 999).unwrap();
        while !g.is_over() {
            let seat = g.active_seat;
            let cmd = bots[seat].choose_command(&g);
            g.submit(seat, cmd).unwrap();
        }
        g.verify_card_conservation().unwrap();
    }
}
