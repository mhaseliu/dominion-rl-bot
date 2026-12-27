use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use dominion::bots::BotKind;
use dominion::card::{board_from_name, KINGDOM_1_BOARD};
use dominion::eval::{generate_saved_midgame_suite, run_paired_match_on_board, MatchSummary};
use dominion::replay::record_bot_game_replay_on_board;
use dominion::server::{run_server_with_options, ServerOptions};
use serde::Serialize;

#[derive(Serialize)]
struct CalibrationReport {
    kingdom_id: String,
    cards: Vec<String>,
    rule_simplification: String,
    engine_vs_big_money: MatchSummary,
    engine_vs_big_money_smithy: MatchSummary,
    big_money_smithy_vs_big_money: MatchSummary,
}

fn print_summary(s: &MatchSummary) {
    println!(
        "{} vs {} ({} seat-swapped pairs, {} games):",
        s.bot_a, s.bot_b, s.num_pairs, s.total_games
    );
    println!(
        "  Score: {:.2}%  95% CI: [{:.2}%, {:.2}%]  (W/L/D = {}/{}/{}, trunc={})",
        s.mean_pair_score * 100.0,
        s.ci95_low * 100.0,
        s.ci95_high * 100.0,
        s.a_wins,
        s.b_wins,
        s.draws,
        s.truncated_games
    );
    println!(
        "  Seat0: {:.2}% | Seat1: {:.2}% | Avg VP: {:.1} vs {:.1} | Avg turns: {:.1} | Avg decisions: {:.1}",
        s.a_score_as_seat0 * 100.0,
        s.a_score_as_seat1 * 100.0,
        s.avg_a_vp,
        s.avg_b_vp,
        s.avg_turns_per_player,
        s.avg_decisions
    );
}

fn print_usage() {
    eprintln!("Usage:");
    eprintln!("  dominion calibrate [--kingdom kingdom1|kingdom2] [--pairs N] [--seed S] [--out PATH]");
    eprintln!("  dominion gen-midgames [--count N] [--seed S] [--out PATH]");
    eprintln!("  dominion dump-replay [--kingdom kingdom1|kingdom2] --seat0 BOT --seat1 BOT [--seed S] --out PATH");
    eprintln!("  dominion serve [--addr 127.0.0.1:7878] [--replays-dir replays] [--rl-weights PATH] [--public]");
    eprintln!("Bots: big_money | big_money_smithy | engine | gardens_rush");
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        print_usage();
        std::process::exit(1);
    }

    match args[1].as_str() {
        "calibrate" => {
            let mut kingdom_name = "kingdom1".to_string();
            let mut pairs: usize = 500;
            let mut base_seed: u64 = 10_000;
            let mut out_path: Option<PathBuf> = None;

            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--kingdom" => {
                        kingdom_name = args[i + 1].clone();
                        i += 2;
                    }
                    "--pairs" => {
                        pairs = args[i + 1].parse().expect("valid --pairs");
                        i += 2;
                    }
                    "--seed" => {
                        base_seed = args[i + 1].parse().expect("valid --seed");
                        i += 2;
                    }
                    "--out" => {
                        out_path = Some(PathBuf::from(&args[i + 1]));
                        i += 2;
                    }
                    _ => {
                        eprintln!("Unknown arg: {}", args[i]);
                        std::process::exit(1);
                    }
                }
            }

            let board = board_from_name(&kingdom_name).unwrap_or_else(|| {
                eprintln!("Unknown kingdom: {} (expected kingdom1 or kingdom2)", kingdom_name);
                std::process::exit(1);
            });
            let primary_bot = if kingdom_name.to_ascii_lowercase().contains('2')
                || kingdom_name.to_ascii_lowercase().contains("garden")
            {
                BotKind::GardensRush
            } else {
                BotKind::Engine
            };

            let t0 = Instant::now();
            let eng_vs_bm =
                run_paired_match_on_board(board, primary_bot, BotKind::BigMoney, pairs, base_seed);
            let eng_vs_bms = run_paired_match_on_board(
                board,
                primary_bot,
                BotKind::BigMoneySmithy,
                pairs,
                base_seed + 100_000,
            );
            let bms_vs_bm = run_paired_match_on_board(
                board,
                BotKind::BigMoneySmithy,
                BotKind::BigMoney,
                pairs,
                base_seed + 200_000,
            );
            let elapsed = t0.elapsed().as_secs_f64();

            print_summary(&eng_vs_bm);
            println!();
            print_summary(&eng_vs_bms);
            println!();
            print_summary(&bms_vs_bm);
            println!();
            let total_games = eng_vs_bm.total_games + eng_vs_bms.total_games + bms_vs_bm.total_games;
            println!(
                "Completed {} games in {:.3}s ({:.0} games/s across CPU cores).",
                total_games,
                elapsed,
                total_games as f64 / elapsed.max(1e-6)
            );

            if let Some(path) = out_path {
                if let Some(parent) = path.parent() {
                    let _ = fs::create_dir_all(parent);
                }
                let report = CalibrationReport {
                    kingdom_id: format!("{}_base2e_17card", kingdom_name),
                    cards: board.iter().map(|c| c.name().to_string()).collect(),
                    rule_simplification:
                        "Auto-play all Treasures on entering Buy phase (applied consistently to all agents)"
                            .to_string(),
                    engine_vs_big_money: eng_vs_bm,
                    engine_vs_big_money_smithy: eng_vs_bms,
                    big_money_smithy_vs_big_money: bms_vs_bm,
                };
                fs::write(&path, serde_json::to_string_pretty(&report).unwrap())
                    .expect("write calibration report");
                println!("Saved calibration report to {}", path.display());
            }
        }
        "gen-midgames" => {
            let mut count: usize = 200;
            let mut start_seed: u64 = 1_000_000;
            let mut out_path = PathBuf::from("data/saved_midgames.json");

            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--count" => {
                        count = args[i + 1].parse().expect("valid --count");
                        i += 2;
                    }
                    "--seed" => {
                        start_seed = args[i + 1].parse().expect("valid --seed");
                        i += 2;
                    }
                    "--out" => {
                        out_path = PathBuf::from(&args[i + 1]);
                        i += 2;
                    }
                    _ => {
                        eprintln!("Unknown arg: {}", args[i]);
                        std::process::exit(1);
                    }
                }
            }

            let suite = generate_saved_midgame_suite(count, start_seed);
            if let Some(parent) = out_path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            fs::write(&out_path, serde_json::to_string_pretty(&suite).unwrap())
                .expect("write saved midgames");
            println!(
                "Saved {} partially-built engine midgame positions to {}",
                suite.count,
                out_path.display()
            );
            println!(
                "Scripted pilot score vs {}: {:.2}%  95% CI: [{:.2}%, {:.2}%]  (truncated={})",
                suite.opponent,
                suite.pilot_mean_score * 100.0,
                suite.pilot_ci95_low * 100.0,
                suite.pilot_ci95_high * 100.0,
                suite.truncated_count
            );
        }
        "dump-replay" => {
            let mut board = KINGDOM_1_BOARD;
            let mut seat0 = BotKind::Engine;
            let mut seat1 = BotKind::BigMoneySmithy;
            let mut seed: u64 = 42;
            let mut out_path = PathBuf::from("replays/sample_replay.json");

            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--kingdom" => {
                        board = board_from_name(&args[i + 1]).expect("valid --kingdom");
                        i += 2;
                    }
                    "--seat0" => {
                        seat0 = BotKind::from_str(&args[i + 1]).expect("valid --seat0");
                        i += 2;
                    }
                    "--seat1" => {
                        seat1 = BotKind::from_str(&args[i + 1]).expect("valid --seat1");
                        i += 2;
                    }
                    "--seed" => {
                        seed = args[i + 1].parse().expect("valid --seed");
                        i += 2;
                    }
                    "--out" => {
                        out_path = PathBuf::from(&args[i + 1]);
                        i += 2;
                    }
                    _ => {
                        eprintln!("Unknown arg: {}", args[i]);
                        std::process::exit(1);
                    }
                }
            }

            let replay = record_bot_game_replay_on_board(board, seat0, seat1, seed);
            if let Some(parent) = out_path.parent() {
                let _ = fs::create_dir_all(parent);
            }
            fs::write(&out_path, serde_json::to_string_pretty(&replay).unwrap())
                .expect("write replay");
            println!(
                "Dumped replay ({} frames, outcome={:?}) to {}",
                replay.frames.len(),
                replay.outcome,
                out_path.display()
            );
        }
        "serve" => {
            let mut addr = "127.0.0.1:7878".to_string();
            let mut replays_dir = PathBuf::from("replays");
            let mut rl_weights: Option<PathBuf> = None;
            let mut public_mode = false;

            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--addr" => {
                        addr = args[i + 1].clone();
                        i += 2;
                    }
                    "--replays-dir" => {
                        replays_dir = PathBuf::from(&args[i + 1]);
                        i += 2;
                    }
                    "--rl-weights" => {
                        rl_weights = Some(PathBuf::from(&args[i + 1]));
                        i += 2;
                    }
                    "--public" => {
                        public_mode = true;
                        i += 1;
                    }
                    _ => {
                        eprintln!("Unknown arg: {}", args[i]);
                        std::process::exit(1);
                    }
                }
            }

            let opts = ServerOptions {
                addr,
                replay_dir: replays_dir,
                rl_weights,
                public_mode,
            };
            if let Err(e) = run_server_with_options(opts) {
                eprintln!("{}", e);
                std::process::exit(1);
            }
        }
        _ => {
            print_usage();
            std::process::exit(1);
        }
    }
}
