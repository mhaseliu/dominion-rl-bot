use std::collections::hash_map::RandomState;
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::hash::{BuildHasher, Hasher};
use std::path::PathBuf;
use std::sync::Mutex;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rand_chacha::rand_core::{RngCore, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};
use tiny_http::{Header, Method, Response, Server};

use crate::bots::BotKind;
use crate::fullgame::bots::FullBotKind;
use crate::fullgame::cards::{all_card_defs, find_preset, CardDef, CardId, KingdomPreset, KINGDOM_PRESETS};
use crate::fullgame::engine::random_kingdom;
use crate::fullgame::state::{
    DecisionPrompt, FullGameState, GameOutcome, Phase, PlayerCommand, SupplyPile,
};
use crate::replay::{
    card_metadata_for_board, describe_action, record_bot_game_replay, snapshot_frame, ReplayFrame,
};
use crate::state::{GameState, DEFAULT_MAX_TURNS_PER_PLAYER};

const INDEX_HTML: &str = include_str!("../web/index.html");
const ABOUT_HTML: &str = include_str!("../web/about.html");
const ROOM_CODE_ALPHABET: &[u8] = b"ABCDEFGHJKLMNPQRSTUVWXYZ23456789";
const ONLINE_TIMEOUT: Duration = Duration::from_secs(6);
const STALE_ROOM_TTL: Duration = Duration::from_secs(12 * 60 * 60);
const MAX_ROOMS: usize = 200;

// ============================================================================
// Legacy 17-Card RL Calibration Interactive Session (untouched for RL workflow)
// ============================================================================

struct InteractiveSession {
    state: GameState,
    human_seat: usize,
    opponent: BotKind,
    event_log: Vec<String>,
    step: usize,
}

#[derive(Deserialize)]
struct NewGameReq {
    human_seat: usize,
    opponent: String,
    seed: u64,
}

#[derive(Deserialize)]
struct StepReq {
    action: usize,
}

#[derive(Deserialize)]
struct BotMatchReq {
    seat0: String,
    seat1: String,
    seed: u64,
}

#[derive(Serialize)]
struct InteractiveStateResp {
    human_seat: usize,
    opponent_name: String,
    seed: u64,
    card_names: Vec<String>,
    card_costs: Vec<u16>,
    card_types: Vec<String>,
    frame: ReplayFrame,
    event_log: Vec<String>,
}

#[derive(Serialize)]
struct ErrResp {
    error: String,
}

// ============================================================================
// General N-Player Base Set 2E Rooms (Humans + Bots, 2..=4+ players)
// ============================================================================

#[derive(Clone)]
enum RoomSeatKind {
    Human {
        name: String,
        token: String,
        last_seen: Instant,
    },
    OpenHuman,
    Bot {
        name: String,
        kind: FullBotKind,
    },
}

impl RoomSeatKind {
    fn bot_kind(&self) -> Option<FullBotKind> {
        match *self {
            RoomSeatKind::Bot { kind, .. } => Some(kind),
            _ => None,
        }
    }

    fn is_filled(&self) -> bool {
        !matches!(self, RoomSeatKind::OpenHuman)
    }

    fn is_human(&self) -> bool {
        matches!(self, RoomSeatKind::Human { .. } | RoomSeatKind::OpenHuman)
    }

    fn matches_token(&self, tok: &str) -> bool {
        matches!(self, RoomSeatKind::Human { token, .. } if token == tok)
    }

    fn display_name(&self, idx: usize) -> String {
        match self {
            RoomSeatKind::Human { name, .. } => name.clone(),
            RoomSeatKind::OpenHuman => format!("Open Seat (P{})", idx),
            RoomSeatKind::Bot { name, .. } => name.clone(),
        }
    }

    fn is_online(&self) -> bool {
        match self {
            RoomSeatKind::Human { last_seen, .. } => last_seen.elapsed() <= ONLINE_TIMEOUT,
            RoomSeatKind::Bot { .. } => true,
            RoomSeatKind::OpenHuman => false,
        }
    }
}

struct FullGameRoom {
    code: String,
    host_token: String,
    kingdom_mode: String,
    kingdom_label: String,
    seats: Vec<RoomSeatKind>,
    state: FullGameState,
    version: u64,
    rematch_votes: Vec<bool>,
    updated_at: Instant,
}

impl FullGameRoom {
    fn is_ready(&self) -> bool {
        self.seats.iter().all(|s| s.is_filled())
    }

    fn seat_for_token(&self, token: &str) -> Option<usize> {
        self.seats.iter().position(|s| s.matches_token(token))
    }

    fn advance_bots(&mut self) {
        if !self.is_ready() {
            return;
        }
        let mut safety = 0usize;
        while !self.state.is_over() && safety < 5000 {
            let seat = self.state.active_seat;
            let Some(bot_kind) = self.seats[seat].bot_kind() else {
                break;
            };
            let cmd = bot_kind.choose_command(&self.state);
            self.state
                .submit(seat, cmd)
                .expect("Fullgame bot must choose a legal command");
            safety += 1;
        }
    }

    fn seats_online(&self) -> Vec<bool> {
        self.seats.iter().map(|s| s.is_online()).collect()
    }

    fn build_seat_infos(&self) -> Vec<RoomSeatInfo> {
        self.seats
            .iter()
            .enumerate()
            .map(|(i, s)| match s {
                RoomSeatKind::Human { name, .. } => RoomSeatInfo {
                    seat: i,
                    name: name.clone(),
                    controller: "human".to_string(),
                    joined: true,
                    online: s.is_online(),
                },
                RoomSeatKind::OpenHuman => RoomSeatInfo {
                    seat: i,
                    name: format!("Waiting for Player {}...", i + 1),
                    controller: "human".to_string(),
                    joined: false,
                    online: false,
                },
                RoomSeatKind::Bot { name, kind } => RoomSeatInfo {
                    seat: i,
                    name: name.clone(),
                    controller: format!("bot:{}", kind.id_str()),
                    joined: true,
                    online: true,
                },
            })
            .collect()
    }

    fn build_state_resp(&self, viewer_seat: usize) -> RoomStateResp {
        let ready = self.is_ready();
        let game_over = self.state.is_over();
        let is_host = self.seats[viewer_seat].matches_token(&self.host_token);

        let players: Vec<RoomPlayerView> = (0..self.state.num_players)
            .map(|seat| {
                let p = &self.state.players[seat];
                let is_self = seat == viewer_seat;
                let reveal = is_self || game_over;

                let hand = if reveal { p.hand.clone() } else { Vec::new() };
                let draw = if game_over {
                    p.draw.clone()
                } else if is_self {
                    // Keep known top cards in exact order at end; sort unknown bottom so shuffle order isn't leaked.
                    let mut d = p.draw.clone();
                    let unknown_len = d.len().saturating_sub(p.known_top_count);
                    d[..unknown_len].sort();
                    d
                } else {
                    Vec::new()
                };
                let discard = if reveal {
                    p.discard.clone()
                } else {
                    Vec::new()
                };
                let known_top_count = if reveal { p.known_top_count } else { 0 };

                RoomPlayerView {
                    seat,
                    hand,
                    draw,
                    discard,
                    in_play: p.in_play.clone(),
                    set_aside: p.set_aside.clone(),
                    hand_count: p.hand.len(),
                    draw_count: p.draw.len(),
                    discard_count: p.discard.len(),
                    known_top_count,
                    discard_top: p.discard_top(),
                    owned_counts: self.state.player_owned_counts(seat),
                    total_cards: self.state.player_total_cards(seat),
                    vp: self.state.player_vp(seat),
                    turns_taken: self.state.turns_taken[seat],
                }
            })
            .collect();

        // Only send the typed DecisionPrompt to the seat currently making a decision!
        let prompt = if ready && !game_over && self.state.active_seat == viewer_seat {
            self.state.current_prompt()
        } else {
            None
        };

        let event_log: Vec<RoomLogLine> = self
            .state
            .log
            .iter()
            .map(|entry| RoomLogLine {
                turn: entry.turn,
                actor: entry.actor,
                text: entry.text_for(Some(viewer_seat), game_over),
            })
            .collect();

        let seat_names: Vec<String> = self
            .seats
            .iter()
            .enumerate()
            .map(|(i, s)| s.display_name(i))
            .collect();

        RoomStateResp {
            room_code: self.code.clone(),
            version: self.version,
            ready,
            is_host,
            your_seat: viewer_seat,
            num_players: self.state.num_players,
            kingdom_label: self.kingdom_label.clone(),
            kingdom_mode: self.kingdom_mode.clone(),
            seed: self.state.seed,
            seats: self.build_seat_infos(),
            seat_names,
            rematch_votes: self.rematch_votes.clone(),
            turn_number: self.state.turn_number,
            turn_player: self.state.turn_player,
            active_seat: self.state.active_seat,
            phase: match self.state.phase {
                Phase::Action => "Action".to_string(),
                Phase::Buy => "Buy".to_string(),
            },
            public_pending_label: self.state.public_pending_label(),
            actions: self.state.actions,
            buys: self.state.buys,
            coins: self.state.coins,
            merchant_bonus: self.state.merchant_bonus,
            silver_played_this_turn: self.state.silver_played_this_turn,
            bought_this_turn: self.state.bought_this_turn,
            empty_piles_to_end: self.state.empty_piles_to_end(),
            supply: self.state.supply.clone(),
            trash: self.state.trash.clone(),
            players,
            prompt,
            outcome: self.state.outcome.clone(),
            event_log,
        }
    }
}

struct RoomStore {
    rooms: HashMap<String, FullGameRoom>,
    rng: ChaCha8Rng,
}

impl RoomStore {
    fn new() -> Self {
        let mut seed = [0u8; 32];
        let now_nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        for chunk in 0..4 {
            let mut hasher = RandomState::new().build_hasher();
            hasher.write_u128(now_nanos);
            hasher.write_u32(std::process::id());
            hasher.write_usize(chunk);
            let h = hasher.finish();
            seed[chunk * 8..(chunk + 1) * 8].copy_from_slice(&h.to_le_bytes());
        }
        Self {
            rooms: HashMap::new(),
            rng: ChaCha8Rng::from_seed(seed),
        }
    }

    fn sanitize_name(raw: &str, fallback: &str) -> String {
        let trimmed: String = raw
            .trim()
            .chars()
            .filter(|c| !c.is_control())
            .take(24)
            .collect();
        if trimmed.is_empty() {
            fallback.to_string()
        } else {
            trimmed
        }
    }

    fn gen_room_code(&mut self) -> String {
        for _ in 0..64 {
            let mut code = String::with_capacity(6);
            for _ in 0..6 {
                let idx = (self.rng.next_u32() as usize) % ROOM_CODE_ALPHABET.len();
                code.push(ROOM_CODE_ALPHABET[idx] as char);
            }
            if !self.rooms.contains_key(&code) {
                return code;
            }
        }
        format!("{:06X}", self.rng.next_u32() & 0xFF_FFFF)
    }

    fn gen_token(&mut self) -> String {
        format!("{:016x}{:016x}", self.rng.next_u64(), self.rng.next_u64())
    }

    fn evict_stale_if_needed(&mut self) {
        if self.rooms.len() < MAX_ROOMS {
            return;
        }
        self.rooms
            .retain(|_, room| room.updated_at.elapsed() < STALE_ROOM_TTL);
        if self.rooms.len() >= MAX_ROOMS {
            if let Some(oldest) = self
                .rooms
                .iter()
                .min_by_key(|(_, r)| r.updated_at)
                .map(|(k, _)| k.clone())
            {
                self.rooms.remove(&oldest);
            }
        }
    }

    fn resolve_kingdom(
        &self,
        mode: &str,
        custom: Option<Vec<CardId>>,
        seed: u64,
    ) -> Result<(Vec<CardId>, String), (u16, String)> {
        if mode == "random" || mode.is_empty() {
            return Ok((random_kingdom(seed), "Random Base 2E".to_string()));
        }
        if mode == "custom" {
            let cards = custom.ok_or_else(|| {
                (400, "Custom kingdom requires 10 selected Kingdom cards.".to_string())
            })?;
            return Ok((cards, "Custom Kingdom".to_string()));
        }
        if let Some(preset) = find_preset(mode) {
            return Ok((preset.cards.to_vec(), preset.name.to_string()));
        }
        Err((400, format!("Unknown kingdom preset '{}'.", mode)))
    }

    fn create_room(&mut self, req: RoomCreateReq) -> Result<RoomAuthResp, (u16, String)> {
        self.evict_stale_if_needed();
        if !(2..=4).contains(&req.seats.len()) {
            return Err((400, "Player count must be between 2 and 4.".to_string()));
        }

        let seed = req
            .seed
            .unwrap_or_else(|| self.rng.next_u64() % 1_000_000_000);
        let (kingdom, kingdom_label) =
            self.resolve_kingdom(&req.kingdom_mode, req.custom_kingdom, seed)?;

        let host_name = Self::sanitize_name(&req.host_name, "Player 1");
        let host_token = self.gen_token();
        let now = Instant::now();

        let mut seats: Vec<RoomSeatKind> = Vec::with_capacity(req.seats.len());
        let mut host_assigned = false;
        let mut bot_num = 1usize;

        for spec in &req.seats {
            let lower = spec.trim().to_ascii_lowercase();
            if lower == "human" {
                if !host_assigned {
                    seats.push(RoomSeatKind::Human {
                        name: host_name.clone(),
                        token: host_token.clone(),
                        last_seen: now,
                    });
                    host_assigned = true;
                } else {
                    seats.push(RoomSeatKind::OpenHuman);
                }
            } else if let Some(bot_str) = lower.strip_prefix("bot:") {
                let kind = FullBotKind::from_str(bot_str)
                    .ok_or_else(|| (400, format!("Unknown bot type '{}'.", bot_str)))?;
                let bname = format!("{} #{}", kind.display_name(), bot_num);
                bot_num += 1;
                seats.push(RoomSeatKind::Bot { name: bname, kind });
            } else {
                return Err((400, format!("Invalid seat spec '{}'.", spec)));
            }
        }

        if !host_assigned {
            return Err((400, "At least one seat must be Human.".to_string()));
        }

        // Optionally shuffle seat order while keeping host_token attached to the host's seat.
        if req.shuffle_seats {
            let n = seats.len();
            for i in (1..n).rev() {
                let j = (self.rng.next_u32() as usize) % (i + 1);
                seats.swap(i, j);
            }
        }

        let host_seat = seats
            .iter()
            .position(|s| s.matches_token(&host_token))
            .unwrap();
        let num_players = seats.len();
        let state = FullGameState::new(num_players, kingdom, seed).map_err(|e| (400, e))?;
        let code = self.gen_room_code();

        let mut room = FullGameRoom {
            code: code.clone(),
            host_token: host_token.clone(),
            kingdom_mode: if req.kingdom_mode.is_empty() {
                "random".to_string()
            } else {
                req.kingdom_mode
            },
            kingdom_label,
            seats,
            state,
            version: 1,
            rematch_votes: vec![false; num_players],
            updated_at: now,
        };

        // If solo vs bots (all seats already filled), immediately advance any Bot turns before the host!
        room.advance_bots();

        let resp_state = room.build_state_resp(host_seat);
        self.rooms.insert(code.clone(), room);
        Ok(RoomAuthResp {
            room_code: code,
            token: host_token,
            state: resp_state,
        })
    }

    fn join_room(&mut self, req: RoomJoinReq) -> Result<RoomAuthResp, (u16, String)> {
        let code = req.room_code.trim().to_uppercase();
        if code.is_empty() {
            return Err((400, "Enter a room code to join.".to_string()));
        }
        let token = self.gen_token();

        let room = self
            .rooms
            .get_mut(&code)
            .ok_or_else(|| (404, format!("Room '{}' not found.", code)))?;

        let Some(join_seat) = room
            .seats
            .iter()
            .position(|s| matches!(s, RoomSeatKind::OpenHuman))
        else {
            return Err((409, format!("Room '{}' has no open human seats.", code)));
        };

        let fallback = format!("Player {}", join_seat + 1);
        let name = Self::sanitize_name(&req.name, &fallback);
        let now = Instant::now();
        room.seats[join_seat] = RoomSeatKind::Human {
            name,
            token: token.clone(),
            last_seen: now,
        };
        room.advance_bots();
        room.version += 1;
        room.updated_at = now;

        let state = room.build_state_resp(join_seat);
        Ok(RoomAuthResp {
            room_code: code,
            token,
            state,
        })
    }

    fn fill_open_with_bots(&mut self, req: RoomFillBotsReq) -> Result<RoomStateResp, (u16, String)> {
        let code = req.room_code.trim().to_uppercase();
        let kind = FullBotKind::from_str(&req.bot).unwrap_or(FullBotKind::Tactical);
        let room = self
            .rooms
            .get_mut(&code)
            .ok_or_else(|| (404, format!("Room '{}' not found.", code)))?;
        let viewer_seat = room
            .seat_for_token(&req.token)
            .ok_or_else(|| (403, "Invalid player token.".to_string()))?;
        if !room.seats[viewer_seat].matches_token(&room.host_token) {
            return Err((403, "Only the room host can fill open seats with bots.".to_string()));
        }

        let mut bot_num = room
            .seats
            .iter()
            .filter(|s| s.bot_kind().is_some())
            .count()
            + 1;
        for s in &mut room.seats {
            if matches!(s, RoomSeatKind::OpenHuman) {
                *s = RoomSeatKind::Bot {
                    name: format!("{} #{}", kind.display_name(), bot_num),
                    kind,
                };
                bot_num += 1;
            }
        }
        room.advance_bots();
        room.version += 1;
        room.updated_at = Instant::now();
        Ok(room.build_state_resp(viewer_seat))
    }

    fn poll_state(&mut self, req: RoomPollReq) -> Result<RoomPollResp, (u16, String)> {
        let code = req.room_code.trim().to_uppercase();
        let room = self
            .rooms
            .get_mut(&code)
            .ok_or_else(|| (404, format!("Room '{}' not found.", code)))?;
        let viewer_seat = room
            .seat_for_token(&req.token)
            .ok_or_else(|| (403, "Invalid player token for this room.".to_string()))?;

        if let RoomSeatKind::Human {
            ref mut last_seen, ..
        } = room.seats[viewer_seat]
        {
            *last_seen = Instant::now();
        }
        let seats_online = room.seats_online();

        if req.since_version == Some(room.version) {
            return Ok(RoomPollResp {
                unchanged: true,
                version: room.version,
                seats_online,
                state: None,
            });
        }
        Ok(RoomPollResp {
            unchanged: false,
            version: room.version,
            seats_online,
            state: Some(room.build_state_resp(viewer_seat)),
        })
    }

    fn submit_command(&mut self, req: RoomCommandReq) -> Result<RoomStateResp, (u16, String)> {
        let code = req.room_code.trim().to_uppercase();
        let room = self
            .rooms
            .get_mut(&code)
            .ok_or_else(|| (404, format!("Room '{}' not found.", code)))?;
        let viewer_seat = room
            .seat_for_token(&req.token)
            .ok_or_else(|| (403, "Invalid player token for this room.".to_string()))?;

        let now = Instant::now();
        if let RoomSeatKind::Human {
            ref mut last_seen, ..
        } = room.seats[viewer_seat]
        {
            *last_seen = now;
        }
        if !room.is_ready() {
            return Err((400, "Waiting for all human players to join.".to_string()));
        }
        room.state
            .submit(viewer_seat, req.command)
            .map_err(|e| (400, e))?;
        room.advance_bots();
        room.version += 1;
        room.updated_at = now;
        Ok(room.build_state_resp(viewer_seat))
    }

    fn request_rematch(&mut self, req: RoomAuthReq) -> Result<RoomStateResp, (u16, String)> {
        let code = req.room_code.trim().to_uppercase();
        let new_seed = self.rng.next_u64() % 1_000_000_000;
        let room = self
            .rooms
            .get_mut(&code)
            .ok_or_else(|| (404, format!("Room '{}' not found.", code)))?;
        let viewer_seat = room
            .seat_for_token(&req.token)
            .ok_or_else(|| (403, "Invalid player token for this room.".to_string()))?;

        let now = Instant::now();
        if let RoomSeatKind::Human {
            ref mut last_seen, ..
        } = room.seats[viewer_seat]
        {
            *last_seen = now;
        }
        if !room.is_ready() || !room.state.is_over() {
            return Err((400, "Rematch is only available after the game ends.".to_string()));
        }

        room.rematch_votes[viewer_seat] = true;
        // Bots automatically accept rematch
        for (i, s) in room.seats.iter().enumerate() {
            if !s.is_human() {
                room.rematch_votes[i] = true;
            }
        }

        let mut new_viewer_seat = viewer_seat;
        if room.rematch_votes.iter().all(|&v| v) {
            // Rotate turn order clockwise by 1 so starting seat alternates fairly across N players.
            room.seats.rotate_left(1);
            new_viewer_seat = room.seat_for_token(&req.token).unwrap();

            let next_kingdom = if room.kingdom_mode == "random" {
                random_kingdom(new_seed)
            } else {
                room.state.kingdom.clone()
            };
            let n = room.seats.len();
            room.state = FullGameState::new(n, next_kingdom, new_seed).map_err(|e| (500, e))?;
            room.rematch_votes = vec![false; n];
            room.advance_bots();
        }
        room.version += 1;
        room.updated_at = now;
        Ok(room.build_state_resp(new_viewer_seat))
    }
}

#[derive(Serialize)]
struct BotCatalogEntry {
    id: &'static str,
    name: &'static str,
}

#[derive(Serialize)]
struct CatalogResp {
    cards: Vec<&'static CardDef>,
    presets: &'static [KingdomPreset],
    bots: Vec<BotCatalogEntry>,
}

#[derive(Deserialize)]
struct RoomCreateReq {
    #[serde(default)]
    host_name: String,
    seats: Vec<String>,
    #[serde(default)]
    shuffle_seats: bool,
    #[serde(default)]
    kingdom_mode: String,
    custom_kingdom: Option<Vec<CardId>>,
    seed: Option<u64>,
}

#[derive(Deserialize)]
struct RoomJoinReq {
    room_code: String,
    #[serde(default)]
    name: String,
}

#[derive(Deserialize)]
struct RoomFillBotsReq {
    room_code: String,
    token: String,
    #[serde(default)]
    bot: String,
}

#[derive(Deserialize)]
struct RoomPollReq {
    room_code: String,
    token: String,
    since_version: Option<u64>,
}

#[derive(Deserialize)]
struct RoomCommandReq {
    room_code: String,
    token: String,
    command: PlayerCommand,
}

#[derive(Deserialize)]
struct RoomAuthReq {
    room_code: String,
    token: String,
}

#[derive(Serialize)]
struct RoomSeatInfo {
    seat: usize,
    name: String,
    controller: String,
    joined: bool,
    online: bool,
}

#[derive(Serialize)]
struct RoomPlayerView {
    seat: usize,
    hand: Vec<CardId>,
    draw: Vec<CardId>,
    discard: Vec<CardId>,
    in_play: Vec<CardId>,
    set_aside: Vec<CardId>,
    hand_count: usize,
    draw_count: usize,
    discard_count: usize,
    known_top_count: usize,
    discard_top: Option<CardId>,
    owned_counts: BTreeMap<CardId, u16>,
    total_cards: usize,
    vp: i32,
    turns_taken: u16,
}

#[derive(Serialize)]
struct RoomLogLine {
    turn: u16,
    actor: Option<usize>,
    text: String,
}

#[derive(Serialize)]
struct RoomStateResp {
    room_code: String,
    version: u64,
    ready: bool,
    is_host: bool,
    your_seat: usize,
    num_players: usize,
    kingdom_label: String,
    kingdom_mode: String,
    seed: u64,
    seats: Vec<RoomSeatInfo>,
    seat_names: Vec<String>,
    rematch_votes: Vec<bool>,
    turn_number: u16,
    turn_player: usize,
    active_seat: usize,
    phase: String,
    public_pending_label: Option<String>,
    actions: u16,
    buys: u16,
    coins: u16,
    merchant_bonus: u16,
    silver_played_this_turn: bool,
    bought_this_turn: bool,
    empty_piles_to_end: usize,
    supply: Vec<SupplyPile>,
    trash: Vec<CardId>,
    players: Vec<RoomPlayerView>,
    prompt: Option<DecisionPrompt>,
    outcome: Option<GameOutcome>,
    event_log: Vec<RoomLogLine>,
}

#[derive(Serialize)]
struct RoomAuthResp {
    room_code: String,
    token: String,
    state: RoomStateResp,
}

#[derive(Serialize)]
struct RoomPollResp {
    unchanged: bool,
    version: u64,
    seats_online: Vec<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    state: Option<RoomStateResp>,
}

fn json_response(body: String, status: u16) -> Response<std::io::Cursor<Vec<u8>>> {
    Response::from_string(body)
        .with_status_code(status)
        .with_header(
            Header::from_bytes(&b"Content-Type"[..], &b"application/json; charset=utf-8"[..])
                .unwrap(),
        )
}

fn json_error(status: u16, msg: impl Into<String>) -> Response<std::io::Cursor<Vec<u8>>> {
    let body = serde_json::to_string(&ErrResp { error: msg.into() }).unwrap();
    json_response(body, status)
}

fn advance_bot_turns(sess: &mut InteractiveSession) {
    while !sess.state.is_over() && sess.state.active_seat != sess.human_seat {
        let a = sess.opponent.choose_action(&sess.state);
        let desc = format!(
            "T{} {}",
            sess.state.turn_number,
            describe_action(&sess.state, a)
        );
        sess.event_log.push(desc);
        sess.state.step(a).expect("Bot chose legal action");
        sess.step += 1;
    }
}

fn build_interactive_resp(sess: &InteractiveSession) -> InteractiveStateResp {
    let (card_names, card_costs, card_types) = card_metadata_for_board(&sess.state.board);
    InteractiveStateResp {
        human_seat: sess.human_seat,
        opponent_name: sess.opponent.display_name().to_string(),
        seed: sess.state.seed,
        card_names,
        card_costs,
        card_types,
        frame: snapshot_frame(&sess.state, sess.step, None),
        event_log: sess.event_log.clone(),
    }
}

pub fn run_server(addr: &str, replay_dir: PathBuf) -> Result<(), String> {
    let server = Server::http(addr).map_err(|e| format!("Failed to bind {}: {}", addr, e))?;
    println!("Dominion GUI server listening on http://{}", addr);
    println!("Open http://{} in your browser (Ctrl+C to stop).", addr);
    if addr.starts_with("127.0.0.1:") || addr.starts_with("localhost:") {
        println!(
            "Tip: For multi-device LAN games, run with --addr 0.0.0.0:7878"
        );
    }

    let session_lock: Mutex<Option<InteractiveSession>> = Mutex::new(None);
    let rooms_lock: Mutex<RoomStore> = Mutex::new(RoomStore::new());

    for mut request in server.incoming_requests() {
        let url = request.url().to_string();
        let path = url.split_once('?').map(|(p, _)| p).unwrap_or(url.as_str());
        let method = request.method().clone();

        let page = match (&method, path) {
            (&Method::Get, "/" | "/index.html") => Some(INDEX_HTML),
            (&Method::Get, "/about" | "/about.html") => Some(ABOUT_HTML),
            _ => None,
        };
        if let Some(html) = page {
            let resp = Response::from_string(html).with_header(
                Header::from_bytes(&b"Content-Type"[..], &b"text/html; charset=utf-8"[..]).unwrap(),
            );
            let _ = request.respond(resp);
            continue;
        }

        // ---- General Base 2E Card Catalog & N-Player Room API ----

        if method == Method::Get && path == "/api/catalog" {
            let catalog = CatalogResp {
                cards: all_card_defs(),
                presets: KINGDOM_PRESETS,
                bots: vec![
                    BotCatalogEntry {
                        id: FullBotKind::Tactical.id_str(),
                        name: FullBotKind::Tactical.display_name(),
                    },
                    BotCatalogEntry {
                        id: FullBotKind::BigMoneyAction.id_str(),
                        name: FullBotKind::BigMoneyAction.display_name(),
                    },
                    BotCatalogEntry {
                        id: FullBotKind::BigMoney.id_str(),
                        name: FullBotKind::BigMoney.display_name(),
                    },
                ],
            };
            let _ = request.respond(json_response(serde_json::to_string(&catalog).unwrap(), 200));
            continue;
        }

        if method == Method::Post && path == "/api/rooms/create" {
            let mut raw = String::new();
            let _ = request.as_reader().read_to_string(&mut raw);
            let req: RoomCreateReq = match serde_json::from_str(&raw) {
                Ok(r) => r,
                Err(e) => {
                    let _ = request.respond(json_error(400, e.to_string()));
                    continue;
                }
            };
            let res = rooms_lock.lock().unwrap().create_room(req);
            match res {
                Ok(resp) => {
                    let _ =
                        request.respond(json_response(serde_json::to_string(&resp).unwrap(), 200));
                }
                Err((status, msg)) => {
                    let _ = request.respond(json_error(status, msg));
                }
            }
            continue;
        }

        if method == Method::Post && path == "/api/rooms/join" {
            let mut raw = String::new();
            let _ = request.as_reader().read_to_string(&mut raw);
            let req: RoomJoinReq = match serde_json::from_str(&raw) {
                Ok(r) => r,
                Err(e) => {
                    let _ = request.respond(json_error(400, e.to_string()));
                    continue;
                }
            };
            let res = rooms_lock.lock().unwrap().join_room(req);
            match res {
                Ok(resp) => {
                    let _ =
                        request.respond(json_response(serde_json::to_string(&resp).unwrap(), 200));
                }
                Err((status, msg)) => {
                    let _ = request.respond(json_error(status, msg));
                }
            }
            continue;
        }

        if method == Method::Post && path == "/api/rooms/fill_bots" {
            let mut raw = String::new();
            let _ = request.as_reader().read_to_string(&mut raw);
            let req: RoomFillBotsReq = match serde_json::from_str(&raw) {
                Ok(r) => r,
                Err(e) => {
                    let _ = request.respond(json_error(400, e.to_string()));
                    continue;
                }
            };
            let res = rooms_lock.lock().unwrap().fill_open_with_bots(req);
            match res {
                Ok(resp) => {
                    let _ =
                        request.respond(json_response(serde_json::to_string(&resp).unwrap(), 200));
                }
                Err((status, msg)) => {
                    let _ = request.respond(json_error(status, msg));
                }
            }
            continue;
        }

        if method == Method::Post && path == "/api/rooms/state" {
            let mut raw = String::new();
            let _ = request.as_reader().read_to_string(&mut raw);
            let req: RoomPollReq = match serde_json::from_str(&raw) {
                Ok(r) => r,
                Err(e) => {
                    let _ = request.respond(json_error(400, e.to_string()));
                    continue;
                }
            };
            let res = rooms_lock.lock().unwrap().poll_state(req);
            match res {
                Ok(resp) => {
                    let _ =
                        request.respond(json_response(serde_json::to_string(&resp).unwrap(), 200));
                }
                Err((status, msg)) => {
                    let _ = request.respond(json_error(status, msg));
                }
            }
            continue;
        }

        if method == Method::Post && path == "/api/rooms/command" {
            let mut raw = String::new();
            let _ = request.as_reader().read_to_string(&mut raw);
            let req: RoomCommandReq = match serde_json::from_str(&raw) {
                Ok(r) => r,
                Err(e) => {
                    let _ = request.respond(json_error(400, e.to_string()));
                    continue;
                }
            };
            let res = rooms_lock.lock().unwrap().submit_command(req);
            match res {
                Ok(resp) => {
                    let _ =
                        request.respond(json_response(serde_json::to_string(&resp).unwrap(), 200));
                }
                Err((status, msg)) => {
                    let _ = request.respond(json_error(status, msg));
                }
            }
            continue;
        }

        if method == Method::Post && path == "/api/rooms/rematch" {
            let mut raw = String::new();
            let _ = request.as_reader().read_to_string(&mut raw);
            let req: RoomAuthReq = match serde_json::from_str(&raw) {
                Ok(r) => r,
                Err(e) => {
                    let _ = request.respond(json_error(400, e.to_string()));
                    continue;
                }
            };
            let res = rooms_lock.lock().unwrap().request_rematch(req);
            match res {
                Ok(resp) => {
                    let _ =
                        request.respond(json_response(serde_json::to_string(&resp).unwrap(), 200));
                }
                Err((status, msg)) => {
                    let _ = request.respond(json_error(status, msg));
                }
            }
            continue;
        }

        // ---- Existing RL Replay & 17-Card Calibration Endpoints ----

        if method == Method::Get && path == "/api/replays" {
            let mut files: Vec<String> = Vec::new();
            if let Ok(entries) = fs::read_dir(&replay_dir) {
                for e in entries.flatten() {
                    if let Some(name) = e.file_name().to_str() {
                        if name.ends_with(".json") {
                            files.push(name.to_string());
                        }
                    }
                }
            }
            files.sort();
            let body = serde_json::to_string(&files).unwrap();
            let _ = request.respond(json_response(body, 200));
            continue;
        }

        if method == Method::Get && path.starts_with("/api/replay/") {
            let name = path.trim_start_matches("/api/replay/");
            if name.contains('/') || name.contains("..") {
                let _ = request.respond(json_error(400, "invalid filename"));
                continue;
            }
            let path = replay_dir.join(name);
            match fs::read_to_string(&path) {
                Ok(content) => {
                    let _ = request.respond(json_response(content, 200));
                }
                Err(_) => {
                    let _ = request.respond(json_error(404, "not found"));
                }
            }
            continue;
        }

        if method == Method::Post && path == "/api/new_game" {
            let mut raw = String::new();
            let _ = request.as_reader().read_to_string(&mut raw);
            let req: NewGameReq = match serde_json::from_str(&raw) {
                Ok(r) => r,
                Err(e) => {
                    let _ = request.respond(json_error(400, e.to_string()));
                    continue;
                }
            };
            let opp = match BotKind::from_str(&req.opponent) {
                Some(b) => b,
                None => {
                    let _ = request.respond(json_error(400, "unknown opponent"));
                    continue;
                }
            };
            let human_seat = if req.human_seat == 1 { 1 } else { 0 };
            let mut sess = InteractiveSession {
                state: GameState::new_with_cap(req.seed, DEFAULT_MAX_TURNS_PER_PLAYER),
                human_seat,
                opponent: opp,
                event_log: vec![format!(
                    "New game (seed={}): You=P{}, Opponent={} (P{})",
                    req.seed,
                    human_seat,
                    opp.display_name(),
                    1 - human_seat
                )],
                step: 0,
            };
            advance_bot_turns(&mut sess);
            let resp = build_interactive_resp(&sess);
            *session_lock.lock().unwrap() = Some(sess);
            let _ = request.respond(json_response(serde_json::to_string(&resp).unwrap(), 200));
            continue;
        }

        if method == Method::Post && path == "/api/step" {
            let mut raw = String::new();
            let _ = request.as_reader().read_to_string(&mut raw);
            let req: StepReq = match serde_json::from_str(&raw) {
                Ok(r) => r,
                Err(e) => {
                    let _ = request.respond(json_error(400, e.to_string()));
                    continue;
                }
            };
            let mut guard = session_lock.lock().unwrap();
            let Some(sess) = guard.as_mut() else {
                let _ = request.respond(json_error(400, "no active game"));
                continue;
            };
            if sess.state.is_over() || sess.state.active_seat != sess.human_seat {
                let _ = request.respond(json_error(400, "not human turn"));
                continue;
            }
            let desc = format!(
                "T{} {}",
                sess.state.turn_number,
                describe_action(&sess.state, req.action)
            );
            if let Err(e) = sess.state.step(req.action) {
                let _ = request.respond(json_error(400, e));
                continue;
            }
            sess.event_log.push(desc);
            sess.step += 1;
            advance_bot_turns(sess);
            let resp = build_interactive_resp(sess);
            let _ = request.respond(json_response(serde_json::to_string(&resp).unwrap(), 200));
            continue;
        }

        if method == Method::Post && path == "/api/bot_match" {
            let mut raw = String::new();
            let _ = request.as_reader().read_to_string(&mut raw);
            let req: BotMatchReq = match serde_json::from_str(&raw) {
                Ok(r) => r,
                Err(e) => {
                    let _ = request.respond(json_error(400, e.to_string()));
                    continue;
                }
            };
            let (Some(s0), Some(s1)) = (BotKind::from_str(&req.seat0), BotKind::from_str(&req.seat1))
            else {
                let _ = request.respond(json_error(400, "unknown bot"));
                continue;
            };
            let log = record_bot_game_replay(s0, s1, req.seed);
            let _ = request.respond(json_response(serde_json::to_string(&log).unwrap(), 200));
            continue;
        }

        let _ = request.respond(Response::from_string("Not found").with_status_code(404));
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn room_3p_mixed_humans_and_bot_lifecycle_and_redaction() {
        let mut store = RoomStore::new();
        // 3-player room: Human (Alice), Human (open), Bot (Tactical)
        let created = store
            .create_room(RoomCreateReq {
                host_name: "Alice".to_string(),
                seats: vec![
                    "human".to_string(),
                    "human".to_string(),
                    "bot:tactical".to_string(),
                ],
                shuffle_seats: false,
                kingdom_mode: "first_game".to_string(),
                custom_kingdom: None,
                seed: Some(42),
            })
            .expect("create room");

        assert_eq!(created.state.num_players, 3);
        assert!(!created.state.ready);
        assert_eq!(created.state.your_seat, 0);
        assert!(created.state.prompt.is_none()); // not started until Bob joins
        // Opponent hands redacted
        assert!(created.state.players[1].hand.is_empty());
        assert_eq!(created.state.players[1].hand_count, 5);
        assert!(created.state.players[2].hand.is_empty());
        assert_eq!(created.state.players[2].hand_count, 5);

        // Bob joins open seat 1 -> room becomes ready!
        let joined = store
            .join_room(RoomJoinReq {
                room_code: created.room_code.to_lowercase(),
                name: "Bob".to_string(),
            })
            .expect("join room");

        assert!(joined.state.ready);
        assert_eq!(joined.state.your_seat, 1);
        // It's Alice's turn (seat 0), so Bob gets no prompt and cannot see Alice's hand
        assert!(joined.state.prompt.is_none());
        assert!(joined.state.players[0].hand.is_empty());
        assert_eq!(joined.state.players[1].hand.len(), 5);

        // Third human cannot join (no open human seats left)
        let full = store.join_room(RoomJoinReq {
            room_code: created.room_code.clone(),
            name: "Charlie".to_string(),
        });
        assert_eq!(full.err().unwrap().0, 409);

        // Alice polls and gets BuyPhase prompt (Turn 1 has no Actions)
        let alice_state = store
            .poll_state(RoomPollReq {
                room_code: created.room_code.clone(),
                token: created.token.clone(),
                since_version: Some(created.state.version),
            })
            .unwrap()
            .state
            .unwrap();
        assert!(matches!(
            alice_state.prompt,
            Some(DecisionPrompt::BuyPhase { .. })
        ));

        // Alice plays all treasures and ends buys -> Turn passes to Bob (seat 1)
        let after_t = store
            .submit_command(RoomCommandReq {
                room_code: created.room_code.clone(),
                token: created.token.clone(),
                command: PlayerCommand::PlayAllTreasures,
            })
            .unwrap();
        assert!(after_t.coins >= 2);
        let after_end = store
            .submit_command(RoomCommandReq {
                room_code: created.room_code.clone(),
                token: created.token.clone(),
                command: PlayerCommand::EndBuys,
            })
            .unwrap();
        assert_eq!(after_end.active_seat, 1);

        // Bob ends buys -> Bot (seat 2) auto-plays its full turn and control returns to Alice (seat 0)!
        let after_bob = store
            .submit_command(RoomCommandReq {
                room_code: created.room_code.clone(),
                token: joined.token.clone(),
                command: PlayerCommand::EndBuys,
            })
            .unwrap();
        assert_eq!(after_bob.active_seat, 0);
        assert_eq!(after_bob.turn_number, 2);
        assert_eq!(after_bob.players[2].turns_taken, 1);
    }

    #[test]
    fn solo_vs_3_bots_starts_immediately_and_rematch_rotates_seats() {
        let mut store = RoomStore::new();
        let created = store
            .create_room(RoomCreateReq {
                host_name: "Solo".to_string(),
                seats: vec![
                    "human".to_string(),
                    "bot:tactical".to_string(),
                    "bot:big_money_action".to_string(),
                    "bot:big_money".to_string(),
                ],
                shuffle_seats: false,
                kingdom_mode: "random".to_string(),
                custom_kingdom: None,
                seed: Some(123),
            })
            .expect("solo 4P vs bots starts immediately");

        assert!(created.state.ready);
        assert_eq!(created.state.num_players, 4);
        assert_eq!(created.state.your_seat, 0);
        assert!(created.state.prompt.is_some());

        // Fast-forward game to completion using Tactical bot commands for seat 0
        loop {
            let (is_over, cmd) = {
                let room = store.rooms.get(&created.room_code).unwrap();
                if room.state.is_over() {
                    (true, PlayerCommand::Pass)
                } else {
                    (false, FullBotKind::Tactical.choose_command(&room.state))
                }
            };
            if is_over {
                break;
            }
            store
                .submit_command(RoomCommandReq {
                    room_code: created.room_code.clone(),
                    token: created.token.clone(),
                    command: cmd,
                })
                .unwrap();
        }

        // Single human clicking Rematch immediately starts rematch (bots auto-accept) and rotates seats!
        let rem = store
            .request_rematch(RoomAuthReq {
                room_code: created.room_code.clone(),
                token: created.token.clone(),
            })
            .expect("rematch succeeds");
        assert!(rem.outcome.is_none());
        // Seat 0 rotated left by 1 -> Solo is now seat 3, and bots 0, 1, 2 already played Turn 1!
        assert_eq!(rem.your_seat, 3);
        assert_eq!(rem.active_seat, 3);
        assert_eq!(rem.players[0].turns_taken, 1);
        assert_eq!(rem.players[1].turns_taken, 1);
        assert_eq!(rem.players[2].turns_taken, 1);
    }
}
