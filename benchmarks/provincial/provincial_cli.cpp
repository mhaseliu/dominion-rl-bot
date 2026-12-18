#include "Main.h"
#include <unistd.h>

// ============================================================================
// Minimal macOS runtime implementations for Provincial's Engine utilities
// ============================================================================

void PersistentSignalError(const char *Description) {
    cerr << "PROVINCIAL FATAL ERROR: " << Description << endl;
    abort();
}
void PersistentSignalError(const String &Description) {
    cerr << "PROVINCIAL FATAL ERROR: " << Description.CString() << endl;
    abort();
}
void PersistentAssert(bool Statement, const char *Description) {
    if (!Statement) PersistentSignalError(Description);
}
void PersistentAssert(bool Statement, const String &Description) {
    if (!Statement) PersistentSignalError(Description);
}

namespace Console {
    bool quiet = false;
    void WriteLine(const String &S) { if (!quiet) cerr << S.CString() << endl; }
    void WriteLine(const char *S) { if (!quiet) cerr << S << endl; }
    void WriteString(const String &S) { if (!quiet) cerr << S.CString(); }
    void WriteString(const char *S) { if (!quiet) cerr << S; }
}

namespace Utility {
    bool FileExists(const String &Filename) {
        struct stat st;
        return stat(Filename.CString(), &st) == 0;
    }
    void MakeDirectory(const String &Directory) {
        string path(Directory.CString());
        for (size_t i = 1; i < path.size(); i++) {
            if (path[i] == '/') mkdir(path.substr(0, i).c_str(), 0755);
        }
        if (!path.empty()) mkdir(path.c_str(), 0755);
    }
    void GetFileLines(ifstream &File, Vector<String> &Output, UINT minLineLength) {
        Output.FreeMemory();
        string line;
        while (getline(File, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.size() >= minLineLength) Output.PushEnd(String(line.c_str()));
        }
    }
    void GetFileLines(const String &Filename, Vector<String> &Output, UINT minLineLength) {
        ifstream File(Filename.CString());
        PersistentAssert(!File.fail(), String("Failed to open file: ") + Filename);
        GetFileLines(File, Output, minLineLength);
    }
    __forceinline void HashMix(UINT &a, UINT &b, UINT &c) {
        a -= b; a -= c; a ^= (c >> 13);
        b -= c; b -= a; b ^= (a << 8);
        c -= a; c -= b; c ^= (b >> 13);
        a -= b; a -= c; a ^= (c >> 12);
        b -= c; b -= a; b ^= (a << 16);
        c -= a; c -= b; c ^= (b >> 5);
        a -= b; a -= c; a ^= (c >> 3);
        b -= c; b -= a; b ^= (a << 10);
        c -= a; c -= b; c ^= (b >> 15);
    }
    UINT32 Hash32(const BYTE *k, UINT Length) {
        UINT a, b, c, LocalLength = Length;
        a = b = 0x9e3779b9;
        c = 0x9b9773e9;
        while (LocalLength >= 12) {
            a += (k[0] + ((UINT)k[1] << 8) + ((UINT)k[2] << 16) + ((UINT)k[3] << 24));
            b += (k[4] + ((UINT)k[5] << 8) + ((UINT)k[6] << 16) + ((UINT)k[7] << 24));
            c += (k[8] + ((UINT)k[9] << 8) + ((UINT)k[10] << 16) + ((UINT)k[11] << 24));
            HashMix(a, b, c);
            k += 12;
            LocalLength -= 12;
        }
        c += Length;
        switch (LocalLength) {
            case 11: c += ((UINT)k[10] << 24);
            case 10: c += ((UINT)k[9] << 16);
            case 9:  c += ((UINT)k[8] << 8);
            case 8:  b += ((UINT)k[7] << 24);
            case 7:  b += ((UINT)k[6] << 16);
            case 6:  b += ((UINT)k[5] << 8);
            case 5:  b += k[4];
            case 4:  a += ((UINT)k[3] << 24);
            case 3:  a += ((UINT)k[2] << 16);
            case 2:  a += ((UINT)k[1] << 8);
            case 1:  a += k[0];
        }
        HashMix(a, b, c);
        return c;
    }
    UINT64 Hash64(const BYTE *k, UINT Length) {
        return (UINT64)Hash32(k, Length);
    }
}

#include "Engine/Core/String.cpp"
#include "Engine/Utility/ParameterFile.cpp"

// ============================================================================
// JSON formatting helpers
// ============================================================================

static string json_escape(const string &s) {
    string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (char ch : s) {
        if (ch == '"' || ch == '\\') { out.push_back('\\'); out.push_back(ch); }
        else if (ch == '\n') out += "\\n";
        else if (ch == '\r') out += "\\r";
        else if (ch == '\t') out += "\\t";
        else out.push_back(ch);
    }
    out.push_back('"');
    return out;
}

static string json_str_list(const vector<string> &items) {
    string out = "[";
    for (size_t i = 0; i < items.size(); i++) {
        if (i > 0) out += ",";
        out += json_escape(items[i]);
    }
    out += "]";
    return out;
}

static string json_count_map(const map<string, int> &counts) {
    string out = "{";
    bool first = true;
    for (const auto &kv : counts) {
        if (kv.second == 0) continue;
        if (!first) out += ",";
        first = false;
        out += json_escape(kv.first) + ":" + to_string(kv.second);
    }
    out += "}";
    return out;
}

// Total physical copies of a card in a standard 2-player Base game (matching Provincial State::NewGame).
static int total_copies_2p(const Card *c) {
    string n(c->name.CString());
    if (n == "copper") return 60;       // 46 supply + 14 starting
    if (n == "silver") return 40;
    if (n == "gold") return 30;
    if (n == "estate") return 14;       // 8 supply + 6 starting
    if (n == "duchy") return 8;
    if (n == "province") return 8;
    if (n == "curse") return 10;
    if (c->isVictory) return 8;         // gardens
    return (int)c->supply;              // 10
}

// Exact incremental log parser tracking each seat's privately known top-of-deck count.
// In Base 1E/2E, only Bureaucrat places known cards (Silver or Victory) on top of deck.
struct KnownTopTracker {
    UINT processed_events = 0;
    int known_top[2] = {0, 0};

    void reset() {
        processed_events = 0;
        known_top[0] = 0;
        known_top[1] = 0;
    }

    void update(const State &s) {
        const auto &events = s.data->log.Events();
        while (processed_events < events.Length()) {
            string line(events[processed_events].CString());
            processed_events++;
            // Strip leading indentation spaces
            size_t pos = 0;
            while (pos < line.size() && line[pos] == ' ') pos++;
            string trimmed = line.substr(pos);

            int seat = -1;
            string rest;
            if (trimmed.rfind("p0 ", 0) == 0) {
                seat = 0;
                rest = trimmed.substr(3);
            } else if (trimmed.rfind("p1 ", 0) == 0) {
                seat = 1;
                rest = trimmed.substr(3);
            } else {
                continue;
            }

            if (rest == "shuffles") {
                known_top[seat] = 0;
            } else if (rest.rfind("draws ", 0) == 0) {
                if (known_top[seat] > 0) known_top[seat]--;
            } else if (rest.rfind("puts ", 0) == 0 && rest.find(" on their deck") != string::npos) {
                known_top[seat]++;
            } else if (rest.rfind("gains ", 0) == 0 && rest.find(" and puts it on their deck") != string::npos) {
                known_top[seat]++;
            }
        }
        for (int seat = 0; seat < 2; seat++) {
            int dlen = (int)s.players[seat].deck.Length();
            if (known_top[seat] > dlen) known_top[seat] = dlen;
            if (known_top[seat] < 0) known_top[seat] = 0;
        }
    }
};

// ============================================================================
// Pipe-backed Player bridging Provincial's unmodified State <-> Python RL agent
// ============================================================================

class PlayerPipe : public Player {
public:
    KnownTopTracker *tracker = nullptr;
    int my_seat = 0;
    int decision_calls = 0;

    String ControllerName() override { return "NeuralNetBridge"; }

    void MakeDecision(const State &s, DecisionResponse &response) override {
        const DecisionState &d = s.decision;

        // Auto-play all Treasures in PhaseTreasure (identical to our RL engine AND Base Set Provincial)
        if (d.activeCard == NULL && s.phase == PhaseTreasure) {
            response.singleCard = d.cardChoices[0];
            return;
        }

        if (tracker != nullptr) tracker->update(s);
        decision_calls++;

        int seat = (d.controllingPlayer == -1) ? (int)s.player : d.controllingPlayer;
        int opp = 1 - seat;
        const PlayerState &me = s.players[seat];
        const PlayerState &op = s.players[opp];

        // Inspect stack for EventLibrary (set_aside & held decisionCard) and active pending metadata
        vector<string> my_set_aside;
        map<string, int> held_counts[2];
        string decision_kind;
        int gain_max_cost = 0;
        string revealed_card;

        for (UINT i = 0; i < s.stack.Length(); i++) {
            EventLibrary *lib = dynamic_cast<EventLibrary*>(s.stack[i]);
            if (lib != nullptr) {
                int lib_owner = (int)s.player;
                for (Card *c : lib->libraryZone) {
                    held_counts[lib_owner][string(c->name.CString())]++;
                    if (lib_owner == seat) my_set_aside.push_back(string(c->name.CString()));
                }
                if (lib->decisionCard != nullptr && i == s.stack.Length() - 1 &&
                    d.activeCard != nullptr && string(d.activeCard->name.CString()) == "library") {
                    held_counts[lib_owner][string(lib->decisionCard->name.CString())]++;
                }
            }
        }

        if (d.activeCard == nullptr) {
            if (s.phase == PhaseAction) decision_kind = "action";
            else if (s.phase == PhaseBuy) decision_kind = "buy";
            else PersistentSignalError("Unexpected phase in PlayerPipe");
        } else {
            string active_name(d.activeCard->name.CString());
            if (active_name == "chapel") {
                decision_kind = "chapel";
            } else if (active_name == "cellar") {
                decision_kind = "cellar";
            } else if (active_name == "workshop") {
                decision_kind = "workshop_gain";
                gain_max_cost = 4;
            } else if (active_name == "remodel") {
                EventRemodelExpand *ev = dynamic_cast<EventRemodelExpand*>(s.stack.Last());
                PersistentAssert(ev != nullptr, "Expected EventRemodelExpand on stack");
                if (ev->trashedCard == nullptr) {
                    decision_kind = "remodel_trash";
                } else {
                    decision_kind = "remodel_gain";
                    gain_max_cost = (int)s.SupplyCost(ev->trashedCard) + ev->gainedValue;
                }
            } else if (active_name == "mine") {
                EventMine *ev = dynamic_cast<EventMine*>(s.stack.Last());
                PersistentAssert(ev != nullptr, "Expected EventMine on stack");
                if (ev->trashedCard == nullptr) {
                    decision_kind = "mine_trash";
                } else {
                    decision_kind = "mine_gain";
                    gain_max_cost = (int)s.SupplyCost(ev->trashedCard) + 3;
                }
            } else if (active_name == "throne room") {
                decision_kind = "throne_room";
            } else if (active_name == "library") {
                EventLibrary *ev = dynamic_cast<EventLibrary*>(s.stack.Last());
                PersistentAssert(ev != nullptr && ev->decisionCard != nullptr, "Expected EventLibrary");
                decision_kind = "library";
                revealed_card = string(ev->decisionCard->name.CString());
            } else if (active_name == "moat") {
                decision_kind = "moat";
                // Identify attacking card from the event immediately beneath EventMoatReveal on the stack
                PersistentAssert(s.stack.Length() >= 2, "Expected attack event beneath EventMoatReveal");
                Event *attack_ev = s.stack[s.stack.Length() - 2];
                if (dynamic_cast<EventDiscardDownToN*>(attack_ev) != nullptr) {
                    revealed_card = "militia";
                } else if (dynamic_cast<EventBureaucratAttack*>(attack_ev) != nullptr) {
                    revealed_card = "bureaucrat";
                } else if (dynamic_cast<EventGainCard*>(attack_ev) != nullptr) {
                    revealed_card = "witch";
                } else {
                    PersistentSignalError("Unknown Base 1E/2E attack beneath EventMoatReveal");
                }
            } else if (active_name == "militia") {
                decision_kind = "militia";
            } else if (active_name == "bureaucrat") {
                decision_kind = "bureaucrat";
            } else {
                PersistentSignalError(String("Unsupported card in PlayerPipe: ") + d.activeCard->name);
            }
        }

        // Build per-zone counts & strict conservation trash counts
        map<string, int> supply_map;
        map<string, int> my_hand_map, my_draw_map, my_discard_map, my_in_play_map, my_set_aside_map;
        map<string, int> my_total_map, opp_total_map, opp_in_play_map, trash_map;

        for (Card *c : me.hand)     { string n(c->name.CString()); my_hand_map[n]++; my_total_map[n]++; }
        for (Card *c : me.deck)     { string n(c->name.CString()); my_draw_map[n]++; my_total_map[n]++; }
        for (Card *c : me.discard)  { string n(c->name.CString()); my_discard_map[n]++; my_total_map[n]++; }
        for (const CardPlayInfo &cp : me.playArea) {
            string n(cp.card->name.CString());
            my_in_play_map[n]++;
            my_total_map[n]++;
        }
        for (const auto &n : my_set_aside) my_set_aside_map[n]++;
        for (const auto &kv : held_counts[seat]) my_total_map[kv.first] += kv.second;

        for (Card *c : op.hand)     opp_total_map[string(c->name.CString())]++;
        for (Card *c : op.deck)     opp_total_map[string(c->name.CString())]++;
        for (Card *c : op.discard)  opp_total_map[string(c->name.CString())]++;
        for (const CardPlayInfo &cp : op.playArea) {
            string n(cp.card->name.CString());
            opp_in_play_map[n]++;
            opp_total_map[n]++;
        }
        for (const auto &kv : held_counts[opp]) opp_total_map[kv.first] += kv.second;

        for (UINT idx = 0; idx < s.data->supplyCards.Length(); idx++) {
            Card *c = s.data->supplyCards[idx];
            string n(c->name.CString());
            int sup = (int)s.supply[idx].count;
            supply_map[n] = sup;
            int trashed = total_copies_2p(c) - sup - my_total_map[n] - opp_total_map[n];
            if (trashed < 0) {
                cerr << "CONSERVATION ERROR for " << n << ": total=" << total_copies_2p(c)
                     << " sup=" << sup << " my=" << my_total_map[n] << " opp=" << opp_total_map[n] << endl;
                abort();
            }
            if (trashed > 0) trash_map[n] = trashed;
        }

        // Privately known top cards of MY deck only (never opponent's)
        int kt = (tracker != nullptr) ? tracker->known_top[seat] : 0;
        string known0, known1;
        if (kt >= 1 && me.deck.Length() >= 1) known0 = string(me.deck[me.deck.Length() - 1]->name.CString());
        if (kt >= 2 && me.deck.Length() >= 2) known1 = string(me.deck[me.deck.Length() - 2]->name.CString());

        string opp_discard_top;
        if (op.discard.Length() > 0) opp_discard_top = string(op.discard.Last()->name.CString());

        vector<string> choices;
        for (Card *c : d.cardChoices) choices.push_back(string(c->name.CString()));

        // Current turn's public resources (always from turn_player s.player, matching src/obs.rs)
        const PlayerState &turn_p = s.players[s.player];

        // Emit single-line JSON request to Python controller
        ostringstream os;
        os << "{\"type\":\"decision\""
           << ",\"seat\":" << seat
           << ",\"turn_player\":" << (int)s.player
           << ",\"phase\":" << json_escape(s.phase == PhaseAction ? "Action" : "Buy")
           << ",\"turn_number\":" << turn_p.turns
           << ",\"turn_actions\":" << turn_p.actions
           << ",\"turn_buys\":" << turn_p.buys
           << ",\"turn_coins\":" << turn_p.money
           << ",\"supply\":" << json_count_map(supply_map)
           << ",\"trash\":" << json_count_map(trash_map)
           << ",\"my_hand\":" << json_count_map(my_hand_map)
           << ",\"my_draw\":" << json_count_map(my_draw_map)
           << ",\"my_discard\":" << json_count_map(my_discard_map)
           << ",\"my_in_play\":" << json_count_map(my_in_play_map)
           << ",\"my_set_aside\":" << json_count_map(my_set_aside_map)
           << ",\"my_known_0\":" << (known0.empty() ? "null" : json_escape(known0))
           << ",\"my_known_1\":" << (known1.empty() ? "null" : json_escape(known1))
           << ",\"my_hand_len\":" << me.hand.Length()
           << ",\"my_draw_len\":" << me.deck.Length()
           << ",\"my_discard_len\":" << me.discard.Length()
           << ",\"my_set_aside_len\":" << my_set_aside.size()
           << ",\"opp_total_owned\":" << json_count_map(opp_total_map)
           << ",\"opp_in_play\":" << json_count_map(opp_in_play_map)
           << ",\"opp_discard_top\":" << (opp_discard_top.empty() ? "null" : json_escape(opp_discard_top))
           << ",\"opp_hand_len\":" << op.hand.Length()
           << ",\"opp_draw_len\":" << op.deck.Length()
           << ",\"opp_discard_len\":" << op.discard.Length()
           << ",\"decision_kind\":" << json_escape(decision_kind)
           << ",\"decision_type\":" << json_escape(d.type == DecisionDiscreteChoice ? "discrete" : "cards")
           << ",\"min_cards\":" << d.minimumCards
           << ",\"max_cards\":" << d.maximumCards
           << ",\"gain_max_cost\":" << gain_max_cost
           << ",\"revealed\":" << (revealed_card.empty() ? "null" : json_escape(revealed_card))
           << ",\"choices\":" << json_str_list(choices)
           << "}\n";

        cout << os.str() << flush;

        // Read single-line response from Python:
        //   discrete: "CHOICE 0" or "CHOICE 1"
        //   single card or pass: "PASS" or "CARDS card1|card2|..."
        string reply;
        if (!getline(cin, reply)) {
            cerr << "PlayerPipe: EOF on stdin waiting for move" << endl;
            abort();
        }
        if (!reply.empty() && reply.back() == '\r') reply.pop_back();

        if (d.type == DecisionDiscreteChoice) {
            PersistentAssert(reply.rfind("CHOICE ", 0) == 0, String("Expected CHOICE reply, got: ") + reply.c_str());
            int ch = stoi(reply.substr(7));
            PersistentAssert(ch >= 0 && ch < (int)d.minimumCards, "Discrete choice out of range");
            response.choice = (UINT)ch;
            return;
        }

        if (reply == "PASS") {
            PersistentAssert(d.minimumCards == 0, "PASS sent for mandatory card decision");
            response.singleCard = nullptr;
            response.cards.FreeMemory();
            return;
        }

        PersistentAssert(reply.rfind("CARDS ", 0) == 0, String("Expected CARDS or PASS reply, got: ") + reply.c_str());
        string payload = reply.substr(6);
        vector<Card*> picked;
        if (!payload.empty()) {
            size_t start = 0;
            while (start <= payload.size()) {
                size_t bar = payload.find('|', start);
                string cname = (bar == string::npos) ? payload.substr(start) : payload.substr(start, bar - start);
                Card *card = s.data->cards->GetCard(String(cname.c_str()));
                PersistentAssert(card != nullptr, String("Unknown card in reply: ") + cname.c_str());
                picked.push_back(card);
                if (bar == string::npos) break;
                start = bar + 1;
            }
        }
        PersistentAssert(picked.size() >= d.minimumCards && picked.size() <= d.maximumCards,
                         "Card count out of legal range in reply");

        if (d.activeCard == nullptr) {
            response.singleCard = picked.empty() ? nullptr : picked[0];
        } else {
            response.cards.FreeMemory();
            for (Card *c : picked) response.cards.PushEnd(c);
        }
    }
};

// ============================================================================
// Helper: parse leaderboard file emitted by Provincial's MetaTestChamber
// ============================================================================

struct LeaderEntry {
    int index = 0;
    double score = -1e9;
    string menu;
};

static vector<LeaderEntry> parse_leaderboard_file(const string &path) {
    ifstream f(path);
    PersistentAssert(!f.fail(), String("Cannot open leaderboard file: ") + path.c_str());
    vector<LeaderEntry> out;
    string line;
    while (getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("Leader ", 0) == 0) {
            size_t t1 = line.find('\t');
            size_t t2 = (t1 == string::npos) ? string::npos : line.find('\t', t1 + 1);
            if (t1 != string::npos && t2 != string::npos) {
                LeaderEntry e;
                e.index = stoi(line.substr(7, line.find(':') - 7));
                e.score = stod(line.substr(t1 + 1, t2 - t1 - 1));
                e.menu = line.substr(t2 + 1);
                out.push_back(e);
            }
        }
    }
    return out;
}

static GameOptions make_random_split_options(const CardDatabase &cards, const string &kingdom_csv) {
    GameOptions options;
    options.SetupGame(cards, String((kingdom_csv + "|34Split|NoProsperity").c_str()));
    options.startingCondition = StartingConditionRandom;
    options.prosperity = false;
    PersistentAssert(options.supplyPiles.Length() == 10, "Kingdom must have 10 valid Base cards");
    return options;
}

// ============================================================================
// Subcommand: evolve
// ============================================================================

static int cmd_evolve(const map<string, string> &args) {
    string data_dir = args.at("data-dir");
    string kingdom = args.at("kingdom");
    int gens = args.count("gens") ? stoi(args.at("gens")) : 32;
    int chambers = args.count("chambers") ? stoi(args.at("chambers")) : 2;
    uint64_t seed = args.count("seed") ? stoull(args.at("seed")) : 42;
    string workdir = args.count("workdir") ? args.at("workdir") : "/tmp/provincial_evolve_work";
    string out_path = args.count("out") ? args.at("out") : "";

    PersistentAssert(gens >= 4 && gens % 4 == 0, "gens must be a positive multiple of 4 for MetaTestChamber leaderboard");
    PersistentAssert(chdir(data_dir.c_str()) == 0, String("Failed to chdir to ") + data_dir.c_str());

    prov_srand(seed);
    CardDatabase cards;
    cards.Init(false);
    GameOptions options = make_random_split_options(cards, kingdom);

    if (workdir.back() != '/') workdir.push_back('/');
    Utility::MakeDirectory(String((workdir + "generations/").c_str()));
    Utility::MakeDirectory(String((workdir + "leaderboard/").c_str()));
    Utility::MakeDirectory(String((workdir + "progression/").c_str()));

    Console::quiet = true;
    Clock timer;

    MetaTestChamber meta;
    meta.StrategizeStart(cards, options, String(workdir.c_str()), chambers);
    for (int g = 0; g < gens; g++) {
        meta.StrategizeStep(cards);
    }
    double evolve_sec = timer.Elapsed();

    // Parse final leaderboard (MetaTestChamber runs a 20,000-game playoff across chambers at gen % 4 == 0;
    // for chambers == 1, read leaderboard/<gens>.txt directly).
    char gen_buf[16];
    snprintf(gen_buf, sizeof(gen_buf), "%03d", gens);
    string lb_path = workdir + "leaderboard/" + string(gen_buf) + ".txt";
    vector<LeaderEntry> leaders = parse_leaderboard_file(lb_path);
    PersistentAssert(!leaders.empty(), "No leaders found in final leaderboard");

    LeaderEntry best = leaders[0];
    for (const auto &e : leaders) {
        if (e.score > best.score) best = e;
    }

    // Quick 2,000-game sanity check of evolved champion vs Provincial's built-in BigMoney
    PlayerHeuristic champ(new BuyAgendaMenu(cards, String(best.menu.c_str())));
    PlayerHeuristic bm(new BuyAgendaBigMoney());
    TestChamber eval_chamber;
    TestParameters tp;
    tp.options = options;
    tp.players[0] = &champ;
    tp.players[1] = &bm;
    tp.minGameCount = 2000;
    tp.maxGameCount = 2000;
    TestResult vs_bm = eval_chamber.Test(cards, tp, false);

    ostringstream os;
    os << "{"
       << "\"kingdom\":" << json_escape(string(options.ToString().CString()))
       << ",\"gens\":" << gens
       << ",\"chambers\":" << chambers
       << ",\"seed\":" << seed
       << ",\"elapsed_s\":" << fixed << setprecision(2) << evolve_sec
       << ",\"best_menu\":" << json_escape(best.menu)
       << ",\"best_interchamber_margin\":" << setprecision(3) << best.score
       << ",\"vs_big_money_win_rate\":" << setprecision(4) << vs_bm.winRatio[0]
       << ",\"chamber_leaders\":[";
    for (size_t i = 0; i < leaders.size(); i++) {
        if (i > 0) os << ",";
        os << "{\"chamber\":" << leaders[i].index
           << ",\"score\":" << setprecision(3) << leaders[i].score
           << ",\"menu\":" << json_escape(leaders[i].menu) << "}";
    }
    os << "]}\n";

    if (!out_path.empty()) {
        ofstream outf(out_path);
        outf << os.str();
    }
    cout << os.str() << flush;
    return 0;
}

// ============================================================================
// Subcommand: match (runs seat-swapped pairs inside unmodified Provincial)
// ============================================================================

static int cmd_match(const map<string, string> &args) {
    string data_dir = args.at("data-dir");
    string kingdom = args.at("kingdom");
    string menu_str = args.count("menu") ? args.at("menu") : "";
    string opponent_kind = args.count("opponent") ? args.at("opponent") : "provincial";
    int pairs = args.count("pairs") ? stoi(args.at("pairs")) : 100;
    uint64_t base_seed = args.count("seed") ? stoull(args.at("seed")) : 10000;

    PersistentAssert(chdir(data_dir.c_str()) == 0, String("Failed to chdir to ") + data_dir.c_str());

    Console::quiet = true;
    logging = true;       // Needed for exact KnownTopTracker (Bureaucrat topdeck tracking)
    decisionText = false;

    CardDatabase cards;
    cards.Init(false);
    GameOptions options = make_random_split_options(cards, kingdom);

    BuyAgenda *opp_agenda = nullptr;
    if (opponent_kind == "big_money") {
        opp_agenda = new BuyAgendaBigMoney();
    } else {
        PersistentAssert(!menu_str.empty(), "--menu is required when --opponent=provincial");
        opp_agenda = new BuyAgendaMenu(cards, String(menu_str.c_str()));
    }
    PlayerHeuristic opp_player(opp_agenda);

    KnownTopTracker tracker;
    PlayerPipe rl_player;
    rl_player.tracker = &tracker;

    // Emit initial handshake line with exact active 10 kingdom cards
    vector<string> active_kingdom;
    for (Card *c : options.supplyPiles) active_kingdom.push_back(string(c->name.CString()));
    cout << "{\"type\":\"ready\",\"kingdom\":" << json_str_list(active_kingdom)
         << ",\"pairs\":" << pairs
         << ",\"opponent\":" << json_escape(opponent_kind)
         << ",\"menu\":" << json_escape(menu_str) << "}\n" << flush;

    DominionGame game;
    game.Init(cards);

    double total_score = 0.0;
    double seat0_score = 0.0;
    double seat1_score = 0.0;
    int wins = 0, draws = 0, losses = 0, truncations = 0;
    double total_turns = 0.0;

    for (int pair_idx = 0; pair_idx < pairs; pair_idx++) {
        // Find a deterministic seed where players[0] goes first in unmodified State::NewGame.
        // We reuse this exact seed for both games of the pair so Seat 0 & Seat 1 get identical
        // starting hands swapped between the two agents (true variance-reduced seat-swapped pairing).
        uint64_t pair_seed = base_seed + (uint64_t)pair_idx * 1009ULL;
        {
            Vector<PlayerInfo> dummy_players;
            dummy_players.PushEnd(PlayerInfo(0, "p0", &opp_player));
            dummy_players.PushEnd(PlayerInfo(1, "p1", &opp_player));
            while (true) {
                prov_srand_thread(pair_seed);
                game.NewGame(dummy_players, options);
                if (game.state().players[0].turns == 1 && game.state().players[1].turns == 0) break;
                pair_seed += 1;
            }
        }

        for (int rl_seat = 0; rl_seat < 2; rl_seat++) {
            rl_player.my_seat = rl_seat;
            tracker.reset();

            Vector<PlayerInfo> players;
            if (rl_seat == 0) {
                players.PushEnd(PlayerInfo(0, "p0", &rl_player));
                players.PushEnd(PlayerInfo(1, "p1", &opp_player));
            } else {
                players.PushEnd(PlayerInfo(0, "p0", &opp_player));
                players.PushEnd(PlayerInfo(1, "p1", &rl_player));
            }

            prov_srand_thread(pair_seed);
            game.NewGame(players, options);
            PersistentAssert(game.state().players[0].turns == 1, "Expected seat 0 to start first");

            State &s = game.state();
            while (s.decision.type != DecisionGameOver) {
                tracker.update(s);
                int controller_idx = (s.decision.controllingPlayer == -1) ? (int)s.player : s.decision.controllingPlayer;
                DecisionResponse resp;
                s.data->players[controller_idx].controller->MakeDecision(s, resp);
                s.ProcessDecision(resp);
                s.AdvanceToNextDecision(0);
            }

            int rl_vp = s.PlayerScore(rl_seat);
            int opp_vp = s.PlayerScore(1 - rl_seat);
            int turns = max(s.players[0].turns, s.players[1].turns);
            bool truncated = (s.players[0].turns >= 100 || s.players[1].turns >= 100) &&
                             (s.EmptySupplyPiles() < 3 && s.SupplyCount(s.data->baseCards.province) > 0);
            if (truncated) truncations++;

            Vector<int> winners = s.WinningPlayers();
            double sc = 0.0;
            if (winners.Contains(rl_seat)) sc = 1.0 / (double)winners.Length();

            total_score += sc;
            if (rl_seat == 0) seat0_score += sc; else seat1_score += sc;
            if (sc > 0.75) wins++;
            else if (sc < 0.25) losses++;
            else draws++;
            total_turns += turns;

            cout << "{\"type\":\"game_end\""
                 << ",\"pair\":" << pair_idx
                 << ",\"rl_seat\":" << rl_seat
                 << ",\"rl_score\":" << sc
                 << ",\"rl_vp\":" << rl_vp
                 << ",\"opp_vp\":" << opp_vp
                 << ",\"rl_turns\":" << s.players[rl_seat].turns
                 << ",\"opp_turns\":" << s.players[1 - rl_seat].turns
                 << ",\"truncated\":" << (truncated ? "true" : "false")
                 << "}\n" << flush;
        }
    }

    int total_games = pairs * 2;
    cout << "{\"type\":\"summary\""
         << ",\"pairs\":" << pairs
         << ",\"games\":" << total_games
         << ",\"win_rate\":" << fixed << setprecision(5) << (total_score / total_games)
         << ",\"seat0_win_rate\":" << (seat0_score / pairs)
         << ",\"seat1_win_rate\":" << (seat1_score / pairs)
         << ",\"wins\":" << wins
         << ",\"draws\":" << draws
         << ",\"losses\":" << losses
         << ",\"truncations\":" << truncations
         << ",\"mean_turns\":" << setprecision(2) << (total_turns / total_games)
         << ",\"rl_decisions\":" << rl_player.decision_calls
         << "}\n" << flush;

    return 0;
}

// ============================================================================
// Main CLI entry point
// ============================================================================

int main(int argc, char *argv[]) {
    if (argc < 2) {
        cerr << "Usage: provincial_cli <evolve|match> --key value ..." << endl;
        return 1;
    }
    string cmd = argv[1];
    map<string, string> args;
    for (int i = 2; i < argc; i++) {
        string a(argv[i]);
        if (a.rfind("--", 0) == 0 && i + 1 < argc) {
            args[a.substr(2)] = argv[++i];
        }
    }

    if (cmd == "evolve") return cmd_evolve(args);
    if (cmd == "match") return cmd_match(args);

    cerr << "Unknown command: " << cmd << endl;
    return 1;
}
