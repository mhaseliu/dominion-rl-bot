"""Recompute the Provincial benchmarks and head-to-head score from saved records."""

import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1] / "runs"
RUNS = [
    ("20M run (gb10_base2e_3m_20m_seed2)", ROOT / "gb10_base2e_3m_20m_seed2" / "provincial_bench" / "results.json"),
    ("4.3M run (modal_base2e_3m_seed1)", ROOT / "modal_base2e_3m_seed1" / "provincial_bench" / "results.json"),
]
H2H_REPORT = ROOT / "gb10_base2e_3m_20m_seed2" / "h2h_vs_modal_ema.json"


def check_provincial_report(label: str, path: Path):
    report = json.loads(path.read_text(encoding="utf-8"))
    boards = {
        bid: b for bid, b in report["boards"].items() if b["split"] == "random_test"
    }
    kingdoms = {frozenset(b["kingdom_rust"]) for b in boards.values()}
    if len(kingdoms) != 20 or len(boards) != 20:
        raise ValueError(f"{label}: expected 20 distinct held-out kingdoms")

    print(f"=== {label} ===")
    for weights in ("ema", "live"):
        rows = [b[weights] for b in boards.values()]
        scores = []
        for row in rows:
            games = row["wins"] + row["draws"] + row["losses"]
            if games != 200 or games != row["games"] or row["truncations"]:
                raise ValueError(f"{label}: expected 200 completed games for {row['id']}")
            scores.append((row["wins"] + 0.5 * row["draws"]) / games)

        ahead = sum(score > 0.5 for score in scores)
        tied = scores.count(0.5)
        behind = len(boards) - ahead - tied
        summary = report[f"random_test_summary_{weights}"]
        # The report's win_rate fields count each draw as half a win.
        if (
            abs(mean(scores) - summary["mean_win_rate"]) > 1e-5
            or [ahead, tied, behind] != summary["boards_won_tied_lost"]
        ):
            raise ValueError(f"{label}: saved {weights} summary disagrees with per-kingdom results")

        wins, draws, losses = (sum(row[k] for row in rows) for k in ("wins", "draws", "losses"))
        score = f"{100 * mean(scores):.4f}".rstrip("0").rstrip(".")
        print(f"  {weights.upper()}: {wins:,} wins, {draws:,} draws, {losses:,} losses")
        print(f"    Score {score}% | ahead {ahead}, tied {tied}, behind {behind}")

    return {bid: (b["kingdom_rust"], b["provincial_menu"]) for bid, b in boards.items()}


def main():
    signatures = [check_provincial_report(label, path) for label, path in RUNS]
    if signatures[0] != signatures[1]:
        raise ValueError("Runs did not evaluate against the exact same 20 kingdoms and Provincial strategies")
    print("\nVerified: both runs played the exact same 20 held-out kingdoms and Provincial strategies.")

    h2h = json.loads(H2H_REPORT.read_text(encoding="utf-8"))["results"]["random_test"]
    games = h2h["wins"] + h2h["draws"] + h2h["losses"] + h2h["truncated"]
    score = (h2h["wins"] + 0.5 * (h2h["draws"] + h2h["truncated"])) / games
    if games != h2h["total_games"] or round(score, 5) != h2h["mean_score"]:
        raise ValueError("Saved head-to-head summary disagrees with game counts")
    print(
        f"Head-to-head (20M vs 4.3M EMA, random_test): "
        f"{h2h['wins']} wins, {h2h['draws']} draws, {h2h['losses']} losses, {h2h['truncated']} cut short "
        f"-> {score * 100:.2f}% ({h2h['elo_diff']:+.1f} Elo)"
    )


if __name__ == "__main__":
    main()
