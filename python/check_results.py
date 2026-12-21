"""Recompute the Provincial benchmark from the saved per-kingdom records."""

import json
from pathlib import Path
from statistics import mean

RUN = Path(__file__).resolve().parents[1] / "runs" / "modal_base2e_3m_seed1"
REPORT = RUN / "provincial_bench" / "results.json"


def main():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    boards = [b for b in report["boards"].values() if b["split"] == "random_test"]
    kingdoms = {frozenset(b["kingdom_rust"]) for b in boards}
    if len(kingdoms) != 20 or len(boards) != 20:
        raise ValueError("Expected 20 distinct held-out kingdoms")

    for weights in ("ema", "live"):
        rows = [b[weights] for b in boards]
        scores = []
        for row in rows:
            games = row["wins"] + row["draws"] + row["losses"]
            if games != 200 or games != row["games"] or row["truncations"]:
                raise ValueError(f"Expected 200 completed games for {row['id']}")
            scores.append((row["wins"] + 0.5 * row["draws"]) / games)

        ahead = sum(score > 0.5 for score in scores)
        tied = scores.count(0.5)
        behind = len(boards) - ahead - tied
        summary = report[f"random_test_summary_{weights}"]
        # The report's win_rate fields count each draw as half a win.
        if (
            round(mean(scores), 5) != summary["mean_win_rate"]
            or [ahead, tied, behind] != summary["boards_won_tied_lost"]
        ):
            raise ValueError(f"Saved {weights} summary disagrees with per-kingdom results")

        wins, draws, losses = (sum(row[k] for row in rows) for k in ("wins", "draws", "losses"))
        print(f"{weights.upper()}: {wins:,} wins, {draws:,} draws, {losses:,} losses")
        score = f"{100 * mean(scores):.3f}".rstrip("0").rstrip(".")
        print(f"  Score {score}% | ahead {ahead}, tied {tied}, behind {behind}")


if __name__ == "__main__":
    main()
