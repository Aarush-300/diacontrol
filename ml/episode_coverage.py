"""Audit episode opportunities in existing v2 caches. Run with python -m ml.episode_coverage."""
import csv
import json
from bisect import bisect_left
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "ml/cache/v2"


def opportunities(times, onset, minimum, maximum):
    """Count decisions with minimum < onset - decision <= maximum."""
    return bisect_left(times, onset - minimum) - bisect_left(times, onset - maximum)


def ledger():
    for path in sorted(CACHE.glob("mayo_v2_*.npz")):
        pid = path.stem.split("_")[-1]
        with np.load(path) as data:
            decisions = np.unique(data["ts"])
            for onset in np.unique(data["all_seizures"]):
                count = opportunities(decisions, int(onset), 60, 180)
                yield ("seizure", pid, int(onset), int(onset), "wearable", count)
    for path in sorted((ROOT / "SeizureTimesOnly").rglob("*.txt")):
        for onset in sorted(set(map(int, path.read_text().split()))):
            yield ("seizure", path.stem, onset, onset, "timing_only", 0)
    for path in sorted(CACHE.glob("hupa_v2_*.npz")):
        with np.load(path) as data:
            timeline = json.loads(data["timeline"].item())
            times = sorted({r["ts"] for r in timeline if r["hr_covered"]})
            episodes = json.loads(data["episodes"].item())
            # Recover the wall clock used when the legacy cache serialized naive datetimes.
            # Validate against each original participant inventory before using the offset.
            def overnight(ts):
                hour = ((ts + 19800) % 86400) // 3600
                return hour >= 22 or hour < 7

            inventory = json.loads(data["inventory"].item())
            if sum(overnight(ep["first_low_ts"]) for ep in episodes) != inventory["unique_cgm_episodes_overnight"]:
                raise ValueError(f"Cache wall-clock mismatch in {path.name}")
            for ep in episodes:
                onset = ep["first_low_ts"]
                count = opportunities(times, onset, 0, 1800)
                yield ("glucose", ep["participant_id"], ep["episode_id"], onset,
                       "overnight" if overnight(onset) else "daytime", count)


def main():
    rows = list(ledger())
    if not rows or len({r[:3] for r in rows}) != len(rows):
        raise ValueError("Missing ledger or duplicate episode keys")
    out = ROOT / "ml/artifacts/episode_coverage.csv"
    with out.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("condition", "participant", "episode_id", "onset_ts",
                         "reference_scope", "v2_decision_opportunities"))
        writer.writerows(rows)
    print(Counter((r[0], r[4], bool(r[5])) for r in rows))


if __name__ == "__main__":
    main()

