"""Audit reference-first episode opportunities across v2 caches and v3 CGM streams.

Run with:
    python -m ml.episode_coverage
    python -m ml.episode_coverage --cgm-v3-only
"""
from __future__ import annotations

import argparse
import csv
import json
from bisect import bisect_left
from collections import Counter
from pathlib import Path

import numpy as np

from ml.cgm_v3.features import generate_decision_times
from ml.cgm_v3.labels import audit_input_opportunities, compute_reference_coverage, extract_reference_episodes
from ml.cgm_v3.sources import load_all_cgm_streams

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "ml/cache/v2"


def opportunities(times, onset, minimum, maximum):
    """Count decisions with minimum < onset - decision <= maximum."""
    return bisect_left(times, onset - minimum) - bisect_left(times, onset - maximum)


def legacy_ledger(tz_offset_sec: int | None = None):
    """Reference-first ledger for optional legacy Mayo & HUPA caches (preserves 0-window participants)."""
    for path in sorted(CACHE.glob("mayo_v2_*.npz")):
        pid = path.stem.split("_")[-1]
        with np.load(path) as data:
            decisions = np.unique(data["ts"])
            for onset in np.unique(data["all_seizures"]):
                count = opportunities(decisions, int(onset), 60, 180)
                yield ("seizure", pid, int(onset), int(onset), "wearable", count)
    seizure_only_dir = ROOT / "SeizureTimesOnly"
    if seizure_only_dir.is_dir():
        for path in sorted(seizure_only_dir.rglob("*.txt")):
            for onset in sorted(set(map(int, path.read_text().split()))):
                yield ("seizure", path.stem, onset, onset, "timing_only", 0)
    for path in sorted(CACHE.glob("hupa_v2_*.npz")):
        with np.load(path) as data:
            timeline = json.loads(data["timeline"].item())
            times = sorted({r["ts"] for r in timeline if r["hr_covered"]})
            episodes = json.loads(data["episodes"].item())
            inventory = json.loads(data["inventory"].item())
            manifest = json.loads(data["manifest"].item()) if "manifest" in data else {}
            eff_offset = tz_offset_sec
            if eff_offset is None:
                eff_offset = manifest.get("source_tz_offset_sec")
            if eff_offset is None:
                raise ValueError(
                    f"Missing explicit source_tz_offset_sec for {path.name}; pass --hupa-tz-offset-sec."
                )

            def overnight(ts: int) -> bool:
                hour = ((int(ts) + int(eff_offset)) % 86400) // 3600
                return hour >= 22 or hour < 7

            if sum(overnight(ep["first_low_ts"]) for ep in episodes) != inventory["unique_cgm_episodes_overnight"]:
                raise ValueError(f"Cache wall-clock mismatch in {path.name} for offset={eff_offset}s")
            for ep in episodes:
                onset = ep["first_low_ts"]
                count = opportunities(times, onset, 0, 1800)
                yield (
                    "glucose_hupa",
                    ep["participant_id"],
                    ep["episode_id"],
                    onset,
                    "overnight" if overnight(onset) else "daytime",
                    count,
                )


def cgm_v3_coverage_report(delay_sec: int = 60) -> dict:
    """Reference-first opportunity audit for Manchester T1D-UOM + BrisT1D-Open (read-only)."""
    streams = load_all_cgm_streams(delay_sec=delay_sec)
    total_eps = 0
    total_overnight = 0
    totals = {
        "grid_15m_lead_1s": 0,
        "grid_15m_lead_5m": 0,
        "grid_5m_lead_1s": 0,
        "grid_5m_lead_5m": 0,
        "on_receipt_lead_1s": 0,
        "on_receipt_lead_5m": 0,
        "monitored_hours_all": 0.0,
        "monitored_hours_overnight": 0.0,
        "scheduled_span_hours_all": 0.0,
        "coverage_gap_hours_all": 0.0,
    }
    ledger_rows: list[dict] = []
    for st in streams:
        eps = extract_reference_episodes(st)
        cov_all = compute_reference_coverage(st.meas_ts_sec, overnight_only=False)
        cov_ov = compute_reference_coverage(st.meas_ts_sec, overnight_only=True)
        totals["monitored_hours_all"] += cov_all["monitored_hours"]
        totals["monitored_hours_overnight"] += cov_ov["monitored_hours"]
        totals["scheduled_span_hours_all"] += cov_all["scheduled_span_hours"]
        totals["coverage_gap_hours_all"] += cov_all["coverage_gap_hours"]

        g15 = generate_decision_times(st, "grid_15m")
        g5 = generate_decision_times(st, "grid_5m")
        rec = generate_decision_times(st, "on_receipt")

        o15_1 = audit_input_opportunities(st, eps, g15, min_lead_sec=1)
        o15_5 = audit_input_opportunities(st, eps, g15, min_lead_sec=300)
        o5_1 = audit_input_opportunities(st, eps, g5, min_lead_sec=1)
        o5_5 = audit_input_opportunities(st, eps, g5, min_lead_sec=300)
        or_1 = audit_input_opportunities(st, eps, rec, min_lead_sec=1)
        or_5 = audit_input_opportunities(st, eps, rec, min_lead_sec=300)

        totals["grid_15m_lead_1s"] += o15_1["episodes_with_opportunity"]
        totals["grid_15m_lead_5m"] += o15_5["episodes_with_opportunity"]
        totals["grid_5m_lead_1s"] += o5_1["episodes_with_opportunity"]
        totals["grid_5m_lead_5m"] += o5_5["episodes_with_opportunity"]
        totals["on_receipt_lead_1s"] += or_1["episodes_with_opportunity"]
        totals["on_receipt_lead_5m"] += or_5["episodes_with_opportunity"]
        total_eps += len(eps)
        total_overnight += sum(1 for e in eps if e.scope == "overnight")

        for ep in eps:
            ledger_rows.append(
                {
                    "condition": ep.condition,
                    "participant_id": ep.participant_id,
                    "source": ep.source,
                    "event_id": ep.event_id,
                    "onset_ts": ep.onset_ts,
                    "onset_iso": ep.onset_iso,
                    "preceding_non_low_ts": ep.preceding_non_low_ts,
                    "onset_gap_sec": ep.onset_gap_sec,
                    "onset_uncertain": ep.onset_uncertain,
                    "sustained_low_15m": ep.sustained_low_15m,
                    "scope": ep.scope,
                    "opp_15m_1s": int(ep.event_id in o15_1["hit_event_ids"]),
                    "opp_5m_1s": int(ep.event_id in o5_1["hit_event_ids"]),
                    "opp_receipt_1s": int(ep.event_id in or_1["hit_event_ids"]),
                    "opp_receipt_5m": int(ep.event_id in or_5["hit_event_ids"]),
                }
            )

    for k in ("monitored_hours_all", "monitored_hours_overnight", "scheduled_span_hours_all", "coverage_gap_hours_all"):
        totals[k] = round(totals[k], 2)

    return {
        "delay_assumption_sec": delay_sec,
        "participants": len(streams),
        "total_observed_episodes": total_eps,
        "total_overnight_episodes": total_overnight,
        "summary": totals,
        "ledger_rows": ledger_rows,
    }


def main():
    parser = argparse.ArgumentParser(description="Reference-first episode coverage audit.")
    parser.add_argument("--hupa-tz-offset-sec", type=int, default=None, help="Explicit HUPA source timezone offset (seconds).")
    parser.add_argument("--delay-sec", type=int, default=60, help="Assumed CGM reading receipt delay (seconds).")
    parser.add_argument("--cgm-v3-only", action="store_true", help="Only run v3 CGM reference coverage audit.")
    args = parser.parse_args()

    out_dir = ROOT / "ml/artifacts/cgm_v3"
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = cgm_v3_coverage_report(delay_sec=args.delay_sec)
    csv_path = out_dir / "coverage_ledger_v3.csv"
    if rep["ledger_rows"]:
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rep["ledger_rows"][0].keys()))
            w.writeheader()
            w.writerows(rep["ledger_rows"])
    summary_out = {k: v for k, v in rep.items() if k != "ledger_rows"}
    (out_dir / "coverage_summary_v3.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    print("CGM v3 coverage:", json.dumps(summary_out, indent=2))

    if not args.cgm_v3_only and CACHE.exists():
        rows = list(legacy_ledger(tz_offset_sec=args.hupa_tz_offset_sec))
        if rows:
            if len({r[:3] for r in rows}) != len(rows):
                raise ValueError("Duplicate episode keys in legacy ledger")
            out = ROOT / "ml/artifacts/episode_coverage.csv"
            with out.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(("condition", "participant", "episode_id", "onset_ts",
                                 "reference_scope", "v2_decision_opportunities"))
                writer.writerows(rows)
            print("Legacy ledger:", Counter((r[0], r[4], bool(r[5])) for r in rows))


if __name__ == "__main__":
    main()
