"""Chronological episode replay, warning lead-time, and exposure metrics (Step 3)."""
from __future__ import annotations

from datetime import datetime
from typing import Iterable

import numpy as np


CANCEL_WINDOW_SEC = 30
REARM_COOLDOWN_SEC = 60
ASSUMED_RELAY_DELAY_SEC = 15  # 30s cancel + 15s BLE/HTTPS relay -> 45s to caregiver arrival


def merge_intervals(intervals: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    ordered = sorted((int(a), int(b)) for a, b in intervals if int(b) > int(a))
    if not ordered:
        return []
    merged = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def replay_participant_predictions(
    participant_id: str,
    window_ts: np.ndarray,
    window_scores: np.ndarray,
    window_thresholds: np.ndarray,
    window_event_ids: np.ndarray,
    monitored_intervals: list[tuple[int, int]],
    events: list[dict],
    cadence_sec: int,
    horizon_sec: int,
    unit_hours: float,
    wearer_cancels_false_alerts: bool = False,
) -> dict:
    """Replay threshold crossings chronologically using firmware warning/rearm semantics.

    `events` is built independently from ground truth:
      - each item has `event_id` (int), `onset_ts` (int), `eligible` (bool),
        `missed_during_abstention` (bool), and optional `preceding_non_low_to_onset_sec`.
    """
    merged = merge_intervals(monitored_intervals)
    monitored_sec = sum(e - s for s, e in merged)
    monitored_hours = monitored_sec / 3600.0
    observed_nights = len({datetime.fromtimestamp(s).date() for s, _ in merged})

    event_map = {int(ev["event_id"]): ev for ev in events}
    order = np.argsort(window_ts)
    ts_s = window_ts[order]
    sc_s = window_scores[order]
    th_s = window_thresholds[order]
    ev_s = window_event_ids[order]

    local_warnings: list[dict] = []
    caregiver_escalations: list[dict] = []

    cooldown_until_ts = -1
    warned_event_ids: set[int] = set()
    caregiver_before_onset_ids: set[int] = set()
    late_caregiver_event_ids: set[int] = set()
    lead_times_local_sec: list[float] = []
    lead_times_caregiver_sec: list[float] = []
    false_local_warnings = 0
    false_caregiver_escalations = 0

    for t, score, thr, ev_id in zip(ts_s.tolist(), sc_s.tolist(), th_s.tolist(), ev_s.tolist()):
        if not np.isfinite(score) or not np.isfinite(thr):
            continue
        if t < cooldown_until_ts:
            continue
        if score >= thr:
            # New local haptic warning starts at t; 30s cancel window expires at t + 30s.
            # Uncancelled warnings release the controller when the deadline expires.
            cooldown_until_ts = t + CANCEL_WINDOW_SEC
            is_true = ev_id > 0 and ev_id in event_map
            ev_onset = int(event_map[ev_id]["onset_ts"]) if is_true else None
            caregiver_arrival_ts = t + CANCEL_WINDOW_SEC + ASSUMED_RELAY_DELAY_SEC

            local_warnings.append(
                {
                    "participant_id": participant_id,
                    "warn_ts": int(t),
                    "event_id": int(ev_id) if is_true else 0,
                    "is_true_positive": is_true,
                }
            )
            if is_true and ev_onset is not None:
                if ev_id not in warned_event_ids:
                    warned_event_ids.add(ev_id)
                    lead_times_local_sec.append(float(ev_onset - t))
            else:
                false_local_warnings += 1

            # Under dataset assumptions, wearer cancellation is unknown; default assumes uncancelled
            # unless `wearer_cancels_false_alerts` is explicitly enabled for counterfactual reporting.
            cancelled_by_wearer = wearer_cancels_false_alerts and (not is_true)
            if cancelled_by_wearer:
                # Counterfactual assumes immediate cancellation at the warning timestamp.
                cooldown_until_ts = t + REARM_COOLDOWN_SEC
            if not cancelled_by_wearer:
                arrived_before_onset = (ev_onset is not None) and (caregiver_arrival_ts < ev_onset)
                caregiver_escalations.append(
                    {
                        "participant_id": participant_id,
                        "escalated_ts": int(t + CANCEL_WINDOW_SEC),
                        "caregiver_arrival_ts": int(caregiver_arrival_ts),
                        "event_id": int(ev_id) if is_true else 0,
                        "arrived_before_onset": arrived_before_onset,
                    }
                )
                if is_true and ev_onset is not None:
                    if arrived_before_onset:
                        if ev_id not in caregiver_before_onset_ids:
                            caregiver_before_onset_ids.add(ev_id)
                            lead_times_caregiver_sec.append(float(ev_onset - caregiver_arrival_ts))
                    else:
                        if ev_id not in caregiver_before_onset_ids:
                            late_caregiver_event_ids.add(ev_id)
                else:
                    false_caregiver_escalations += 1

    total_annotated = len(events)
    eligible_events = sum(1 for ev in events if ev.get("eligible", False))
    missed_abstention = sum(1 for ev in events if ev.get("missed_during_abstention", False))

    return {
        "participant_id": participant_id,
        "monitored_hours": round(monitored_hours, 3),
        "observed_nights": observed_nights,
        "total_annotated_episodes": total_annotated,
        "eligible_episodes": eligible_events,
        "episodes_missed_during_abstention": missed_abstention,
        "episodes_warned_local": len(warned_event_ids),
        "episodes_warned_caregiver_before_onset": len(caregiver_before_onset_ids),
        "episodes_late_caregiver_escalation": len(late_caregiver_event_ids),
        "local_warnings_total": len(local_warnings),
        "false_local_warnings": false_local_warnings,
        "false_local_warnings_per_unit_hours": round(false_local_warnings / max(1e-6, monitored_hours / unit_hours), 3)
        if monitored_hours > 0
        else None,
        "caregiver_escalations_total": len(caregiver_escalations),
        "false_caregiver_escalations": false_caregiver_escalations,
        "false_caregiver_escalations_per_unit_hours": round(
            false_caregiver_escalations / max(1e-6, monitored_hours / unit_hours), 3
        )
        if monitored_hours > 0
        else None,
        "lead_time_local_sec": lead_times_local_sec,
        "lead_time_caregiver_sec": lead_times_caregiver_sec,
        "local_warnings_log": local_warnings,
    }


def aggregate_replay_reports(per_participant_reports: list[dict], unit_hours: float) -> dict:
    total_hours = sum(r["monitored_hours"] for r in per_participant_reports)
    total_nights = sum(r["observed_nights"] for r in per_participant_reports)
    total_ann = sum(r["total_annotated_episodes"] for r in per_participant_reports)
    total_elig = sum(r["eligible_episodes"] for r in per_participant_reports)
    missed_abs = sum(r["episodes_missed_during_abstention"] for r in per_participant_reports)
    warned_local = sum(r["episodes_warned_local"] for r in per_participant_reports)
    warned_cg = sum(r["episodes_warned_caregiver_before_onset"] for r in per_participant_reports)
    late_cg = sum(r["episodes_late_caregiver_escalation"] for r in per_participant_reports)
    false_local = sum(r["false_local_warnings"] for r in per_participant_reports)
    false_cg = sum(r["false_caregiver_escalations"] for r in per_participant_reports)

    all_lt_local = [x for r in per_participant_reports for x in r["lead_time_local_sec"]]
    all_lt_cg = [x for r in per_participant_reports for x in r["lead_time_caregiver_sec"]]

    def _stats(arr: list[float]) -> dict | None:
        if not arr:
            return None
        a = np.array(arr, dtype=np.float64)
        return {
            "count": int(a.size),
            "min_sec": round(float(np.min(a)), 1),
            "median_sec": round(float(np.median(a)), 1),
            "max_sec": round(float(np.max(a)), 1),
        }

    return {
        "assumptions": {
            "cancel_window_sec": CANCEL_WINDOW_SEC,
            "rearm_cooldown_sec": REARM_COOLDOWN_SEC,
            "assumed_relay_delay_sec": ASSUMED_RELAY_DELAY_SEC,
            "wearer_cancellation_absent_from_dataset": "Simulated caregiver escalations assume uncancelled local warnings unless cancelled.",
        },
        "unit_hours": unit_hours,
        "monitored_hours": round(total_hours, 2),
        "observed_nights": total_nights,
        "total_annotated_episodes": total_ann,
        "eligible_episodes": total_elig,
        "episodes_missed_during_abstention": missed_abs,
        "episodes_warned_local": warned_local,
        "episode_sensitivity_local": round(warned_local / total_elig, 4) if total_elig > 0 else None,
        "episodes_warned_caregiver_before_onset": warned_cg,
        "episode_sensitivity_caregiver": round(warned_cg / total_elig, 4) if total_elig > 0 else None,
        "episodes_late_caregiver_escalation": late_cg,
        "false_local_warnings": false_local,
        "false_local_warnings_per_unit_hours": round(false_local / max(1e-6, total_hours / unit_hours), 3) if total_hours > 0 else None,
        "false_caregiver_escalations": false_cg,
        "false_caregiver_escalations_per_unit_hours": round(false_cg / max(1e-6, total_hours / unit_hours), 3) if total_hours > 0 else None,
        "lead_time_local_sec": _stats(all_lt_local),
        "lead_time_caregiver_sec": _stats(all_lt_cg),
        "per_participant": [
            {k: v for k, v in r.items() if k != "local_warnings_log"}
            for r in per_participant_reports
        ],
    }
