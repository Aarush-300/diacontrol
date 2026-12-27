"""Chronological episode replay, firmware-matched FSM simulation, and one-to-one matching (v2 + v3)."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Iterable

import numpy as np


CANCEL_WINDOW_SEC = 30
REARM_COOLDOWN_SEC = 60
ASSUMED_RELAY_DELAY_SEC = 15  # 30s cancel + 15s BLE/HTTPS relay -> 45s to caregiver arrival
MAX_PENDING_SLOTS = 32

COND_SEIZURE = 1
COND_HYPO = 2
COND_DUAL_MERGED = 4

CLK_TRUSTED = 1
CLK_DELAYED_RELAY = 2
CLK_TIME_UNCERTAIN = 4
CLK_QUEUE_DEGRADED = 8
CLK_LATE_WEARER_CANCEL = 16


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


# ---------------------------------------------------------------------------
# v3 Firmware-Matched Incident Controller Simulation (mirrors incident_fsm.cpp)
# ---------------------------------------------------------------------------

@dataclass
class SimulatedIncident:
    incident_seq: int
    episode_id: int
    onset_ts: int
    deadline_ts: int
    condition_flags: int
    clock_delay_flags: int
    seizure_trigger_ts: int | None
    hypo_trigger_ts: int | None
    seizure_offset_sec: int
    hypo_offset_sec: int
    seizure_score_q15: int
    hypo_score_q15: int
    state: str  # WARNING_ACTIVE, CANCELLED_LOCAL, ESCALATED_PENDING_PHONE, PHONE_RECEIPT_CONFIRMED, INTERRUPTED_TIME_UNCERTAIN
    cancelled_ts: int | None = None
    escalated_ts: int | None = None
    caregiver_receipt_ts: int | None = None
    caregiver_ack_ts: int | None = None
    phone_receipt_ts: int | None = None
    conditions_log: list[tuple[int, int]] = field(default_factory=list)


def simulate_incident_controller(
    triggers: list[tuple[int, int, int, bool]],
    button_edges: list[tuple[int, bool]] | None = None,
    reboots: list[tuple[int, bool]] | None = None,
    phone_receipts: list[tuple[int, int]] | None = None,
    relay_delay_sec: int = ASSUMED_RELAY_DELAY_SEC,
    cancel_window_sec: int = CANCEL_WINDOW_SEC,
    rearm_cooldown_sec: int = REARM_COOLDOWN_SEC,
    max_pending_slots: int = MAX_PENDING_SLOTS,
    end_ts: int | None = None,
) -> tuple[list[SimulatedIncident], list[SimulatedIncident]]:
    """Exact Python mirror of firmware/src/incident_fsm.cpp.

    Inputs:
      - triggers: list of (ts_sec, single_condition_flag, score_q15, clock_trusted)
      - button_edges: optional list of (ts_sec, is_pressed_now)
      - reboots: optional list of (ts_sec, clock_trusted)
      - phone_receipts: optional list of (ts_sec, incident_seq)
    Returns (all_incidents, remaining_pending_queue).
    """
    timeline: list[tuple[int, int, tuple]] = []
    # Event ordering priority at same timestamp: phone_receipt(0), button(1), reboot(2), trigger(3)
    if phone_receipts:
        for t, seq_id in phone_receipts:
            timeline.append((int(t), 0, ("receipt", int(seq_id))))
    if button_edges:
        for t, pressed in button_edges:
            timeline.append((int(t), 1, ("button", bool(pressed))))
    if reboots:
        for t, trusted in reboots:
            timeline.append((int(t), 2, ("reboot", bool(trusted))))
    for t, flag, q15, trusted in triggers:
        timeline.append((int(t), 3, ("trigger", int(flag), int(q15), bool(trusted))))
    timeline.sort(key=lambda x: (x[0], x[1]))

    incidents: list[SimulatedIncident] = []
    pending: list[SimulatedIncident] = []
    active: SimulatedIncident | None = None
    seq_counter = 0
    ep_counter = 0
    last_cancel_ts: int | None = None
    prev_btn_pressed = False
    queue_degraded = False

    def _escalate_active(now_ts: int, trusted: bool) -> None:
        nonlocal active, queue_degraded
        if active is None:
            return
        active.state = "ESCALATED_PENDING_PHONE"
        active.escalated_ts = int(active.deadline_ts)
        active.caregiver_receipt_ts = int(active.escalated_ts + relay_delay_sec)
        if trusted and active.onset_ts == 0 and now_ts >= cancel_window_sec:
            active.onset_ts = int(now_ts - cancel_window_sec)
            active.clock_delay_flags |= CLK_TRUSTED
        if len(pending) < max_pending_slots:
            pending.append(active)
        else:
            queue_degraded = True
            active.clock_delay_flags |= CLK_QUEUE_DEGRADED
        active = None

    def _advance_deadline(now_ts: int, trusted: bool) -> None:
        if active is not None and active.state == "WARNING_ACTIVE" and now_ts >= active.deadline_ts:
            _escalate_active(now_ts, trusted)

    for ev_ts, _, payload in timeline:
        kind = payload[0]
        if kind == "receipt":
            target_seq = payload[1]
            _advance_deadline(ev_ts, True)
            if pending and pending[0].incident_seq == target_seq:
                rec = pending.pop(0)
                rec.state = "PHONE_RECEIPT_CONFIRMED"
                rec.phone_receipt_ts = ev_ts
                if len(pending) < max_pending_slots:
                    queue_degraded = False
        elif kind == "button":
            pressed = payload[1]
            is_new_edge = pressed and (not prev_btn_pressed)
            prev_btn_pressed = pressed
            if not is_new_edge:
                continue
            if active is not None and active.state == "WARNING_ACTIVE":
                if active.onset_ts <= ev_ts < active.deadline_ts:
                    active.state = "CANCELLED_LOCAL"
                    active.cancelled_ts = ev_ts
                    last_cancel_ts = ev_ts
                    active = None
                else:
                    _escalate_active(ev_ts, True)
                    if pending:
                        pending[0].clock_delay_flags |= CLK_LATE_WEARER_CANCEL
            elif pending:
                pending[0].clock_delay_flags |= CLK_LATE_WEARER_CANCEL
        elif kind == "reboot":
            trusted = payload[1]
            prev_btn_pressed = False
            if active is not None and active.state == "WARNING_ACTIVE":
                can_measure = trusted and active.onset_ts > 0 and ev_ts >= active.onset_ts
                if can_measure and (ev_ts - active.onset_ts) < cancel_window_sec:
                    # Keep remaining wall deadline intact
                    continue
                active.state = "INTERRUPTED_TIME_UNCERTAIN"
                active.clock_delay_flags |= CLK_TIME_UNCERTAIN | CLK_DELAYED_RELAY
                if len(pending) < max_pending_slots:
                    pending.append(active)
                else:
                    queue_degraded = True
                    active.clock_delay_flags |= CLK_QUEUE_DEGRADED
                active = None
        elif kind == "trigger":
            flag, q15, trusted = payload[1], payload[2], payload[3]
            _advance_deadline(ev_ts, trusted)
            if active is not None and active.state == "WARNING_ACTIVE":
                # Repeated score for same condition never extends deadline.
                # Second condition joins active incident with separate offset.
                if (active.condition_flags & flag) == 0:
                    active.condition_flags |= flag | COND_DUAL_MERGED
                    delta_sec = int(ev_ts - active.onset_ts)
                    if flag == COND_SEIZURE:
                        active.seizure_trigger_ts = ev_ts
                        active.seizure_offset_sec = delta_sec
                        active.seizure_score_q15 = q15
                    else:
                        active.hypo_trigger_ts = ev_ts
                        active.hypo_offset_sec = delta_sec
                        active.hypo_score_q15 = q15
                    active.conditions_log.append((ev_ts, flag))
                continue
            # 60s rearm cooldown ONLY after a local cancel
            if last_cancel_ts is not None and (ev_ts - last_cancel_ts) < rearm_cooldown_sec:
                continue
            seq_counter += 1
            ep_counter += 1
            c_flags = CLK_TRUSTED if trusted else 0
            if queue_degraded:
                c_flags |= CLK_QUEUE_DEGRADED
            rec = SimulatedIncident(
                incident_seq=seq_counter,
                episode_id=ep_counter,
                onset_ts=ev_ts,
                deadline_ts=ev_ts + cancel_window_sec,
                condition_flags=flag,
                clock_delay_flags=c_flags,
                seizure_trigger_ts=ev_ts if flag == COND_SEIZURE else None,
                hypo_trigger_ts=ev_ts if flag == COND_HYPO else None,
                seizure_offset_sec=0,
                hypo_offset_sec=0,
                seizure_score_q15=q15 if flag == COND_SEIZURE else 0,
                hypo_score_q15=q15 if flag == COND_HYPO else 0,
                state="WARNING_ACTIVE",
                conditions_log=[(ev_ts, flag)],
            )
            incidents.append(rec)
            active = rec

    if active is not None and active.state == "WARNING_ACTIVE":
        if end_ts is None or end_ts >= active.deadline_ts:
            _escalate_active(int(active.deadline_ts if end_ts is None else end_ts), True)
    return incidents, pending


# ---------------------------------------------------------------------------
# v3 Alert Policy Engine (Change 4: immediate, confirm on new reading, hysteresis)
# ---------------------------------------------------------------------------

def apply_alert_policy(
    decision_ts: np.ndarray,
    scores: np.ndarray,
    latest_meas_ts: np.ndarray,
    policy: dict,
    is_fresh: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Generate binary trigger decisions strictly from scores & received measurement IDs.

    Supported policy["kind"]:
      - "no_warning": never fires
      - "single_threshold": fires when score >= float32(threshold)
      - "confirm_new_reading": immediate trigger at th_hi OR 2 consecutive evaluations
        >= th_lo backed by DISTINCT latest_meas_ts readings (same sample cannot confirm)
      - "hysteresis_cooldown": confirm/single trigger + reset after score < th_reset
        + optional suppress_sec repeat suppression + optional th_bypass sharp-rise bypass.

    Never reads reference labels or event IDs.
    Returns (trigger_mask, diagnostics_dict).
    """
    n = len(decision_ts)
    fired = np.zeros(n, dtype=bool)
    suppressed_opportunities = 0
    confirm_pending_count = 0
    bypass_count = 0
    kind = policy.get("kind", "single_threshold")
    if n == 0 or kind == "no_warning":
        return fired, {
            "suppressed_opportunities": 0,
            "confirm_pending_count": 0,
            "bypass_count": 0,
            "issued_mask": np.zeros(n, dtype=bool),
        }

    # Runtime float32 comparison precision matching firmware
    s32 = np.asarray(scores, dtype=np.float32)
    issued = np.isfinite(s32)
    if is_fresh is not None:
        issued &= np.asarray(is_fresh, dtype=bool)

    th_hi = np.float32(round(float(policy.get("threshold", 1.01)), 6))
    th_lo = np.float32(round(float(policy.get("th_lo", th_hi)), 6))
    th_reset = np.float32(round(float(policy.get("th_reset", th_lo)), 6))
    th_bypass = np.float32(round(float(policy.get("th_bypass", 1.01)), 6))
    suppress_sec = int(policy.get("suppress_sec", 0))
    require_confirm = kind in ("confirm_new_reading", "hysteresis_cooldown") and bool(
        policy.get("require_confirm", kind == "confirm_new_reading")
    )

    if kind == "single_threshold":
        fired = issued & (s32 >= th_hi)
        return fired, {
            "suppressed_opportunities": 0,
            "confirm_pending_count": 0,
            "bypass_count": 0,
            "issued_mask": issued,
        }

    armed = True
    last_fire_ts: int | None = None
    prev_mod_meas_ts: int = -1
    in_mod = False

    for i in range(n):
        if not issued[i]:
            in_mod = False
            prev_mod_meas_ts = -1
            continue
        sc = s32[i]
        t = int(decision_ts[i])
        mts = int(latest_meas_ts[i])

        if kind == "hysteresis_cooldown" and (not armed) and sc < th_reset:
            armed = True

        want_fire = False
        if sc >= th_hi:
            want_fire = True
            in_mod = False
            prev_mod_meas_ts = -1
        elif require_confirm and sc >= th_lo:
            if in_mod and mts != prev_mod_meas_ts and mts >= 0:
                want_fire = True
                in_mod = False
                prev_mod_meas_ts = -1
            else:
                if not in_mod:
                    confirm_pending_count += 1
                in_mod = True
                prev_mod_meas_ts = mts
        else:
            in_mod = False
            prev_mod_meas_ts = -1

        if not want_fire:
            continue

        if kind == "hysteresis_cooldown":
            in_suppress = last_fire_ts is not None and (t - last_fire_ts) < suppress_sec
            if (not armed) or in_suppress:
                if sc >= th_bypass:
                    bypass_count += 1
                else:
                    suppressed_opportunities += 1
                    continue
            armed = False
            last_fire_ts = t
        fired[i] = True

    return fired, {
        "suppressed_opportunities": int(suppressed_opportunities),
        "confirm_pending_count": int(confirm_pending_count),
        "bypass_count": int(bypass_count),
        "issued_mask": issued,
    }


def _interval_covers(merged_intervals: list[tuple[int, int]], start: int, end: int) -> bool:
    """Return True if [start, end] is covered by merged reference intervals (or intersects up to end)."""
    if not merged_intervals or end <= start:
        return False
    # Binary search on interval start
    lo, hi = 0, len(merged_intervals)
    while lo < hi:
        mid = (lo + hi) // 2
        if merged_intervals[mid][0] <= start:
            lo = mid + 1
        else:
            hi = mid
    idx = lo - 1
    if idx < 0:
        return False
    return merged_intervals[idx][1] >= end


def replay_and_match_v3(
    participant_id: str,
    decision_ts: np.ndarray,
    scores: np.ndarray,
    latest_meas_ts: np.ndarray,
    policy: dict,
    reference_episodes: list[dict],
    reference_intervals: list[tuple[int, int]],
    condition_flag: int = COND_HYPO,
    legal_lead_min_sec: int = 1,
    legal_lead_max_sec: int = 1800,
    unit_hours: float = 24.0,
    scope: str = "all",  # "all" or "overnight"
    is_fresh: np.ndarray | None = None,
    observed_cancel_ts: set[int] | None = None,
    relay_delay_sec: int = ASSUMED_RELAY_DELAY_SEC,
    cancel_window_sec: int = CANCEL_WINDOW_SEC,
    rearm_cooldown_sec: int = REARM_COOLDOWN_SEC,
    monitored_hours_override: float | None = None,
) -> dict:
    """Score-only firmware-matched replay followed by chronological one-to-one onset matching.

    Never reads event IDs during incident generation.
    Prevents a single warning from receiving credit for two same-condition episodes.
    """
    order = np.argsort(decision_ts, kind="mergesort")
    dts = decision_ts[order]
    sc = scores[order]
    mts = latest_meas_ts[order]
    fr = is_fresh[order] if is_fresh is not None else None

    if scope == "overnight" and len(dts) > 0:
        sec_day = np.mod(dts, 86400)
        hr = sec_day // 3600
        in_scope = (hr >= 22) | (hr < 7)
        # Keep non-overnight decisions out of overnight alarm issuance
        sc_eff = np.where(in_scope, sc, np.nan)
    else:
        sc_eff = sc

    fired_mask, pol_diag = apply_alert_policy(dts, sc_eff, mts, policy, is_fresh=fr)
    fired_idx = np.flatnonzero(fired_mask)
    triggers = [
        (int(dts[i]), int(condition_flag), int(np.clip(float(sc_eff[i]), 0.0, 1.0) * 32767.0), True)
        for i in fired_idx
    ]
    btn_edges: list[tuple[int, bool]] | None = None
    if observed_cancel_ts:
        btn_edges = []
        for ct in sorted(observed_cancel_ts):
            btn_edges.append((int(ct), True))
            btn_edges.append((int(ct) + 1, False))

    incidents, _ = simulate_incident_controller(
        triggers=triggers,
        button_edges=btn_edges,
        relay_delay_sec=relay_delay_sec,
        cancel_window_sec=cancel_window_sec,
        rearm_cooldown_sec=rearm_cooldown_sec,
    )

    # Prepare sorted reference episodes (all & in-scope)
    all_eps = sorted(reference_episodes, key=lambda e: int(e["onset_ts"]))
    in_scope_eps = [e for e in all_eps if (scope == "all" or e.get("scope") == scope)]
    in_scope_ids = {int(e["event_id"]) for e in in_scope_eps}

    merged_ref = merge_intervals(reference_intervals)
    if monitored_hours_override is not None:
        monitored_hours = float(monitored_hours_override)
    else:
        monitored_hours = sum(e - s for s, e in merged_ref) / 3600.0

    matched_ep_ids: set[int] = set()
    matched_cg_ep_ids: set[int] = set()
    late_cg_ep_ids: set[int] = set()
    first_warn_by_ep: dict[int, int] = {}
    first_cg_by_ep: dict[int, int] = {}
    warn_in_uncertain_ep: set[int] = set()

    lead_local_sec: list[float] = []
    lead_cg_sec: list[float] = []
    false_local = 0
    duplicate_local = 0
    unadjudicated_local = 0
    out_of_scope_hits = 0
    false_caregiver = 0
    cancelled_local_count = 0
    caregiver_alerts_total = 0
    time_in_warning_sec = 0

    for inc in incidents:
        wt = int(inc.hypo_trigger_ts if (condition_flag == COND_HYPO and inc.hypo_trigger_ts is not None) else (
            inc.seizure_trigger_ts if (condition_flag == COND_SEIZURE and inc.seizure_trigger_ts is not None) else inc.onset_ts
        ))
        if inc.state == "CANCELLED_LOCAL" and inc.cancelled_ts is not None:
            cancelled_local_count += 1
            time_in_warning_sec += max(0, int(inc.cancelled_ts - inc.onset_ts))
        else:
            time_in_warning_sec += cancel_window_sec
            caregiver_alerts_total += 1

        lo = wt + int(legal_lead_min_sec)
        hi = wt + int(legal_lead_max_sec)

        # Find earliest UNMATCHED onset in [lo, hi] (one-to-one strict rule!)
        earliest_unmatched = None
        has_already_matched = False
        for ep in all_eps:
            on_ts = int(ep["onset_ts"])
            if on_ts < lo:
                continue
            if on_ts > hi:
                break
            eid = int(ep["event_id"])
            if eid in matched_ep_ids:
                has_already_matched = True
            elif earliest_unmatched is None:
                earliest_unmatched = ep

        if earliest_unmatched is not None:
            eid = int(earliest_unmatched["event_id"])
            on_ts = int(earliest_unmatched["onset_ts"])
            matched_ep_ids.add(eid)
            first_warn_by_ep[eid] = wt
            lead = float(on_ts - wt)
            if eid in in_scope_ids:
                lead_local_sec.append(lead)
                prec_ts = earliest_unmatched.get("preceding_non_low_ts")
                if prec_ts is not None and wt >= int(prec_ts):
                    warn_in_uncertain_ep.add(eid)
            else:
                out_of_scope_hits += 1

            if inc.state != "CANCELLED_LOCAL" and inc.caregiver_receipt_ts is not None:
                if inc.caregiver_receipt_ts < on_ts:
                    matched_cg_ep_ids.add(eid)
                    first_cg_by_ep[eid] = int(inc.caregiver_receipt_ts)
                    if eid in in_scope_ids:
                        lead_cg_sec.append(float(on_ts - inc.caregiver_receipt_ts))
                else:
                    late_cg_ep_ids.add(eid)
        elif has_already_matched:
            duplicate_local += 1
        elif _interval_covers(merged_ref, wt, hi):
            false_local += 1
            if inc.state != "CANCELLED_LOCAL":
                false_caregiver += 1
        else:
            unadjudicated_local += 1

    in_scope_warned = matched_ep_ids & in_scope_ids
    in_scope_cg_warned = matched_cg_ep_ids & in_scope_ids
    in_scope_late_cg = late_cg_ep_ids & in_scope_ids
    eligible_ids = {int(e["event_id"]) for e in in_scope_eps if e.get("eligible", True)}
    eligible_warned = in_scope_warned & eligible_ids

    denom_units = max(1e-9, monitored_hours / unit_hours) if monitored_hours > 0 else 0.0
    return {
        "participant_id": participant_id,
        "scope": scope,
        "monitored_hours": round(monitored_hours, 3),
        "unit_hours": unit_hours,
        "total_incidents": len(incidents),
        "cancelled_local": cancelled_local_count,
        "caregiver_alerts_total": caregiver_alerts_total,
        "all_in_scope_episodes": len(in_scope_eps),
        "eligible_episodes": len(eligible_ids),
        "episodes_warned_local": len(in_scope_warned),
        "eligible_warned_local": len(eligible_warned),
        "episodes_missed_local": len(in_scope_eps) - len(in_scope_warned),
        "episodes_warned_caregiver_before_onset": len(in_scope_cg_warned),
        "episodes_late_caregiver": len(in_scope_late_cg),
        "out_of_scope_hits": out_of_scope_hits,
        "warnings_in_uncertain_interval": len(warn_in_uncertain_ep),
        "false_local_incidents": false_local,
        "duplicate_interruptions": duplicate_local,
        "false_plus_duplicate": false_local + duplicate_local,
        "unadjudicated_warnings": unadjudicated_local,
        "false_caregiver_alerts": false_caregiver,
        "false_per_unit": round(false_local / denom_units, 4) if denom_units > 0 else None,
        "false_per_unit_worst_case": round((false_local + unadjudicated_local) / denom_units, 4) if denom_units > 0 else None,
        "false_plus_dup_per_unit": round((false_local + duplicate_local) / denom_units, 4) if denom_units > 0 else None,
        "time_in_warning_sec": int(time_in_warning_sec),
        "lead_time_local_sec": lead_local_sec,
        "lead_time_caregiver_sec": lead_cg_sec,
        "first_warn_by_ep": first_warn_by_ep,
        "first_cg_by_ep": first_cg_by_ep,
        "policy_diagnostics": {k: v for k, v in pol_diag.items() if k != "issued_mask"},
    }


def aggregate_v3_replays(
    per_participant: list[dict],
    unit_hours: float = 24.0,
    min_early_sec: int = 300,
) -> dict:
    total_hours = sum(r["monitored_hours"] for r in per_participant)
    denom = max(1e-9, total_hours / unit_hours) if total_hours > 0 else 0.0
    all_ep = sum(r["all_in_scope_episodes"] for r in per_participant)
    elig_ep = sum(r["eligible_episodes"] for r in per_participant)
    warned = sum(r["episodes_warned_local"] for r in per_participant)
    elig_warned = sum(r["eligible_warned_local"] for r in per_participant)
    cg_warned = sum(r["episodes_warned_caregiver_before_onset"] for r in per_participant)
    cg_late = sum(r["episodes_late_caregiver"] for r in per_participant)
    false_loc = sum(r["false_local_incidents"] for r in per_participant)
    dups = sum(r["duplicate_interruptions"] for r in per_participant)
    unadj = sum(r["unadjudicated_warnings"] for r in per_participant)
    false_cg = sum(r["false_caregiver_alerts"] for r in per_participant)
    cancelled = sum(r["cancelled_local"] for r in per_participant)
    cg_total = sum(r["caregiver_alerts_total"] for r in per_participant)
    tiw = sum(r["time_in_warning_sec"] for r in per_participant)
    uncertain = sum(r["warnings_in_uncertain_interval"] for r in per_participant)
    suppressed = sum(r["policy_diagnostics"].get("suppressed_opportunities", 0) for r in per_participant)

    lt_loc = [x for r in per_participant for x in r["lead_time_local_sec"]]
    lt_cg = [x for r in per_participant for x in r["lead_time_caregiver_sec"]]
    per_person_rates = [r["false_per_unit"] for r in per_participant if r["false_per_unit"] is not None]

    def _lt_stats(vals: list[float]) -> dict | None:
        if not vals:
            return None
        a = np.asarray(vals, dtype=np.float64)
        return {
            "count": int(len(a)),
            "min_sec": round(float(np.min(a)), 1),
            "p10_sec": round(float(np.percentile(a, 10)), 1),
            "median_sec": round(float(np.median(a)), 1),
            "max_sec": round(float(np.max(a)), 1),
            "frac_ge_5min_early": round(float(np.mean(a >= min_early_sec)), 5),
        }

    return {
        "unit_hours": unit_hours,
        "monitored_hours": round(total_hours, 2),
        "participants": len(per_participant),
        "all_in_scope_episodes": all_ep,
        "eligible_episodes": elig_ep,
        "episodes_warned_local": warned,
        "episodes_missed_local": all_ep - warned,
        "all_episode_recall": round(warned / all_ep, 5) if all_ep > 0 else None,
        "eligible_only_recall": round(elig_warned / elig_ep, 5) if elig_ep > 0 else None,
        "episodes_warned_caregiver_before_onset": cg_warned,
        "caregiver_before_onset_rate": round(cg_warned / all_ep, 5) if all_ep > 0 else None,
        "episodes_late_caregiver": cg_late,
        "cancelled_local": cancelled,
        "caregiver_alerts_total": cg_total,
        "warnings_in_uncertain_interval": uncertain,
        "false_local_incidents": false_loc,
        "duplicate_interruptions": dups,
        "false_plus_duplicate": false_loc + dups,
        "unadjudicated_warnings": unadj,
        "false_caregiver_alerts": false_cg,
        "false_per_unit": round(false_loc / denom, 4) if denom > 0 else None,
        "false_per_unit_worst_case": round((false_loc + unadj) / denom, 4) if denom > 0 else None,
        "false_plus_dup_per_unit": round((false_loc + dups) / denom, 4) if denom > 0 else None,
        "false_caregiver_per_unit": round(false_cg / denom, 4) if denom > 0 else None,
        "worst_decile_false_per_unit": round(float(np.percentile(per_person_rates, 90)), 4) if per_person_rates else None,
        "time_in_warning_sec": int(tiw),
        "time_in_warning_pct": round(float(tiw / max(1.0, total_hours * 3600.0) * 100.0), 4),
        "suppressed_opportunities": int(suppressed),
        "lead_time_local": _lt_stats(lt_loc),
        "lead_time_caregiver": _lt_stats(lt_cg),
        "per_participant": [
            {
                k: v
                for k, v in r.items()
                if k not in ("lead_time_local_sec", "lead_time_caregiver_sec", "first_warn_by_ep", "first_cg_by_ep")
            }
            for r in per_participant
        ],
    }


# ---------------------------------------------------------------------------
# Legacy v2 Replay API (kept intact for backward compatibility & existing tests)
# ---------------------------------------------------------------------------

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
    """Replay threshold crossings chronologically using firmware warning/rearm semantics."""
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

            cancelled_by_wearer = wearer_cancels_false_alerts and (not is_true)
            if cancelled_by_wearer:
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
