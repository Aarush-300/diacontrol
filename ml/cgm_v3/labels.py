"""Independent reference episode extraction, exposure accounting, and labeling for CGM v3."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import numpy as np

from ml.cgm_v3.sources import CgmStream

HYPO_THRESHOLD_MMOL_L = 3.9
MAX_ONSET_GAP_SEC = 1200  # 20 minutes
MAX_BASELINE_AGE_SEC = 900  # 15 minutes
HORIZON_SEC = 1800  # 30 minutes
MAX_FOLLOWUP_GAP_SEC = 1200  # < 20 minutes


@dataclass
class ReferenceEpisode:
    condition: str
    participant_id: str
    source: str
    event_id: int
    onset_ts: int
    onset_iso: str
    preceding_non_low_ts: int
    preceding_non_low_bg: float
    onset_bg: float
    onset_gap_sec: int
    onset_uncertain: bool
    recovery_ts: int | None
    end_low_ts: int
    n_low_readings: int
    duration_low_sec: int
    sustained_low_15m: bool
    scope: str  # "overnight" (22:00 <= hh < 07:00) or "daytime"
    device_info: str
    session_id: int
    split: str = ""
    opportunities_15m: int = 0
    opportunities_5m: int = 0
    opportunities_receipt: int = 0
    first_warning_ts: int | None = None
    first_warning_lead_sec: float | None = None
    first_caregiver_receipt_ts: int | None = None
    warning_in_uncertain_interval: bool = False
    miss_reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def _format_naive_iso(epoch_sec: int) -> str:
    return datetime.fromtimestamp(int(epoch_sec), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def is_overnight_epoch(ts_sec: np.ndarray | int) -> np.ndarray | bool:
    """22:00 inclusive through 07:00 exclusive in verified source-local wall time."""
    sec_of_day = np.mod(ts_sec, 86400)
    hour = sec_of_day // 3600
    return (hour >= 22) | (hour < 7)


def extract_reference_episodes(
    stream: CgmStream,
    threshold_mmol_l: float = HYPO_THRESHOLD_MMOL_L,
    max_onset_gap_sec: int = MAX_ONSET_GAP_SEC,
) -> list[ReferenceEpisode]:
    """Build reference episodes directly from observed CGM before joining candidate decisions.

    Preserves every observed transition >= threshold to < threshold within max_onset_gap_sec
    (matching the legacy 4,982 transitions 1-to-1 for exact reconciliation).
    Also records secondary metadata such as sustained_low_15m and uncertain crossing bounds.
    """
    t = stream.meas_ts_sec
    v = stream.bg_mmol_l
    sess = stream.session_id
    n = len(t)
    if n < 2:
        return []

    is_low = v < threshold_mmol_l
    episodes: list[ReferenceEpisode] = []
    ev_id = 0
    for i in range(1, n):
        dt = int(t[i] - t[i - 1])
        if is_low[i] and (not is_low[i - 1]) and dt <= max_onset_gap_sec:
            ev_id += 1
            onset_ts = int(t[i])
            prec_ts = int(t[i - 1])
            # Look forward strictly for reference metadata (NEVER used in decision features!)
            j = i
            while j + 1 < n and is_low[j + 1] and (int(t[j + 1] - t[j]) <= max_onset_gap_sec):
                j += 1
            end_low_ts = int(t[j])
            recovery_ts = int(t[j + 1]) if (j + 1 < n and not is_low[j + 1]) else None
            dur_sec = end_low_ts - onset_ts
            n_low = j - i + 1
            # Sustained >= 15 min: duration >= 900s (or >= 2 readings on 15-min Libre spanning >= 900s)
            sustained = dur_sec >= 900
            scope = "overnight" if bool(is_overnight_epoch(onset_ts)) else "daytime"
            episodes.append(
                ReferenceEpisode(
                    condition="glucose",
                    participant_id=stream.pid,
                    source=stream.source,
                    event_id=ev_id,
                    onset_ts=onset_ts,
                    onset_iso=_format_naive_iso(onset_ts),
                    preceding_non_low_ts=prec_ts,
                    preceding_non_low_bg=round(float(v[i - 1]), 3),
                    onset_bg=round(float(v[i]), 3),
                    onset_gap_sec=dt,
                    onset_uncertain=dt > 300,
                    recovery_ts=recovery_ts,
                    end_low_ts=end_low_ts,
                    n_low_readings=int(n_low),
                    duration_low_sec=int(dur_sec),
                    sustained_low_15m=bool(sustained),
                    scope=scope,
                    device_info=stream.device_info,
                    session_id=int(sess[i]),
                )
            )
    return episodes


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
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


def compute_reference_coverage(
    meas_ts_sec: np.ndarray,
    max_gap_sec: int = MAX_ONSET_GAP_SEC,
    overnight_only: bool = False,
) -> dict:
    """Compute usable reference intervals independent of scores and positive labels."""
    if len(meas_ts_sec) == 0:
        return {
            "intervals": [],
            "monitored_hours": 0.0,
            "scheduled_span_hours": 0.0,
            "coverage_gap_hours": 0.0,
            "reference_unknown_hours": 0.0,
        }
    t0, t1 = int(meas_ts_sec[0]), int(meas_ts_sec[-1])
    raw_intervals: list[tuple[int, int]] = []
    # Each observed reading anchors up to 900s trailing coverage if preceded by a reading <= max_gap_sec
    for i in range(1, len(meas_ts_sec)):
        dt = int(meas_ts_sec[i] - meas_ts_sec[i - 1])
        if 0 < dt <= max_gap_sec:
            raw_intervals.append((int(meas_ts_sec[i - 1]), int(meas_ts_sec[i])))
    merged = merge_intervals(raw_intervals)

    if overnight_only:
        ov_intervals: list[tuple[int, int]] = []
        for s, e in merged:
            # Slice interval into local day segments and keep [22:00, 24:00) U [00:00, 07:00)
            day = s // 86400
            end_day = e // 86400
            for d in range(day, end_day + 1):
                ds = d * 86400
                for ws, we in ((ds, ds + 7 * 3600), (ds + 22 * 3600, ds + 86400)):
                    os_ = max(s, ws)
                    oe_ = min(e, we)
                    if oe_ > os_:
                        ov_intervals.append((os_, oe_))
        merged = merge_intervals(ov_intervals)
        # Scheduled overnight hours in span [t0, t1]
        sched_sec = 0
        for d in range(t0 // 86400, t1 // 86400 + 1):
            ds = d * 86400
            for ws, we in ((ds, ds + 7 * 3600), (ds + 22 * 3600, ds + 86400)):
                os_ = max(t0, ws)
                oe_ = min(t1, we)
                if oe_ > os_:
                    sched_sec += oe_ - os_
    else:
        sched_sec = max(0, t1 - t0)

    monitored_sec = sum(e - s for s, e in merged)
    gap_sec = max(0, sched_sec - monitored_sec)
    return {
        "intervals": merged,
        "monitored_hours": round(monitored_sec / 3600.0, 3),
        "scheduled_span_hours": round(sched_sec / 3600.0, 3),
        "coverage_gap_hours": round(gap_sec / 3600.0, 3),
        "reference_unknown_hours": round(gap_sec / 3600.0, 3),
    }


def is_horizon_covered(
    decision_ts: np.ndarray,
    meas_ts_sec: np.ndarray,
    horizon_sec: int = HORIZON_SEC,
    max_gap_sec: int = MAX_FOLLOWUP_GAP_SEC,
) -> np.ndarray:
    """Check whether observed reference readings cover (t, t + horizon_sec] with gaps < max_gap_sec."""
    if len(meas_ts_sec) == 0:
        return np.zeros(len(decision_ts), dtype=bool)
    ok = np.ones(len(decision_ts), dtype=bool)
    for off in (900, horizon_sec):
        edge = decision_ts + int(off)
        idx = np.searchsorted(meas_ts_sec, edge, side="right") - 1
        valid = idx >= 0
        dt = np.full(len(decision_ts), max_gap_sec + 1, dtype=np.int64)
        dt[valid] = edge[valid] - meas_ts_sec[idx[valid]]
        ok &= dt < max_gap_sec
    return ok


def label_decision_times(
    decision_ts: np.ndarray,
    stream: CgmStream,
    episodes: list[ReferenceEpisode],
    horizon_sec: int = HORIZON_SEC,
    max_baseline_age_sec: int = MAX_BASELINE_AGE_SEC,
    max_gap_sec: int = MAX_FOLLOWUP_GAP_SEC,
    threshold_mmol_l: float = HYPO_THRESHOLD_MMOL_L,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Attach independent reference labels to an already-generated decision timeline.

    Never deletes rows from decision_ts. Returns:
      - y: int8 in {1 (positive), 0 (negative), -1 (unknown / ongoing low / missing ref)}
      - reason: object array of label reasons
      - ref_covered_horizon: bool array (true when warning at t is adjudicable against ref)
    """
    n = len(decision_ts)
    y = np.full(n, -1, dtype=np.int8)
    reason = np.full(n, "UNKNOWN", dtype=object)

    if len(stream.meas_ts_sec) == 0 or n == 0:
        return y, reason, np.zeros(n, dtype=bool)

    m_ts = stream.meas_ts_sec
    m_bg = stream.bg_mmol_l

    # Reference baseline at decision time t (latest true measurement <= t within max_baseline_age_sec)
    b_idx = np.searchsorted(m_ts, decision_ts, side="right") - 1
    has_base = b_idx >= 0
    base_age = np.full(n, max_baseline_age_sec + 1, dtype=np.int64)
    base_bg = np.full(n, np.nan, dtype=np.float64)
    base_age[has_base] = decision_ts[has_base] - m_ts[b_idx[has_base]]
    base_bg[has_base] = m_bg[b_idx[has_base]]
    base_ok = has_base & (base_age <= max_baseline_age_sec)
    ongoing_low = base_ok & (base_bg < threshold_mmol_l)
    non_low_base = base_ok & (base_bg >= threshold_mmol_l)

    ref_cov = is_horizon_covered(decision_ts, m_ts, horizon_sec=horizon_sec, max_gap_sec=max_gap_sec)

    # Check if any reference episode onset lies in (t, t + horizon_sec]
    ev_onsets = np.array([ep.onset_ts for ep in episodes], dtype=np.int64)
    has_pos = np.zeros(n, dtype=bool)
    if len(ev_onsets) > 0:
        next_idx = np.searchsorted(ev_onsets, decision_ts, side="right")
        valid_ev = next_idx < len(ev_onsets)
        vi = np.flatnonzero(valid_ev)
        has_pos[vi] = ev_onsets[next_idx[vi]] <= (decision_ts[vi] + horizon_sec)

    # Strict outcome classification without dropping decisions
    y[~base_ok] = -1
    reason[~base_ok] = "MISSING_BASELINE"

    y[ongoing_low] = -1
    reason[ongoing_low] = "ONGOING_LOW"

    # Non-low baseline with observed onset inside horizon is positive even if tail gap occurs after onset
    pos_mask = non_low_base & has_pos
    y[pos_mask] = 1
    reason[pos_mask] = "POSITIVE"

    neg_mask = non_low_base & (~has_pos) & ref_cov
    y[neg_mask] = 0
    reason[neg_mask] = "NEGATIVE"

    inc_mask = non_low_base & (~has_pos) & (~ref_cov)
    y[inc_mask] = -1
    reason[inc_mask] = "INCOMPLETE_FOLLOWUP"

    return y, reason, ref_cov


def audit_input_opportunities(
    stream: CgmStream,
    episodes: list[ReferenceEpisode],
    decision_ts: np.ndarray,
    receipt_max_age_sec: int = MAX_BASELINE_AGE_SEC,
    horizon_sec: int = HORIZON_SEC,
    min_lead_sec: int = 1,
    threshold_mmol_l: float = HYPO_THRESHOLD_MMOL_L,
) -> dict:
    """Count episodes having >=1 decision in [onset - horizon, onset - min_lead] with fresh non-low received bg."""
    r_ts = stream.receipt_ts_sec
    order = np.argsort(r_ts, kind="mergesort")
    r_sorted = r_ts[order]
    m_sorted = stream.meas_ts_sec[order]
    v_sorted = stream.bg_mmol_l[order]

    # Map each decision time to the best measurement available by receipt_ts <= t
    avail_idx = np.searchsorted(r_sorted, decision_ts, side="right") - 1
    has_avail = avail_idx >= 0
    best_meas = np.full(len(decision_ts), -1, dtype=np.int64)
    best_bg = np.full(len(decision_ts), np.nan, dtype=np.float64)
    # Handle possible out-of-order burst arrivals: keep max meas_ts_sec among received <= t
    if np.all(np.diff(m_sorted) >= 0):
        best_meas[has_avail] = m_sorted[avail_idx[has_avail]]
        best_bg[has_avail] = v_sorted[avail_idx[has_avail]]
    else:
        # Running argmax of meas_ts_sec in receipt order (strictly causal!)
        running_idx = np.empty(len(m_sorted), dtype=np.int64)
        cur_best = 0
        for i in range(len(m_sorted)):
            if m_sorted[i] >= m_sorted[cur_best]:
                cur_best = i
            running_idx[i] = cur_best
        best_meas[has_avail] = m_sorted[running_idx[avail_idx[has_avail]]]
        best_bg[has_avail] = v_sorted[running_idx[avail_idx[has_avail]]]

    dec_ok = has_avail & ((decision_ts - best_meas) <= receipt_max_age_sec) & (best_bg >= threshold_mmol_l)
    valid_dec_ts = decision_ts[dec_ok]

    hit_ids: set[int] = set()
    for ep in episodes:
        lo = ep.onset_ts - horizon_sec
        hi = ep.onset_ts - min_lead_sec
        pos = np.searchsorted(valid_dec_ts, lo, side="left")
        if pos < len(valid_dec_ts) and valid_dec_ts[pos] <= hi:
            hit_ids.add(ep.event_id)
    return {
        "total_episodes": len(episodes),
        "episodes_with_opportunity": len(hit_ids),
        "hit_event_ids": hit_ids,
    }
