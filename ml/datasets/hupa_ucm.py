"""Participant-aware causal parser v2 for HUPA-UCM Diabetes Dataset v1 (DOI: 10.17632/3hbcscwz44.1).

Attribution: HUPA-UCM Diabetes Dataset, Mendeley Data V1, CC BY 4.0.
Fixes in v2 (Step 1 & Step 4):
- Requires an observed CGM baseline in (t - 20 min, t] (missing baseline -> MISSING_BASELINE).
- Preserves ongoing-low exclusion (< 70 mg/dL in (t - 20 min, t] -> RECENT_LOW).
- Requires follow-up coverage for negative labels (last observed >= t + 20m and gaps <= 20m;
  otherwise INCOMPLETE_FOLLOWUP).
- Builds an observed CGM episode table before windowing with explicit recovery rules.
- Decouples HR minute validity from accelerometer/step validity and separates deployable
  9-feature HR+time inputs from offline Fitbit step comparators.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1].parent
RAW_BASE = ROOT / "data" / "raw" / "hupa_ucm" / "v1" / "HUPA-UCM Diabetes Dataset"

PARSER_VERSION = "hupa_ucm_v2"
FEATURE_SCHEMA_VERSION = 2

FEATURE_NAMES_HR_TIME = [
    "hr_mean_15m",
    "hr_std_15m",
    "hr_mean_30m",
    "hr_mean_60m",
    "hr_trend_30m",
    "hr_delta_15m_60m",
    "valid_hr_coverage_60m",
    "overnight_sin_hour",
    "overnight_cos_hour",
]
STEP_COMPARATOR_NAMES = ["steps_sum_15m", "steps_sum_30m", "steps_sum_60m"]

_DATE_RE = re.compile(r"(\d{4}-\d{2}-\d{2})")


@dataclass
class CgmEpisode:
    participant_id: str
    episode_id: int
    first_low_ts: int
    first_low_mg_dl: float
    preceding_non_low_ts: int | None
    preceding_non_low_mg_dl: float | None
    end_low_ts: int
    n_low_readings: int
    onset_uncertain: bool
    recovery_rule: str = "2_nonlow_or_30m_nonlow_or_45m_gap"


@dataclass
class HupaParticipantInventoryV2:
    participant_id: str
    raw_cgm_observed_count: int
    preprocessed_row_count: int
    sleep_record_count: int
    unique_cgm_episodes_all_day: int
    unique_cgm_episodes_overnight: int
    candidate_overnight_bins: int
    eligible_overnight_bins: int
    new_low_onset_bins: int
    excluded_missing_baseline: int
    excluded_recent_low: int
    excluded_incomplete_followup: int
    excluded_inadequate_coverage: int
    monitored_overnight_hours: float


def _parse_freestyle_dt(raw: str) -> datetime | None:
    s = raw.strip()
    if not s:
        return None
    for fmt in (
        "%Y/%m/%d %H:%M",
        "%Y-%m-%d %H:%M",
        "%d/%m/%y %H:%M",
        "%d/%m/%Y %H:%M",
        "%d-%m-%Y %H:%M",
        "%d-%m-%y %H:%M",
    ):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _parse_float(val: str | None) -> float | None:
    if val is None:
        return None
    s = val.strip().replace(",", ".")
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def compute_participant_fingerprint(participant_dir: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(participant_dir.rglob("*.csv")):
        st = p.stat()
        h.update(f"{p.relative_to(participant_dir)}:{st.st_size}:{int(st.st_mtime)}\n".encode("utf-8"))
    return h.hexdigest()[:16]


def load_observed_cgm(participant_dir: Path) -> list[tuple[datetime, float]]:
    """Load strictly observed FreeStyle Libre 2 glucose readings (mg/dL), sorted by timestamp."""
    fs_files = sorted((participant_dir / "free_style_sensor").glob("*.csv"))
    seen: dict[datetime, float] = {}
    for fp_path in fs_files:
        lines = fp_path.read_text(encoding="utf-8-sig", errors="ignore").splitlines()
        header_idx = None
        delim = ";"
        for idx, line in enumerate(lines[:10]):
            if "Tipo de registro" in line and ("glucosa" in line.lower()):
                header_idx = idx
                if "\t" in line:
                    delim = "\t"
                elif "," in line and ";" not in line:
                    delim = ","
                else:
                    delim = ";"
                break
        if header_idx is None:
            continue

        reader = csv.DictReader(lines[header_idx:], delimiter=delim)
        fields = reader.fieldnames or []
        dt_col = next((c for c in fields if c in ("Hora", "Sello de tiempo del dispositivo")), None)
        type_col = next((c for c in fields if "Tipo de registro" in c), None)
        hist_col = next((c for c in fields if "Hist" in c and "glucosa" in c.lower()), None)
        scan_col = next((c for c in fields if ("leída" in c.lower() or "escaneo" in c.lower()) and "glucosa" in c.lower()), None)
        if not dt_col or not type_col:
            continue

        for row in reader:
            dt = _parse_freestyle_dt(row.get(dt_col, ""))
            if dt is None:
                continue
            rec_type = (row.get(type_col) or "").strip()
            g = None
            if rec_type == "0" and hist_col:
                g = _parse_float(row.get(hist_col))
            elif rec_type == "1" and scan_col:
                g = _parse_float(row.get(scan_col))
            if g is not None and 20.0 <= g <= 600.0:
                seen[dt] = g

    return sorted(seen.items(), key=lambda kv: kv[0])


def load_fitbit_1min(participant_dir: Path) -> tuple[dict[datetime, float], dict[datetime, float], int]:
    """Load raw Fitbit heart rate (aggregated per 1-min floor, >=1 sample valid) and steps (1-min)."""
    fitbit_dir = participant_dir / "fitbit"
    hr_sums: dict[datetime, float] = {}
    hr_cnts: dict[datetime, int] = {}
    steps_1m: dict[datetime, float] = {}

    for fp_path in sorted(fitbit_dir.glob("*_heart_*.csv")):
        m = _DATE_RE.search(fp_path.name)
        if not m:
            continue
        y_i, mo_i, d_i = map(int, m.group(1).split("-"))
        base_day = datetime(y_i, mo_i, d_i)
        with fp_path.open(encoding="utf-8", errors="ignore") as fp:
            reader = csv.reader(fp)
            next(reader, None)
            for row in reader:
                if len(row) < 2:
                    continue
                tpart = row[0].strip()
                if len(tpart) < 5:
                    continue
                try:
                    hh, mm = int(tpart[0:2]), int(tpart[3:5])
                    hr = float(row[1])
                except ValueError:
                    continue
                if 30.0 <= hr <= 220.0:
                    minute_dt = base_day.replace(hour=hh, minute=mm)
                    hr_sums[minute_dt] = hr_sums.get(minute_dt, 0.0) + hr
                    hr_cnts[minute_dt] = hr_cnts.get(minute_dt, 0) + 1

    hr_1m = {k: hr_sums[k] / hr_cnts[k] for k in hr_sums}

    for fp_path in sorted(fitbit_dir.glob("*_steps_*.csv")):
        m = _DATE_RE.search(fp_path.name)
        if not m:
            continue
        y_i, mo_i, d_i = map(int, m.group(1).split("-"))
        base_day = datetime(y_i, mo_i, d_i)
        with fp_path.open(encoding="utf-8", errors="ignore") as fp:
            reader = csv.reader(fp)
            next(reader, None)
            for row in reader:
                if len(row) < 2:
                    continue
                tpart = row[0].strip()
                if len(tpart) < 5:
                    continue
                try:
                    hh, mm = int(tpart[0:2]), int(tpart[3:5])
                    val = float(row[1])
                except ValueError:
                    continue
                if val > 0.0:
                    minute_dt = base_day.replace(hour=hh, minute=mm)
                    steps_1m[minute_dt] = steps_1m.get(minute_dt, 0.0) + val

    sleep_count = len(list(fitbit_dir.glob("*_sleep_*.csv")))
    return hr_1m, steps_1m, sleep_count


def build_cgm_episodes(
    participant_id: str,
    cgm_readings: list[tuple[int, float]],
    threshold_mg_dl: float = 70.0,
    recovery_non_low_count: int = 2,
    recovery_span_sec: int = 1800,
    max_gap_within_episode_sec: int = 2700,
) -> list[CgmEpisode]:
    """Construct observed hypoglycemia episodes prior to windowing.

    Recovery rule: consecutive low readings (< threshold) stay in the same episode until
    either >=2 consecutive non-low readings (or non-low duration >= 30 min) occur,
    or an unmonitored gap > 45 min separates excursions.
    """
    episodes: list[CgmEpisode] = []
    in_episode = False
    cur_first_ts = 0
    cur_first_val = 0.0
    cur_end_ts = 0
    cur_prev_nonlow_ts: int | None = None
    cur_prev_nonlow_val: float | None = None
    cur_n_low = 0
    cur_uncertain = False

    last_nonlow_ts: int | None = None
    last_nonlow_val: float | None = None
    consec_nonlow_after_low = 0
    first_nonlow_after_low_ts: int | None = None

    for ts, val in sorted(cgm_readings, key=lambda x: x[0]):
        is_low = val < threshold_mg_dl
        if not in_episode:
            if is_low:
                in_episode = True
                cur_first_ts = ts
                cur_first_val = val
                cur_end_ts = ts
                cur_prev_nonlow_ts = last_nonlow_ts
                cur_prev_nonlow_val = last_nonlow_val
                cur_n_low = 1
                cur_uncertain = (last_nonlow_ts is None) or ((ts - last_nonlow_ts) > 1500)
                consec_nonlow_after_low = 0
                first_nonlow_after_low_ts = None
            else:
                last_nonlow_ts = ts
                last_nonlow_val = val
        else:
            if (ts - cur_end_ts) > max_gap_within_episode_sec and consec_nonlow_after_low == 0:
                # Close prior episode at gap; evaluate current point fresh
                episodes.append(
                    CgmEpisode(
                        participant_id=participant_id,
                        episode_id=len(episodes) + 1,
                        first_low_ts=cur_first_ts,
                        first_low_mg_dl=cur_first_val,
                        preceding_non_low_ts=cur_prev_nonlow_ts,
                        preceding_non_low_mg_dl=cur_prev_nonlow_val,
                        end_low_ts=cur_end_ts,
                        n_low_readings=cur_n_low,
                        onset_uncertain=cur_uncertain,
                    )
                )
                in_episode = False
                if is_low:
                    in_episode = True
                    cur_first_ts = ts
                    cur_first_val = val
                    cur_end_ts = ts
                    cur_prev_nonlow_ts = last_nonlow_ts
                    cur_prev_nonlow_val = last_nonlow_val
                    cur_n_low = 1
                    cur_uncertain = True
                    consec_nonlow_after_low = 0
                    first_nonlow_after_low_ts = None
                else:
                    last_nonlow_ts = ts
                    last_nonlow_val = val
                continue

            if is_low:
                cur_end_ts = ts
                cur_n_low += 1
                consec_nonlow_after_low = 0
                first_nonlow_after_low_ts = None
            else:
                consec_nonlow_after_low += 1
                if first_nonlow_after_low_ts is None:
                    first_nonlow_after_low_ts = ts
                last_nonlow_ts = ts
                last_nonlow_val = val
                if (
                    consec_nonlow_after_low >= recovery_non_low_count
                    or (ts - first_nonlow_after_low_ts) >= recovery_span_sec
                ):
                    episodes.append(
                        CgmEpisode(
                            participant_id=participant_id,
                            episode_id=len(episodes) + 1,
                            first_low_ts=cur_first_ts,
                            first_low_mg_dl=cur_first_val,
                            preceding_non_low_ts=cur_prev_nonlow_ts,
                            preceding_non_low_mg_dl=cur_prev_nonlow_val,
                            end_low_ts=cur_end_ts,
                            n_low_readings=cur_n_low,
                            onset_uncertain=cur_uncertain,
                        )
                    )
                    in_episode = False

    if in_episode:
        episodes.append(
            CgmEpisode(
                participant_id=participant_id,
                episode_id=len(episodes) + 1,
                first_low_ts=cur_first_ts,
                first_low_mg_dl=cur_first_val,
                preceding_non_low_ts=cur_prev_nonlow_ts,
                preceding_non_low_mg_dl=cur_prev_nonlow_val,
                end_low_ts=cur_end_ts,
                n_low_readings=cur_n_low,
                onset_uncertain=cur_uncertain,
            )
        )
    return episodes


def evaluate_cgm_window_label(
    cgm_times: np.ndarray,
    cgm_vals: np.ndarray,
    episodes: list[CgmEpisode],
    ts: int,
    horizon_min: int = 30,
    baseline_window_min: int = 20,
    max_followup_gap_min: int = 20,
    min_followup_end_min: int = 20,
    target_threshold_mg_dl: float = 70.0,
) -> tuple[int | None, str, int]:
    """Determine ground-truth label or explicit exclusion reason at decision time ts.

    Returns (label_or_None, reason_or_ELIGIBLE, associated_episode_id_or_0).
    """
    # 1. Require observed baseline strictly in (ts - 20m, ts]
    base_mask = (cgm_times > ts - baseline_window_min * 60.0) & (cgm_times <= ts)
    if not np.any(base_mask):
        return None, "MISSING_BASELINE", 0
    if float(np.min(cgm_vals[base_mask])) < target_threshold_mg_dl:
        return None, "RECENT_LOW", 0

    # 2. Inspect observed follow-up strictly in (ts, ts + 30m]
    fut_mask = (cgm_times > ts) & (cgm_times <= ts + horizon_min * 60.0)
    if not np.any(fut_mask):
        return None, "INCOMPLETE_FOLLOWUP", 0

    fut_t = cgm_times[fut_mask]
    fut_v = cgm_vals[fut_mask]

    low_idx = np.flatnonzero(fut_v < target_threshold_mg_dl)
    if low_idx.size > 0:
        first_low_t = int(fut_t[int(low_idx[0])])
        ep_id = 0
        for ep in episodes:
            if ep.first_low_ts <= first_low_t <= ep.end_low_ts:
                ep_id = ep.episode_id
                break
        return 1, "ELIGIBLE", ep_id

    # Negative label requires follow-up reaching at least min_followup_end_min and no gap > max_followup_gap_min
    if float(fut_t[-1]) < ts + min_followup_end_min * 60.0:
        return None, "INCOMPLETE_FOLLOWUP", 0
    anchors = np.concatenate(([float(ts)], fut_t))
    if np.any(np.diff(anchors) > max_followup_gap_min * 60.0):
        return None, "INCOMPLETE_FOLLOWUP", 0

    return 0, "ELIGIBLE", 0


def _is_overnight_hour(dt: datetime, start_hour: int = 22, end_hour: int = 7) -> bool:
    return dt.hour >= start_hour or dt.hour < end_hour


def compute_hr_time_features_from_bins(
    dt: datetime,
    hr_bins_60m: list[float | None],
    min_hr_coverage_60m: float = 0.65,
) -> np.ndarray | None:
    """Shared causal feature computation matching firmware CausalFeaturePipeline::compute_hypo_features.

    `hr_bins_60m` has length 60 ordered oldest [t-60m] -> newest [t-1m].
    """
    hrs_60 = [v for v in hr_bins_60m if v is not None]
    hrs_30 = [v for v in hr_bins_60m[30:] if v is not None]
    hrs_15 = [v for v in hr_bins_60m[45:] if v is not None]
    early_15 = [v for v in hr_bins_60m[30:45] if v is not None]

    cov_60 = len(hrs_60) / 60.0
    if cov_60 < min_hr_coverage_60m or len(hrs_15) < 5 or len(hrs_30) < 10:
        return None

    arr15 = np.array(hrs_15, dtype=np.float32)
    arr30 = np.array(hrs_30, dtype=np.float32)
    arr60 = np.array(hrs_60, dtype=np.float32)
    m15 = float(np.mean(arr15))
    std15 = float(np.std(arr15))
    m30 = float(np.mean(arr30))
    m60 = float(np.mean(arr60))
    trend30 = (m15 - float(np.mean(early_15))) if early_15 else 0.0

    hour_frac = dt.hour + dt.minute / 60.0
    angle = 2.0 * math.pi * (hour_frac / 24.0)

    return np.array(
        [
            m15,
            std15,
            m30,
            m60,
            trend30,
            m15 - m60,
            cov_60,
            math.sin(angle),
            math.cos(angle),
        ],
        dtype=np.float32,
    )


def extract_participant_dataset_v2(
    participant_id: str,
    overnight_start_hour: int = 22,
    overnight_end_hour: int = 7,
    target_threshold_mg_dl: float = 70.0,
    horizon_min: int = 30,
    baseline_window_min: int = 20,
    max_followup_gap_min: int = 20,
    min_followup_end_min: int = 20,
    min_hr_coverage_60m: float = 0.65,
) -> dict:
    """Extract v2 causal dataset, CGM episode table, full prediction timeline metadata, and inventory."""
    pdir = RAW_BASE / "Raw_Data" / participant_id
    prep_path = RAW_BASE / "Preprocessed" / f"{participant_id}.csv"
    prep_rows = max(0, sum(1 for _ in prep_path.open(encoding="utf-8", errors="ignore")) - 1) if prep_path.exists() else 0

    cgm = load_observed_cgm(pdir)
    hr_1m, steps_1m, sleep_count = load_fitbit_1min(pdir)
    fingerprint = compute_participant_fingerprint(pdir)

    if not cgm or not hr_1m:
        inv = HupaParticipantInventoryV2(
            participant_id=participant_id,
            raw_cgm_observed_count=len(cgm),
            preprocessed_row_count=prep_rows,
            sleep_record_count=sleep_count,
            unique_cgm_episodes_all_day=0,
            unique_cgm_episodes_overnight=0,
            candidate_overnight_bins=0,
            eligible_overnight_bins=0,
            new_low_onset_bins=0,
            excluded_missing_baseline=0,
            excluded_recent_low=0,
            excluded_incomplete_followup=0,
            excluded_inadequate_coverage=0,
            monitored_overnight_hours=0.0,
        )
        return {
            "X": np.zeros((0, len(FEATURE_NAMES_HR_TIME)), dtype=np.float32),
            "X_steps": np.zeros((0, 3), dtype=np.float32),
            "y": np.zeros((0,), dtype=np.int8),
            "ts": np.zeros((0,), dtype=np.int64),
            "episode_ids": np.zeros((0,), dtype=np.int32),
            "episodes": [],
            "timeline": [],
            "inventory": asdict(inv),
            "source_fingerprint": fingerprint,
        }

    fb_min_dt = min(hr_1m.keys())
    fb_max_dt = max(hr_1m.keys())
    cgm_in_span = [(int(dt.timestamp()), g) for dt, g in cgm if fb_min_dt - timedelta(hours=12) <= dt <= fb_max_dt + timedelta(hours=12)]
    episodes = build_cgm_episodes(participant_id, cgm_in_span, threshold_mg_dl=target_threshold_mg_dl)
    overnight_episodes = [ep for ep in episodes if _is_overnight_hour(datetime.fromtimestamp(ep.first_low_ts), overnight_start_hour, overnight_end_hour)]

    cgm_times = np.array([t for t, _ in cgm_in_span], dtype=np.float64)
    cgm_vals = np.array([g for _, g in cgm_in_span], dtype=np.float32)

    active_dates = sorted({dt.date() for dt in hr_1m.keys()})
    candidate_dts: list[datetime] = []
    for day in active_dates:
        base = datetime(day.year, day.month, day.day)
        for q in range(96):
            cand = base + timedelta(minutes=15 * q)
            if _is_overnight_hour(cand, overnight_start_hour, overnight_end_hour):
                candidate_dts.append(cand)

    X_rows: list[np.ndarray] = []
    X_step_rows: list[np.ndarray] = []
    y_rows: list[int] = []
    ts_rows: list[int] = []
    ep_rows: list[int] = []
    timeline_rows: list[dict] = []

    cnt_missing_base = 0
    cnt_recent_low = 0
    cnt_inc_followup = 0
    cnt_low_cov = 0
    monitored_intervals = 0

    for dt in candidate_dts:
        ts = int(dt.timestamp())
        bins_60 = [hr_1m.get(dt - timedelta(minutes=m)) for m in range(60, 0, -1)]
        feats = compute_hr_time_features_from_bins(dt, bins_60, min_hr_coverage_60m=min_hr_coverage_60m)
        hr_covered = feats is not None
        if hr_covered:
            monitored_intervals += 1

        label, reason, ep_id = evaluate_cgm_window_label(
            cgm_times=cgm_times,
            cgm_vals=cgm_vals,
            episodes=episodes,
            ts=ts,
            horizon_min=horizon_min,
            baseline_window_min=baseline_window_min,
            max_followup_gap_min=max_followup_gap_min,
            min_followup_end_min=min_followup_end_min,
            target_threshold_mg_dl=target_threshold_mg_dl,
        )

        final_reason = reason
        if reason != "ELIGIBLE":
            if reason == "MISSING_BASELINE":
                cnt_missing_base += 1
            elif reason == "RECENT_LOW":
                cnt_recent_low += 1
            elif reason == "INCOMPLETE_FOLLOWUP":
                cnt_inc_followup += 1
        elif not hr_covered:
            final_reason = "INADEQUATE_SENSOR_COVERAGE"
            cnt_low_cov += 1

        timeline_rows.append(
            {
                "participant_id": participant_id,
                "ts": ts,
                "reason": final_reason,
                "label": label if final_reason == "ELIGIBLE" else None,
                "episode_id": ep_id,
                "hr_covered": hr_covered,
            }
        )

        if final_reason != "ELIGIBLE" or feats is None or label is None:
            continue

        steps_60 = sum(steps_1m.get(dt - timedelta(minutes=m), 0.0) for m in range(60, 0, -1))
        steps_30 = sum(steps_1m.get(dt - timedelta(minutes=m), 0.0) for m in range(30, 0, -1))
        steps_15 = sum(steps_1m.get(dt - timedelta(minutes=m), 0.0) for m in range(15, 0, -1))

        X_rows.append(feats)
        X_step_rows.append(np.array([steps_15, steps_30, steps_60], dtype=np.float32))
        y_rows.append(int(label))
        ts_rows.append(ts)
        ep_rows.append(int(ep_id))

    inv = HupaParticipantInventoryV2(
        participant_id=participant_id,
        raw_cgm_observed_count=len(cgm_in_span),
        preprocessed_row_count=prep_rows,
        sleep_record_count=sleep_count,
        unique_cgm_episodes_all_day=len(episodes),
        unique_cgm_episodes_overnight=len(overnight_episodes),
        candidate_overnight_bins=len(candidate_dts),
        eligible_overnight_bins=len(X_rows),
        new_low_onset_bins=int(sum(y_rows)),
        excluded_missing_baseline=cnt_missing_base,
        excluded_recent_low=cnt_recent_low,
        excluded_incomplete_followup=cnt_inc_followup,
        excluded_inadequate_coverage=cnt_low_cov,
        monitored_overnight_hours=round(monitored_intervals * 0.25, 2),
    )
    return {
        "X": np.vstack(X_rows) if X_rows else np.zeros((0, len(FEATURE_NAMES_HR_TIME)), dtype=np.float32),
        "X_steps": np.vstack(X_step_rows) if X_step_rows else np.zeros((0, 3), dtype=np.float32),
        "y": np.array(y_rows, dtype=np.int8),
        "ts": np.array(ts_rows, dtype=np.int64),
        "episode_ids": np.array(ep_rows, dtype=np.int32),
        "episodes": [asdict(ep) for ep in episodes],
        "timeline": timeline_rows,
        "inventory": asdict(inv),
        "source_fingerprint": fingerprint,
    }


def load_or_build_hupa_v2_cache(participant_id: str, cache_dir: Path, force_rebuild: bool = False) -> dict:
    """Load versioned cache only when manifest matches parser, schema, parameters, and source fingerprint."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    pdir = RAW_BASE / "Raw_Data" / participant_id
    expected_manifest = {
        "parser_version": PARSER_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "source_fingerprint": compute_participant_fingerprint(pdir),
        "label_params": {
            "overnight_start_hour": 22,
            "overnight_end_hour": 7,
            "target_threshold_mg_dl": 70.0,
            "horizon_min": 30,
            "baseline_window_min": 20,
            "max_followup_gap_min": 20,
            "min_followup_end_min": 20,
        },
        "coverage_settings": {"min_hr_coverage_60m": 0.65, "min_hr_bins_15m": 5, "min_hr_bins_30m": 10},
    }
    cache_file = cache_dir / f"hupa_v2_{participant_id}.npz"
    if cache_file.exists() and not force_rebuild:
        try:
            data = np.load(cache_file, allow_pickle=False)
            manifest = json.loads(str(data["manifest"]))
            if manifest == expected_manifest:
                return {
                    "X": data["X"],
                    "X_steps": data["X_steps"],
                    "y": data["y"],
                    "ts": data["ts"],
                    "episode_ids": data["episode_ids"],
                    "episodes": json.loads(str(data["episodes"])),
                    "timeline": json.loads(str(data["timeline"])),
                    "inventory": json.loads(str(data["inventory"])),
                    "manifest": manifest,
                }
        except Exception:
            pass

    extracted = extract_participant_dataset_v2(participant_id)
    np.savez_compressed(
        cache_file,
        X=extracted["X"],
        X_steps=extracted["X_steps"],
        y=extracted["y"],
        ts=extracted["ts"],
        episode_ids=extracted["episode_ids"],
        episodes=json.dumps(extracted["episodes"]),
        timeline=json.dumps(extracted["timeline"]),
        inventory=json.dumps(extracted["inventory"]),
        manifest=json.dumps(expected_manifest),
    )
    extracted["manifest"] = expected_manifest
    return extracted
