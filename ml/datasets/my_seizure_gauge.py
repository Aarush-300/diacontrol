"""Streaming participant-aware parser v2 for My Seizure Gauge (Zenodo 17380899).

Extracts strictly causal 1-minute resolution features from Empatica E4 wearable archives:
- Native HR.csv (1 Hz, BVP-derived heart rate)
- Derived ACC.csv activity (32 Hz triaxial accelerometer in 1/64 g -> 1 Hz ENMO | ||a|| - 1g |)
- Preserves recording gaps and session intervals; matches each participant's EEG-confirmed
  seizure times strictly to that participant's clock.
- Records associated seizure onset timestamp per window and monitored session intervals for
  Step 3 episode-level replay and exposure accounting.
"""
from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import zipfile
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
try:
    import pyarrow.csv as pacsv
except ImportError:  # Optional when running unit tests without raw Mayo archives
    pacsv = None

ROOT = Path(__file__).resolve().parents[1].parent
RAW_BASE = ROOT / "data" / "raw" / "my_seizure_gauge" / "17380899"

PARSER_VERSION = "my_seizure_gauge_v2"
FEATURE_SCHEMA_VERSION = 2

MAYO_PARTICIPANTS = ["1110", "1869", "1876", "1904", "1927", "1965", "1988", "2002"]
SEIZURE_ONLY_PARTICIPANTS = ["1219", "1675", "1942"]


@dataclass
class SeizureInventoryV2:
    participant_id: str
    has_wearable: bool
    session_count: int
    total_seizures: int
    seizures_in_session: int
    seizures_with_15m_history: int
    wearable_hours: float
    monitored_eligible_hours: float
    channels_present: list[str]


def load_seizure_times(participant_id: str) -> list[int]:
    matches = list((RAW_BASE / f"Mayo_{participant_id}").rglob(f"{participant_id}.txt"))
    if not matches:
        matches = list((RAW_BASE / "SeizureTimesOnly").rglob(f"{participant_id}.txt"))
    if not matches:
        return []
    lines = matches[0].read_text(encoding="utf-8").splitlines()
    return sorted(int(line.strip()) for line in lines if line.strip())


def compute_mayo_fingerprint(participant_id: str) -> str:
    pdir = RAW_BASE / f"Mayo_{participant_id}"
    h = hashlib.sha256()
    if pdir.exists():
        for p in sorted(pdir.rglob("*")):
            if p.is_file():
                st = p.stat()
                h.update(f"{p.name}:{st.st_size}:{int(st.st_mtime)}\n".encode("utf-8"))
    return h.hexdigest()[:16]


def compute_seizure_features_from_1hz(
    hr_900: np.ndarray,
    acc_900: np.ndarray,
) -> np.ndarray | None:
    """Shared causal 13-feature extraction matching firmware CausalFeaturePipeline::compute_seizure_features."""
    if hr_900.shape[0] < 900 or acc_900.shape[0] < 900:
        return None
    hr_15m = hr_900[-900:]
    valid_15 = np.isfinite(hr_15m) & (hr_15m >= 30.0) & (hr_15m <= 220.0)
    coverage = float(np.mean(valid_15))
    if coverage < 0.70:
        return None

    hr_1m = hr_15m[-60:]
    hr_5m = hr_15m[-300:]
    v1 = hr_1m[np.isfinite(hr_1m) & (hr_1m >= 30.0) & (hr_1m <= 220.0)]
    v5 = hr_5m[np.isfinite(hr_5m) & (hr_5m >= 30.0) & (hr_5m <= 220.0)]
    v15 = hr_15m[valid_15]
    if v1.size < 30 or v5.size < 150:
        return None

    acc_1m = acc_900[-60:]
    acc_5m = acc_900[-300:]
    va1 = acc_1m[np.isfinite(acc_1m)]
    va5 = acc_5m[np.isfinite(acc_5m)]
    if va1.size < 30 or va5.size < 150:
        return None

    idx5 = np.flatnonzero(np.isfinite(hr_5m) & (hr_5m >= 30.0) & (hr_5m <= 220.0))
    if idx5.size >= 2:
        t_min = (idx5 - idx5.mean()) / 60.0
        y5 = hr_5m[idx5] - float(np.mean(v5))
        denom = float(np.dot(t_min, t_min))
        hr_trend_5m = float(np.dot(t_min, y5) / denom) if denom > 1e-6 else 0.0
    else:
        hr_trend_5m = 0.0

    m1 = float(np.mean(v1))
    m5 = float(np.mean(v5))
    m15 = float(np.mean(v15))
    am1 = float(np.mean(va1))
    am5 = float(np.mean(va5))

    return np.array(
        [
            m1,
            float(np.std(v1)),
            m5,
            float(np.std(v5)),
            hr_trend_5m,
            m15,
            float(np.std(v15)),
            m1 - m15,
            am1,
            am5,
            float(np.std(va5)),
            am1 - am5,
            coverage,
        ],
        dtype=np.float32,
    )


def _parse_1hz_hr_from_zip(zf: zipfile.ZipFile) -> tuple[int, np.ndarray] | None:
    if "HR.csv" not in zf.namelist():
        return None
    raw = zf.read("HR.csv")
    nl1 = raw.find(b"\n")
    if nl1 < 0:
        return None
    nl2 = raw.find(b"\n", nl1 + 1)
    if nl2 < 0:
        return None
    t0 = int(round(float(raw[:nl1].decode("utf-8", errors="ignore").strip().split(",")[0])))
    fs = float(raw[nl1 + 1 : nl2].decode("utf-8", errors="ignore").strip().split(",")[0])
    if abs(fs - 1.0) > 0.05 or nl2 + 1 >= len(raw):
        return None
    if pacsv is None:
        raise ImportError("pyarrow is required to parse raw Mayo Empatica E4 archives.")
    tbl = pacsv.read_csv(io.BytesIO(raw[nl2 + 1 :]), read_options=pacsv.ReadOptions(autogenerate_column_names=True))
    vals = tbl.column(0).to_numpy(zero_copy_only=False).astype(np.float32)
    return (t0, vals) if vals.size > 0 else None


def _parse_1hz_acc_enmo_from_zip(zf: zipfile.ZipFile) -> tuple[int, np.ndarray] | None:
    if "ACC.csv" not in zf.namelist():
        return None
    raw = zf.read("ACC.csv")
    nl1 = raw.find(b"\n")
    if nl1 < 0:
        return None
    nl2 = raw.find(b"\n", nl1 + 1)
    if nl2 < 0:
        return None
    t0 = int(round(float(raw[:nl1].decode("utf-8", errors="ignore").strip().split(",")[0])))
    fs = int(round(float(raw[nl1 + 1 : nl2].decode("utf-8", errors="ignore").strip().split(",")[0])))
    if fs <= 0 or nl2 + 1 >= len(raw):
        return None
    if pacsv is None:
        raise ImportError("pyarrow is required to parse raw Mayo Empatica E4 archives.")
    tbl = pacsv.read_csv(io.BytesIO(raw[nl2 + 1 :]), read_options=pacsv.ReadOptions(autogenerate_column_names=True))
    if tbl.num_columns < 3 or tbl.num_rows < fs:
        return None
    ax = tbl.column(0).to_numpy(zero_copy_only=False).astype(np.float32) / 64.0
    ay = tbl.column(1).to_numpy(zero_copy_only=False).astype(np.float32) / 64.0
    az = tbl.column(2).to_numpy(zero_copy_only=False).astype(np.float32) / 64.0
    n_sec = ax.shape[0] // fs
    m = n_sec * fs
    vm = np.sqrt(ax[:m] * ax[:m] + ay[:m] * ay[:m] + az[:m] * az[:m])
    enmo = np.abs(vm - 1.0).reshape(n_sec, fs).mean(axis=1)
    return t0, enmo.astype(np.float32)


def _process_one_session_zip(args: tuple[str, np.ndarray, int, int, int, int]):
    zp_str, seizures, cadence_sec, horizon_min_start, horizon_min_end, post_onset_exclusion_sec = args
    try:
        with zipfile.ZipFile(zp_str) as zf:
            names = set(zf.namelist())
            channels = [ch for ch in ("HR.csv", "ACC.csv", "BVP.csv", "IBI.csv", "EDA.csv", "TEMP.csv") if ch in names]
            hr_res = _parse_1hz_hr_from_zip(zf)
            acc_res = _parse_1hz_acc_enmo_from_zip(zf)
    except Exception:
        return None

    if hr_res is None:
        return None
    t0_hr, hr_1hz = hr_res
    n_sec = int(hr_1hz.shape[0])
    if n_sec < 900:
        return None

    if acc_res is not None:
        t0_acc, acc_1hz = acc_res
        offset = t0_acc - t0_hr
        aligned_acc = np.full(n_sec, np.nan, dtype=np.float32)
        src_start = max(0, -offset)
        dst_start = max(0, offset)
        copy_len = min(acc_1hz.shape[0] - src_start, n_sec - dst_start)
        if copy_len > 0:
            aligned_acc[dst_start : dst_start + copy_len] = acc_1hz[src_start : src_start + copy_len]
    else:
        aligned_acc = np.full(n_sec, np.nan, dtype=np.float32)

    # Vectorized prefix sums for fast O(1) per-window validity checks
    hr_valid = np.isfinite(hr_1hz) & (hr_1hz >= 30.0) & (hr_1hz <= 220.0)
    acc_valid = np.isfinite(aligned_acc)
    hr_csum = np.concatenate(([0], np.cumsum(hr_valid, dtype=np.int32)))
    acc_csum = np.concatenate(([0], np.cumsum(acc_valid, dtype=np.int32)))

    features_list: list[np.ndarray] = []
    labels_list: list[int] = []
    ts_list: list[int] = []
    sz_match_list: list[int] = []
    monitored_intervals: list[tuple[int, int]] = []

    for idx_end in range(900, n_sec + 1, cadence_sec):
        t_decision = t0_hr + idx_end
        if seizures.size > 0:
            dt_after = t_decision - seizures
            if np.any((dt_after >= 0) & (dt_after <= post_onset_exclusion_sec)):
                continue

        c15 = int(hr_csum[idx_end] - hr_csum[idx_end - 900])
        if c15 < 630:  # < 0.70 coverage
            continue
        if (hr_csum[idx_end] - hr_csum[idx_end - 60]) < 30 or (hr_csum[idx_end] - hr_csum[idx_end - 300]) < 150:
            continue
        if (acc_csum[idx_end] - acc_csum[idx_end - 60]) < 30 or (acc_csum[idx_end] - acc_csum[idx_end - 300]) < 150:
            continue

        matched_sz = 0
        if seizures.size > 0:
            hit = seizures[(seizures > t_decision + horizon_min_start * 60) & (seizures <= t_decision + horizon_min_end * 60)]
            if hit.size > 0:
                matched_sz = int(hit[0])
        if idx_end + horizon_min_end * 60 > n_sec and matched_sz == 0:
            continue

        row = compute_seizure_features_from_1hz(hr_1hz[idx_end - 900 : idx_end], aligned_acc[idx_end - 900 : idx_end])
        if row is None:
            continue

        monitored_intervals.append((t_decision - cadence_sec, t_decision))
        features_list.append(row)
        labels_list.append(1 if matched_sz > 0 else 0)
        ts_list.append(t_decision)
        sz_match_list.append(matched_sz)

    return n_sec, (t0_hr, t0_hr + n_sec), channels, features_list, labels_list, ts_list, sz_match_list, monitored_intervals


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    ordered = sorted(intervals)
    merged = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def extract_participant_dataset_v2(
    participant_id: str,
    cadence_sec: int = 60,
    horizon_min_start: int = 1,
    horizon_min_end: int = 3,
    post_onset_exclusion_sec: int = 1800,
    max_sessions: int | None = None,
) -> dict:
    seizures = np.array(load_seizure_times(participant_id), dtype=np.int64)
    pdir = RAW_BASE / f"Mayo_{participant_id}"
    session_zips = sorted(pdir.rglob("*.zip")) if pdir.exists() else []
    if max_sessions is not None:
        session_zips = session_zips[:max_sessions]

    features_list: list[np.ndarray] = []
    labels_list: list[int] = []
    ts_list: list[int] = []
    sz_match_list: list[int] = []
    monitored_intervals: list[tuple[int, int]] = []
    total_wearable_sec = 0
    channels_seen: set[str] = set()
    session_intervals: list[tuple[int, int]] = []

    tasks = [
        (str(zp), seizures, cadence_sec, horizon_min_start, horizon_min_end, post_onset_exclusion_sec)
        for zp in session_zips
    ]
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_process_one_session_zip, tasks, chunksize=4):
            if res is None:
                continue
            n_sec, interval, chs, fl, ll, tl, sml, mi = res
            total_wearable_sec += n_sec
            session_intervals.append(interval)
            channels_seen.update(chs)
            features_list.extend(fl)
            labels_list.extend(ll)
            ts_list.extend(tl)
            sz_match_list.extend(sml)
            monitored_intervals.extend(mi)

    merged_monitored = merge_intervals(monitored_intervals)
    monitored_hours = round(sum(e - s for s, e in merged_monitored) / 3600.0, 2)

    seizures_in_sess = 0
    seizures_with_15m = 0
    for sz in seizures:
        if any(a <= sz <= b for a, b in session_intervals):
            seizures_in_sess += 1
        if any(a + 900 <= sz - horizon_min_start * 60 and sz <= b for a, b in session_intervals):
            seizures_with_15m += 1

    inv = SeizureInventoryV2(
        participant_id=participant_id,
        has_wearable=len(session_zips) > 0,
        session_count=len(session_zips),
        total_seizures=int(seizures.size),
        seizures_in_session=seizures_in_sess,
        seizures_with_15m_history=seizures_with_15m,
        wearable_hours=round(total_wearable_sec / 3600.0, 2),
        monitored_eligible_hours=monitored_hours,
        channels_present=sorted(channels_seen),
    )
    return {
        "X": np.vstack(features_list) if features_list else np.zeros((0, 13), dtype=np.float32),
        "y": np.array(labels_list, dtype=np.int8),
        "ts": np.array(ts_list, dtype=np.int64),
        "matched_seizures": np.array(sz_match_list, dtype=np.int64),
        "all_seizures": seizures,
        "session_intervals": np.array(merge_intervals(session_intervals), dtype=np.int64) if session_intervals else np.zeros((0, 2), dtype=np.int64),
        "monitored_intervals": np.array(merged_monitored, dtype=np.int64) if merged_monitored else np.zeros((0, 2), dtype=np.int64),
        "inventory": asdict(inv),
    }


def load_or_build_mayo_v2_cache(participant_id: str, cache_dir: Path, force_rebuild: bool = False) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    expected_manifest = {
        "parser_version": PARSER_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "source_fingerprint": compute_mayo_fingerprint(participant_id),
        "label_params": {
            "cadence_sec": 60,
            "horizon_min_start": 1,
            "horizon_min_end": 3,
            "post_onset_exclusion_sec": 1800,
        },
        "coverage_settings": {"min_hr_coverage_15m": 0.70, "min_hr_1m": 30, "min_hr_5m": 150, "min_acc_1m": 30, "min_acc_5m": 150},
    }
    cache_file = cache_dir / f"mayo_v2_{participant_id}.npz"
    if cache_file.exists() and not force_rebuild:
        try:
            data = np.load(cache_file, allow_pickle=False)
            manifest = json.loads(str(data["manifest"]))
            if manifest == expected_manifest:
                return {
                    "X": data["X"],
                    "y": data["y"],
                    "ts": data["ts"],
                    "matched_seizures": data["matched_seizures"],
                    "all_seizures": data["all_seizures"],
                    "session_intervals": data["session_intervals"],
                    "monitored_intervals": data["monitored_intervals"],
                    "inventory": json.loads(str(data["inventory"])),
                    "manifest": manifest,
                }
        except Exception:
            pass

    extracted = extract_participant_dataset_v2(participant_id)
    np.savez_compressed(
        cache_file,
        X=extracted["X"],
        y=extracted["y"],
        ts=extracted["ts"],
        matched_seizures=extracted["matched_seizures"],
        all_seizures=extracted["all_seizures"],
        session_intervals=extracted["session_intervals"],
        monitored_intervals=extracted["monitored_intervals"],
        inventory=json.dumps(extracted["inventory"]),
        manifest=json.dumps(expected_manifest),
    )
    extracted["manifest"] = expected_manifest
    return extracted
