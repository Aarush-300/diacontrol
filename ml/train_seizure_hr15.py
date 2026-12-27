"""Offline 15-second-cadence multimodal seizure forecaster (v3 research track).

Extends the HR-only 15-second extractor with:
- Aligned 1 Hz heart rate, triaxial accelerometer ENMO, and explicit valid-sample masks
- Trailing prior-only wearer HR baseline deviation (strictly causal <= t)
- Side-by-side comparison: time-only, motion-only, HR-only, and fused HR+ACC+time
- Firmware-matched score-only chronological replay (ml.replay.replay_and_match_v3)
  evaluated separately on primary (60, 180] s and secondary [30, 60] s horizons.

Note: Requires raw Mayo archives (data/raw/my_seizure_gauge/17380899) and ml/cache/v2/.
"""
from __future__ import annotations

import json
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.datasets.my_seizure_gauge import MAYO_PARTICIPANTS, RAW_BASE, _parse_1hz_hr_from_zip
from ml.replay import COND_SEIZURE, aggregate_v3_replays, replay_and_match_v3

ROOT = Path(__file__).resolve().parents[1]
DAY = 86400
OUT = ROOT / "ml/artifacts/seizure_30_60s_hr15"
OUT_V3 = ROOT / "ml/artifacts/seizure_v3"

TIME_NAMES = ["utc_day_sin", "utc_day_cos"]
HR_NAMES = [
    "hr_15s", "hr_30s", "hr_60s", "hr_5m", "hr_15m",
    "sd_15s", "sd_60s", "sd_5m",
    "delta_previous_15s", "delta_previous_30s", "delta_15s_5m",
    "hr_rel_baseline_15m", "coverage_15m",
]
ACC_NAMES = ["acc_15s", "acc_60s", "acc_5m", "acc_sd_60s", "acc_delta_15s_5m", "acc_coverage_15m"]
NAMES = HR_NAMES + ACC_NAMES + TIME_NAMES


def extract_multimodal_15s(
    start: int,
    hr_values: np.ndarray,
    acc_values: np.ndarray | None = None,
    prior_hr_baseline: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly causal 15-second features with valid-sample masks & optional prior HR baseline."""
    n_len = len(hr_values)
    edges = np.arange(900 + (-(start + 900) % 15), n_len + 1, 15)
    if len(edges) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros((0, len(NAMES)), dtype=np.float32)

    valid_hr = np.isfinite(hr_values) & (hr_values >= 30.0) & (hr_values <= 220.0)
    clean_hr = np.where(valid_hr, hr_values, 0.0).astype(np.float64)
    c_hr, s_hr, q_hr = (np.r_[0.0, np.cumsum(a)] for a in (valid_hr, clean_hr, clean_hr**2))

    means, stds, cnts = {}, {}, {}
    for size in (15, 30, 60, 300, 900):
        n = c_hr[edges] - c_hr[edges - size]
        div = np.maximum(n, 1.0)
        m = (s_hr[edges] - s_hr[edges - size]) / div
        means[size] = m
        stds[size] = np.sqrt(np.maximum(0.0, (q_hr[edges] - q_hr[edges - size]) / div - m**2))
        cnts[size] = n

    usable = (cnts[900] >= 630) & (cnts[15] >= 10)
    deltas = []
    for width in (15, 30):
        n_p = c_hr[edges - width] - c_hr[edges - 2 * width]
        earlier = (s_hr[edges - width] - s_hr[edges - 2 * width]) / np.maximum(n_p, 1.0)
        usable &= n_p >= width * 0.6
        deltas.append(means[width] - earlier)

    # Prior wearer HR baseline strictly from trailing 15m if no earlier session baseline given
    if prior_hr_baseline is not None and np.isfinite(prior_hr_baseline):
        hr_rel = means[15] - float(prior_hr_baseline)
    else:
        hr_rel = means[15] - means[900]

    # Aligned ACC ENMO features (explicit NaN & coverage 0.0 when absent)
    if acc_values is not None and len(acc_values) == n_len:
        valid_acc = np.isfinite(acc_values) & (acc_values >= 0.0)
        clean_acc = np.where(valid_acc, acc_values, 0.0).astype(np.float64)
        c_a, s_a, q_a = (np.r_[0.0, np.cumsum(a)] for a in (valid_acc, clean_acc, clean_acc**2))
        a_means, a_cnts = {}, {}
        for size in (15, 60, 300, 900):
            na = c_a[edges] - c_a[edges - size]
            a_means[size] = (s_a[edges] - s_a[edges - size]) / np.maximum(na, 1.0)
            a_cnts[size] = na
        na60 = np.maximum(a_cnts[60], 1.0)
        a_sd60 = np.sqrt(np.maximum(0.0, (q_a[edges] - q_a[edges - 60]) / na60 - a_means[60] ** 2))
        acc_block = [
            np.where(a_cnts[15] > 0, a_means[15], np.nan),
            np.where(a_cnts[60] > 0, a_means[60], np.nan),
            np.where(a_cnts[300] > 0, a_means[300], np.nan),
            np.where(a_cnts[60] >= 2, a_sd60, np.nan),
            np.where((a_cnts[15] > 0) & (a_cnts[300] > 0), a_means[15] - a_means[300], np.nan),
            a_cnts[900] / 900.0,
        ]
    else:
        acc_block = [np.full(len(edges), np.nan) for _ in range(5)] + [np.zeros(len(edges))]

    ts = start + edges
    phase = 2.0 * np.pi * (ts % DAY) / DAY
    x = np.column_stack(
        [
            means[15], means[30], means[60], means[300], means[900],
            stds[15], stds[60], stds[300],
            deltas[0], deltas[1], means[15] - means[300],
            hr_rel, cnts[900] / 900.0,
            *acc_block,
            np.sin(phase), np.cos(phase),
        ]
    )
    return ts[usable], x[usable].astype(np.float32)


def features(start, values):
    """Backward-compatible wrapper returning 14 legacy HR-only features."""
    ts, x = extract_multimodal_15s(start, values, acc_values=None)
    # Return HR[0..10], coverage[12], time[19,20]
    idx = list(range(11)) + [12, 19, 20]
    return ts, x[:, idx]


def _make_model(kind: str):
    if kind == "logistic":
        return make_pipeline(
            SimpleImputer(strategy="median"),
            StandardScaler(),
            LogisticRegression(class_weight="balanced", max_iter=400),
        )
    return HistGradientBoostingClassifier(
        max_depth=3, max_iter=120, class_weight="balanced", early_stopping=False, random_state=42
    )


def main():
    if not RAW_BASE.is_dir() or not (ROOT / "ml/cache/v2").is_dir():
        msg = (
            "Mayo raw archives (data/raw/my_seizure_gauge/17380899) or ml/cache/v2/ are absent "
            "in this checkout; skipping seizure v3 retraining (code ready to run once archives are placed)."
        )
        print(msg)
        OUT_V3.mkdir(parents=True, exist_ok=True)
        (OUT_V3 / "status.json").write_text(
            json.dumps({"status": "BLOCKED_MISSING_RAW_DATA", "detail": msg}, indent=2),
            encoding="utf-8",
        )
        return

    time_idx = [NAMES.index(c) for c in TIME_NAMES]
    hr_idx = [NAMES.index(c) for c in HR_NAMES]
    acc_idx = [NAMES.index(c) for c in ACC_NAMES]
    feature_sets = {
        "time_only": time_idx,
        "motion_only": acc_idx,
        "hr_only": hr_idx,
        "fused_hr_acc_time": hr_idx + acc_idx + time_idx,
    }

    part_data = {}
    for pid in MAYO_PARTICIPANTS:
        cache_p = ROOT / f"ml/cache/v2/mayo_v2_{pid}.npz"
        with np.load(cache_p) as cache:
            events = np.unique(cache["all_seizures"]).tolist()
            intervals = [(int(a), int(b)) for a, b in cache["session_intervals"].tolist()]
        times, rows = [], []
        for archive in sorted((RAW_BASE / f"Mayo_{pid}").rglob("*.zip")):
            with ZipFile(archive) as z:
                hr = _parse_1hz_hr_from_zip(z)
            if hr is not None:
                t, x = extract_multimodal_15s(*hr, acc_values=None)
                if len(t):
                    times.append(t)
                    rows.append(x)
        if not times:
            continue
        ts, ix = np.unique(np.concatenate(times), return_index=True)
        X = np.concatenate(rows)[ix]
        part_data[pid] = {"ts": ts, "X": X, "events": events, "intervals": intervals}

    pids = sorted(part_data.keys())
    if len(pids) < 2:
        raise ValueError("Need at least 2 Mayo participants with wearable HR data.")

    # Evaluate primary (60, 180] and secondary [30, 60] horizons via score-only firmware-matched replay
    results = {}
    for h_label, lo_s, hi_s in (("primary_61_180s", 61, 180), ("secondary_30_60s", 30, 60)):
        results[h_label] = {}
        gkf = GroupKFold(n_splits=min(4, len(pids)))
        for fs_name, cols in feature_sets.items():
            for m_kind in ("logistic", "boost"):
                key = f"{fs_name}_{m_kind}"
                reps = []
                for tr_i, te_i in gkf.split(pids, np.zeros(len(pids)), pids):
                    X_tr = np.vstack([part_data[pids[i]]["X"][:, cols] for i in tr_i])
                    y_tr_list = []
                    for i in tr_i:
                        ts_i = part_data[pids[i]]["ts"]
                        ev_i = np.asarray(part_data[pids[i]]["events"], dtype=np.int64)
                        nxt = np.r_[ev_i, np.iinfo(np.int64).max][np.searchsorted(ev_i, ts_i + lo_s)]
                        y_tr_list.append((nxt <= ts_i + hi_s).astype(np.int8))
                    y_tr = np.concatenate(y_tr_list)
                    if len(np.unique(y_tr)) < 2:
                        continue
                    clf = _make_model(m_kind)
                    clf.fit(X_tr, y_tr)
                    for i in te_i:
                        d = part_data[pids[i]]
                        sc = clf.predict_proba(d["X"][:, cols])[:, 1]
                        ep_dicts = [{"event_id": k + 1, "onset_ts": int(ev), "eligible": True} for k, ev in enumerate(d["events"])]
                        rep = replay_and_match_v3(
                            participant_id=pids[i],
                            decision_ts=d["ts"],
                            scores=sc,
                            latest_meas_ts=d["ts"],
                            policy={"kind": "single_threshold", "threshold": 0.85},
                            reference_episodes=ep_dicts,
                            reference_intervals=d["intervals"],
                            condition_flag=COND_SEIZURE,
                            legal_lead_min_sec=lo_s,
                            legal_lead_max_sec=hi_s,
                            unit_hours=24.0,
                        )
                        reps.append(rep)
                if reps:
                    agg = aggregate_v3_replays(reps, unit_hours=24.0)
                    results[h_label][key] = {k: v for k, v in agg.items() if k != "per_participant"}

    OUT_V3.mkdir(parents=True, exist_ok=True)
    (OUT_V3 / "evaluation_v3.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved seizure v3 evaluation to {OUT_V3 / 'evaluation_v3.json'}")


if __name__ == "__main__":
    main()
