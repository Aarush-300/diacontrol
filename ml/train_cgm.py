"""Train & evaluate causal CGM 30-minute hypoglycemia prediction models.

Trains on paired/available CGM cohorts on disk:
- Manchester (T1D-UOM): ManchesterCSCoordinatedDiabetesStudy-V1.0.4 (17 participants)
- BrisT1D-Open: 33z5jc8fa6tob21ptrugzqog08.zip (20 participants)

Uses strictly causal CGM trajectory features (<= t), participant-grouped 5-fold
cross-validation with inner participant-separated threshold calibration, and
chronological episode replay. Exports artifacts under ml/artifacts/cgm/.

Usage:
    python -m ml.train_cgm
"""
from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.replay import aggregate_replay_reports, replay_participant_predictions

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UOM_DIR = (
    ROOT
    / "ManchesterCSCoordinatedDiabetesStudy-V1.0.4"
    / "sharpic-ManchesterCSCoordinatedDiabetesStudy-ea52718"
)
DEFAULT_BRISTOL_ZIP = ROOT / "33z5jc8fa6tob21ptrugzqog08.zip"
OUT_DIR = ROOT / "ml" / "artifacts" / "cgm"

HYPO_THRESHOLD_MMOL_L = 3.9  # 70 mg/dL
CADENCE_MIN = 15
HORIZON_MIN = 30

BASELINE_COLS = ["bg", "d15", "age_min"]
FEATURE_COLS = [
    "bg",
    "age_min",
    "d5",
    "d10",
    "d15",
    "d30",
    "d45",
    "d60",
    "d90",
    "d120",
    "rel_d15",
    "rel_d30",
    "accel_5",
    "accel_15",
    "accel_30",
    "slope_15",
    "slope_30",
    "slope_60",
    "slope_bdf2",
    "ewma_diff",
    "min_60m",
    "max_60m",
    "mean_60m",
    "std_60m",
    "mean_120m",
    "std_120m",
    "bg_z24h",
    "low_frac_24h",
    "low_frac_6h",
    "dist_39",
    "proj_15m",
    "proj_30m_s15",
    "proj_30m_s30",
    "proj_30m_bdf2",
    "proj_30m_acc",
    "ttt_15",
    "ttt_30",
    "consec_drops",
    "sin_hour",
    "cos_hour",
    "is_overnight",
    "n_obs_60m",
]


def build_causal_cgm_features(
    glucose: pd.Series,
    pid: str,
    cadence_min: int = CADENCE_MIN,
    horizon_min: int = HORIZON_MIN,
) -> tuple[pd.DataFrame, pd.DatetimeIndex, list[tuple[int, int]]]:
    """Build strictly causal CGM features, 30-min onset labels, and monitored intervals."""
    glucose = glucose.dropna().sort_index()
    if glucose.empty:
        return pd.DataFrame(), pd.DatetimeIndex([]), []

    times = glucose.index
    dt_prev = times.to_series().diff()
    onset = (
        (glucose < HYPO_THRESHOLD_MMOL_L)
        & (glucose.shift(1) >= HYPO_THRESHOLD_MMOL_L)
        & (dt_prev <= pd.Timedelta(minutes=20))
    )
    events = times[onset]

    grid = pd.date_range(
        times.min().ceil(f"{cadence_min}min"),
        times.max().floor(f"{cadence_min}min"),
        freq=f"{cadence_min}min",
    )
    if len(grid) == 0:
        return pd.DataFrame(), events, []

    frame = pd.DataFrame(index=grid)

    def bg_at(lag_min: int, tol_min: int = 15) -> pd.Series:
        s = glucose.reindex(
            grid - pd.Timedelta(minutes=lag_min),
            method="ffill",
            tolerance=pd.Timedelta(minutes=tol_min),
        )
        s.index = grid
        return s

    bg0 = bg_at(0, 15)
    bg5 = bg_at(5, 10)
    bg10 = bg_at(10, 10)
    bg15 = bg_at(15, 15)
    bg20 = bg_at(20, 15)
    bg30 = bg_at(30, 15)
    bg45 = bg_at(45, 15)
    bg60 = bg_at(60, 15)
    bg90 = bg_at(90, 20)
    bg120 = bg_at(120, 20)

    frame["bg"] = bg0
    latest = times.to_series().reindex(grid, method="ffill")
    frame["age_min"] = (grid.to_series() - latest).dt.total_seconds() / 60.0

    # Causal multi-horizon deltas
    frame["d5"] = bg0 - bg5
    frame["d10"] = bg0 - bg10
    frame["d15"] = bg0 - bg15
    frame["d30"] = bg0 - bg30
    frame["d45"] = bg0 - bg45
    frame["d60"] = bg0 - bg60
    frame["d90"] = bg0 - bg90
    frame["d120"] = bg0 - bg120

    frame["rel_d15"] = frame["d15"] / bg15.clip(lower=1.0)
    frame["rel_d30"] = frame["d30"] / bg30.clip(lower=1.0)

    # Acceleration (2nd derivative)
    frame["accel_5"] = (bg0 - bg5) - (bg5 - bg10)
    frame["accel_15"] = (bg0 - bg15) - (bg15 - bg30)
    frame["accel_30"] = (bg0 - bg30) - (bg30 - bg60)

    # Slopes (mmol/L/min) including 2nd-order backward difference
    slope_15 = frame["d15"] / 15.0
    slope_30 = frame["d30"] / 30.0
    slope_60 = frame["d60"] / 60.0
    slope_bdf2 = (3.0 * bg0 - 4.0 * bg15 + bg30) / 30.0
    frame["slope_15"] = slope_15
    frame["slope_30"] = slope_30
    frame["slope_60"] = slope_60
    frame["slope_bdf2"] = slope_bdf2

    # Rolling causal statistics
    h60 = pd.concat([bg0, bg5, bg10, bg15, bg20, bg30, bg45, bg60], axis=1)
    h120 = pd.concat([bg0, bg15, bg30, bg45, bg60, bg90, bg120], axis=1)
    frame["min_60m"] = h60.min(axis=1)
    frame["max_60m"] = h60.max(axis=1)
    frame["mean_60m"] = h60.mean(axis=1)
    frame["std_60m"] = h60.std(axis=1)
    frame["mean_120m"] = h120.mean(axis=1)
    frame["std_120m"] = h120.std(axis=1)

    # Causal 15-min grid series for EWMA and 24h personal baseline (strictly <= t)
    g15 = glucose.resample(f"{cadence_min}min").mean().reindex(grid)
    ewma_30 = g15.ewm(halflife=2, min_periods=1).mean()
    frame["ewma_diff"] = bg0 - ewma_30
    roll24_mean = g15.rolling(96, min_periods=12).mean()
    roll24_std = g15.rolling(96, min_periods=12).std().clip(lower=0.2)
    frame["bg_z24h"] = (bg0 - roll24_mean) / roll24_std
    frame["low_frac_24h"] = (g15 < HYPO_THRESHOLD_MMOL_L).rolling(96, min_periods=12).mean()
    frame["low_frac_6h"] = (g15 < HYPO_THRESHOLD_MMOL_L).rolling(24, min_periods=4).mean()

    # Distance to threshold & linear/quadratic projections
    frame["dist_39"] = bg0 - HYPO_THRESHOLD_MMOL_L
    frame["proj_15m"] = bg0 + slope_15 * 15.0
    frame["proj_30m_s15"] = bg0 + slope_15 * 30.0
    frame["proj_30m_s30"] = bg0 + slope_30 * 30.0
    frame["proj_30m_bdf2"] = bg0 + slope_bdf2 * 30.0
    frame["proj_30m_acc"] = bg0 + slope_15 * 30.0 + 0.5 * (frame["accel_15"] / 225.0) * 900.0

    safe_s15 = np.where(slope_15 < -0.005, -slope_15, 1.0)
    safe_s30 = np.where(slope_30 < -0.005, -slope_30, 1.0)
    frame["ttt_15"] = np.where(slope_15 < -0.005, np.clip((bg0 - HYPO_THRESHOLD_MMOL_L) / safe_s15, 0.0, 180.0), 180.0)
    frame["ttt_30"] = np.where(slope_30 < -0.005, np.clip((bg0 - HYPO_THRESHOLD_MMOL_L) / safe_s30, 0.0, 180.0), 180.0)

    frame["consec_drops"] = (
        (bg0 < bg15).astype(int)
        + (bg15 < bg30).astype(int)
        + (bg30 < bg45).astype(int)
        + (bg45 < bg60).astype(int)
    )

    phase = (grid.hour + grid.minute / 60.0) * np.pi / 12.0
    frame["sin_hour"] = np.sin(phase)
    frame["cos_hour"] = np.cos(phase)
    frame["is_overnight"] = ((grid.hour >= 22) | (grid.hour < 7)).astype(float)
    frame["n_obs_60m"] = h60.notna().sum(axis=1).astype(float)

    def future_covered(offset_min: int) -> np.ndarray:
        edge = grid + pd.Timedelta(minutes=offset_min)
        last = times.to_series().reindex(edge, method="ffill")
        return (edge - last).to_numpy() < np.timedelta64(20, "m")

    valid = (
        frame["bg"].notna()
        & (frame["bg"] >= HYPO_THRESHOLD_MMOL_L)
        & future_covered(15)
        & future_covered(30)
    )

    if len(events) > 0:
        ev_idx = events.searchsorted(grid, side="right")
        next_ev = events.append(pd.DatetimeIndex([pd.Timestamp("2099-01-01")])).take(ev_idx)
        ev_id = np.where(next_ev <= grid + pd.Timedelta(minutes=horizon_min), ev_idx + 1, 0)
        ev_str = np.where(ev_id > 0, next_ev.strftime("%Y%m%d%H%M"), "")
    else:
        ev_id = np.zeros(len(grid), dtype=np.int64)
        ev_str = np.full(len(grid), "", dtype=object)

    ts_sec = ((grid - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")).to_numpy(dtype=np.int64)
    frame["ts"] = ts_sec
    frame["event_id"] = ev_id
    frame["event"] = ev_str
    frame["pid"] = pid

    out = frame.loc[valid].copy()
    intervals = [(int(t - cadence_min * 60), int(t)) for t in out["ts"].to_numpy()]
    return out, events, intervals


def load_datasets(
    uom_dir: Path = DEFAULT_UOM_DIR,
    bristol_zip: Path = DEFAULT_BRISTOL_ZIP,
) -> tuple[pd.DataFrame, dict[str, list[dict]], dict[str, list[tuple[int, int]]]]:
    """Load Manchester (T1D-UOM) and BrisT1D-Open CGM timelines."""
    frames: list[pd.DataFrame] = []
    events_by_pid: dict[str, list[dict]] = {}
    intervals_by_pid: dict[str, list[tuple[int, int]]] = {}

    if (uom_dir / "Glucose Data").is_dir():
        for gf in sorted((uom_dir / "Glucose Data").glob("UoMGlucose*.csv")):
            pid = "UOM_" + gf.stem.replace("UoMGlucose", "")
            df = pd.read_csv(gf)
            df["ts"] = pd.to_datetime(df["bg_ts"], dayfirst=True, errors="coerce")
            df["val"] = pd.to_numeric(df["value"], errors="coerce")
            df = df.dropna(subset=["ts", "val"])
            s = df.groupby("ts")["val"].median().sort_index()
            f, ev_times, intervals = build_causal_cgm_features(s, pid)
            if not f.empty:
                frames.append(f)
                elig_ids = set(int(x) for x in f.loc[f["event_id"] > 0, "event_id"].unique())
                ev_ts = ((ev_times - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")).to_numpy(dtype=np.int64)
                events_by_pid[pid] = [
                    {
                        "event_id": i + 1,
                        "onset_ts": int(ev_ts[i]),
                        "eligible": (i + 1) in elig_ids,
                        "missed_during_abstention": False,
                    }
                    for i in range(len(ev_ts))
                ]
                intervals_by_pid[pid] = intervals

    if bristol_zip.is_file():
        with ZipFile(bristol_zip) as archive:
            for name in sorted(archive.namelist()):
                if "/processed_state/P" in name and name.endswith(".csv"):
                    pid = "BRIS_" + Path(name).stem
                    with archive.open(name) as stream:
                        reader = csv.DictReader(io.TextIOWrapper(stream))
                        rows = [(r["timestamp"], r["bg"]) for r in reader if r["bg"]]
                    raw = pd.DataFrame(rows, columns=["ts", "val"])
                    raw["ts"] = pd.to_datetime(raw["ts"], format="mixed", errors="coerce")
                    raw["val"] = pd.to_numeric(raw["val"], errors="coerce")
                    raw = raw.dropna(subset=["ts", "val"])
                    s = raw.groupby("ts")["val"].median().sort_index()
                    f, ev_times, intervals = build_causal_cgm_features(s, pid)
                    if not f.empty:
                        frames.append(f)
                        elig_ids = set(int(x) for x in f.loc[f["event_id"] > 0, "event_id"].unique())
                        ev_ts = ((ev_times - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")).to_numpy(dtype=np.int64)
                        events_by_pid[pid] = [
                            {
                                "event_id": i + 1,
                                "onset_ts": int(ev_ts[i]),
                                "eligible": (i + 1) in elig_ids,
                                "missed_during_abstention": False,
                            }
                            for i in range(len(ev_ts))
                        ]
                        intervals_by_pid[pid] = intervals

    if not frames:
        raise FileNotFoundError("No CGM datasets found on disk.")
    return pd.concat(frames, ignore_index=True), events_by_pid, intervals_by_pid


def select_fbeta_threshold(y_cal: np.ndarray, scores_cal: np.ndarray, beta: float = 1.0) -> float:
    best_th, best_score = 0.5, -1.0
    for th in np.quantile(scores_cal, np.linspace(0.80, 0.998, 250)):
        preds = scores_cal >= th
        p = precision_score(y_cal, preds, zero_division=0)
        r = recall_score(y_cal, preds, zero_division=0)
        score = (1.0 + beta**2) * p * r / max(1e-9, (beta**2) * p + r)
        if score > best_score:
            best_score = score
            best_th = float(th)
    return best_th


def compute_window_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    preds = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    n = int(len(y_true))
    return {
        "windows": n,
        "positives": int(np.sum(y_true)),
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
        "accuracy": round(float(accuracy_score(y_true, preds)), 5),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 5),
        "pr_auc": round(float(average_precision_score(y_true, scores)), 5),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 5),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 5),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 5),
        "fpr": round(float(fp / max(1, fp + tn)), 5),
        "fnr": round(float(fn / max(1, fn + tp)), 5),
        "false_positives_per_24h": round(float(fp * 96.0 / max(1, n)), 3),
        "false_positives_per_9h": round(float(fp * 36.0 / max(1, n)), 3),
    }


def _make_hgb() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.04,
        max_leaf_nodes=31,
        min_samples_leaf=60,
        l2_regularization=2.0,
        random_state=42,
    )


def _make_logreg() -> Pipeline:
    return Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=500, random_state=42)),
        ]
    )


def run_training(
    uom_dir: Path = DEFAULT_UOM_DIR,
    bristol_zip: Path = DEFAULT_BRISTOL_ZIP,
    out_dir: Path = OUT_DIR,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    df, events_by_pid, intervals_by_pid = load_datasets(uom_dir=uom_dir, bristol_zip=bristol_zip)
    y = df["event"].ne("").to_numpy()
    groups = df["pid"].to_numpy()
    ts = df["ts"].to_numpy(dtype=np.int64)
    ev_ids = df["event_id"].to_numpy(dtype=np.int64)
    is_night = df["is_overnight"].to_numpy() == 1.0

    X_base = df[BASELINE_COLS].to_numpy(dtype=np.float64)
    X_rich = df[FEATURE_COLS].to_numpy(dtype=np.float64)

    n = len(df)
    oof_scores = {
        "baseline_3feat_hgb": np.zeros(n, dtype=np.float64),
        "cgm_trajectory_logreg": np.zeros(n, dtype=np.float64),
        "cgm_trajectory_hgb": np.zeros(n, dtype=np.float64),
        "cgm_trajectory_ensemble": np.zeros(n, dtype=np.float64),
    }
    oof_thresholds = {
        k: {m: np.zeros(n, dtype=np.float64) for m in ("high_precision", "balanced", "high_recall")}
        for k in oof_scores
    }

    gkf = GroupKFold(n_splits=5)
    for fold_idx, (tr_idx, te_idx) in enumerate(gkf.split(X_rich, y, groups)):
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42 + fold_idx)
        sub_tr_rel, sub_ca_rel = next(gss.split(X_rich[tr_idx], y[tr_idx], groups[tr_idx]))
        fit_idx = tr_idx[sub_tr_rel]
        cal_idx = tr_idx[sub_ca_rel]

        # 1. Baseline 3-feature HGB
        m_base = _make_hgb()
        m_base.fit(X_base[fit_idx], y[fit_idx])
        p_ca_base = m_base.predict_proba(X_base[cal_idx])[:, 1]
        p_te_base = m_base.predict_proba(X_base[te_idx])[:, 1]

        # 2. Rich trajectory LogReg
        m_lr = _make_logreg()
        m_lr.fit(X_rich[fit_idx], y[fit_idx])
        p_ca_lr = m_lr.predict_proba(X_rich[cal_idx])[:, 1]
        p_te_lr = m_lr.predict_proba(X_rich[te_idx])[:, 1]

        # 3. Rich trajectory HGB
        m_hgb = _make_hgb()
        m_hgb.fit(X_rich[fit_idx], y[fit_idx])
        p_ca_hgb = m_hgb.predict_proba(X_rich[cal_idx])[:, 1]
        p_te_hgb = m_hgb.predict_proba(X_rich[te_idx])[:, 1]

        # 4. Soft ensemble (0.85 HGB + 0.15 LogReg)
        p_ca_ens = 0.85 * p_ca_hgb + 0.15 * p_ca_lr
        p_te_ens = 0.85 * p_te_hgb + 0.15 * p_te_lr

        fold_preds = {
            "baseline_3feat_hgb": (p_ca_base, p_te_base),
            "cgm_trajectory_logreg": (p_ca_lr, p_te_lr),
            "cgm_trajectory_hgb": (p_ca_hgb, p_te_hgb),
            "cgm_trajectory_ensemble": (p_ca_ens, p_te_ens),
        }
        for name, (p_ca, p_te) in fold_preds.items():
            oof_scores[name][te_idx] = p_te
            for mode, beta in [("high_precision", 0.5), ("balanced", 1.0), ("high_recall", 1.5)]:
                th = select_fbeta_threshold(y[cal_idx], p_ca, beta=beta)
                oof_thresholds[name][mode][te_idx] = th

    results: dict = {}
    unique_pids = sorted(events_by_pid.keys())
    for name, scores in oof_scores.items():
        # Evaluate using fold-calibrated balanced threshold (median across OOF for summary + exact per-row OOF)
        th_bal = oof_thresholds[name]["balanced"]
        th_hp = oof_thresholds[name]["high_precision"]
        th_hr = oof_thresholds[name]["high_recall"]

        # Exact OOF binary metrics using each fold's own inner-calibrated threshold
        def _oof_summary(mask: np.ndarray, th_arr: np.ndarray) -> dict:
            yt = y[mask]
            sc = scores[mask]
            preds = sc >= th_arr[mask]
            tn, fp, fn, tp = confusion_matrix(yt, preds).ravel()
            m_len = int(len(yt))
            return {
                "windows": m_len,
                "positives": int(np.sum(yt)),
                "tp": int(tp),
                "fp": int(fp),
                "fn": int(fn),
                "tn": int(tn),
                "accuracy": round(float(accuracy_score(yt, preds)), 5),
                "roc_auc": round(float(roc_auc_score(yt, sc)), 5),
                "pr_auc": round(float(average_precision_score(yt, sc)), 5),
                "precision": round(float(precision_score(yt, preds, zero_division=0)), 5),
                "recall": round(float(recall_score(yt, preds, zero_division=0)), 5),
                "f1": round(float(f1_score(yt, preds, zero_division=0)), 5),
                "fpr": round(float(fp / max(1, fp + tn)), 5),
                "fnr": round(float(fn / max(1, fn + tp)), 5),
                "false_positives_per_24h": round(float(fp * 96.0 / max(1, m_len)), 3),
                "false_positives_per_9h": round(float(fp * 36.0 / max(1, m_len)), 3),
                "median_threshold": round(float(np.median(th_arr[mask])), 5),
            }

        all_mask = np.ones(n, dtype=bool)
        uom_mask = np.array([p.startswith("UOM_") for p in groups])
        bris_mask = np.array([p.startswith("BRIS_") for p in groups])

        # Chronological episode replay using balanced OOF threshold
        part_replays = []
        for pid in unique_pids:
            pmask = groups == pid
            rep = replay_participant_predictions(
                participant_id=pid,
                window_ts=ts[pmask],
                window_scores=scores[pmask],
                window_thresholds=th_bal[pmask],
                window_event_ids=ev_ids[pmask],
                monitored_intervals=intervals_by_pid[pid],
                events=events_by_pid[pid],
                cadence_sec=CADENCE_MIN * 60,
                horizon_sec=HORIZON_MIN * 60,
                unit_hours=24.0,
            )
            part_replays.append(rep)
        ep_replay = aggregate_replay_reports(part_replays, unit_hours=24.0)
        # Drop verbose per_participant list from summary or keep compact
        ep_replay_compact = {k: v for k, v in ep_replay.items() if k != "per_participant"}

        results[name] = {
            "all_day": {
                "high_precision": _oof_summary(all_mask, th_hp),
                "balanced": _oof_summary(all_mask, th_bal),
                "high_recall": _oof_summary(all_mask, th_hr),
            },
            "overnight": {
                "high_precision": _oof_summary(is_night, th_hp),
                "balanced": _oof_summary(is_night, th_bal),
                "high_recall": _oof_summary(is_night, th_hr),
            },
            "by_cohort_balanced": {
                "manchester_t1d_uom": _oof_summary(uom_mask, th_bal) if np.any(uom_mask) else None,
                "brist1d_open": _oof_summary(bris_mask, th_bal) if np.any(bris_mask) else None,
            },
            "episode_replay_24h_balanced": ep_replay_compact,
        }

    # Fit final production models on all 37 participants & export calibrated thresholds from OOF
    final_hgb = _make_hgb()
    final_hgb.fit(X_rich, y)
    final_lr = _make_logreg()
    final_lr.fit(X_rich, y)

    ens_oof = oof_scores["cgm_trajectory_ensemble"]
    final_thresholds = {
        "high_precision": round(select_fbeta_threshold(y, ens_oof, beta=0.5), 6),
        "balanced": round(select_fbeta_threshold(y, ens_oof, beta=1.0), 6),
        "high_recall": round(select_fbeta_threshold(y, ens_oof, beta=1.5), 6),
    }

    model_bundle = {
        "model_id": "cgm_hypoglycemia_trajectory_v1",
        "hgb_model": final_hgb,
        "logreg_model": final_lr,
        "ensemble_weights": {"hgb": 0.85, "logreg": 0.15},
        "feature_names": FEATURE_COLS,
        "cadence_min": CADENCE_MIN,
        "horizon_min": HORIZON_MIN,
        "hypo_threshold_mmol_l": HYPO_THRESHOLD_MMOL_L,
        "thresholds": final_thresholds,
        "default_threshold": final_thresholds["balanced"],
        "release_status": "DISABLED_UNVALIDATED_OFFLINE_ONLY",
    }
    joblib_path = out_dir / "cgm_hypoglycemia_v1.joblib"
    joblib.dump(model_bundle, joblib_path)

    report = {
        "model_id": "cgm_hypoglycemia_trajectory_v1",
        "datasets": {
            "manchester_t1d_uom_pids": int(sum(p.startswith("UOM_") for p in unique_pids)),
            "brist1d_open_pids": int(sum(p.startswith("BRIS_") for p in unique_pids)),
            "total_participants": len(unique_pids),
            "total_windows": int(n),
            "overnight_windows": int(np.sum(is_night)),
            "positive_windows": int(np.sum(y)),
            "overnight_positive_windows": int(np.sum(y & is_night)),
            "base_positive_rate": round(float(np.mean(y)), 5),
        },
        "feature_names": FEATURE_COLS,
        "calibrated_thresholds": final_thresholds,
        "results": results,
    }
    eval_path = out_dir / "evaluation.json"
    eval_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Write concise model card
    ens = results["cgm_trajectory_ensemble"]
    base = results["baseline_3feat_hgb"]
    card_lines = [
        "# Model Card: `cgm_hypoglycemia_trajectory_v1`",
        "",
        f"- **Cohorts:** Manchester T1D-UOM (`{report['datasets']['manchester_t1d_uom_pids']}` participants) + BrisT1D-Open (`{report['datasets']['brist1d_open_pids']}` participants) = **`{report['datasets']['total_participants']}` participants**",
        f"- **Windows:** `{report['datasets']['total_windows']:,}` all-day 15-min windows (`{report['datasets']['positive_windows']:,}` positive 30-min onset windows; base rate `{report['datasets']['base_positive_rate']:.4%}`)",
        f"- **Target:** Glucose `< 3.9 mmol/L` (`70 mg/dL`) within next `30 min` given current `bg >= 3.9 mmol/L`",
        f"- **Calibrated Thresholds (Ensemble `0.85 * HistGBM + 0.15 * LogReg`):** `balanced = {final_thresholds['balanced']}`, `high_precision = {final_thresholds['high_precision']}`, `high_recall = {final_thresholds['high_recall']}`",
        "",
        "## 5-Fold Out-of-Fold Evaluation (All 37 Participants)",
        "",
        "| Model & Operating Point | Accuracy | ROC-AUC | PR-AUC | TP | FP | FN | Precision | Recall | F1 | FP / 24h |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, row in [
        ("Baseline 3-feat (`balanced`)", base["all_day"]["balanced"]),
        ("Ensemble 42-feat (`high_precision`)", ens["all_day"]["high_precision"]),
        ("Ensemble 42-feat (`balanced`)", ens["all_day"]["balanced"]),
        ("Ensemble 42-feat (`high_recall`)", ens["all_day"]["high_recall"]),
        ("Overnight Ensemble (`balanced`)", ens["overnight"]["balanced"]),
    ]:
        card_lines.append(
            f"| {label} | {row['accuracy']:.4f} | {row['roc_auc']:.4f} | {row['pr_auc']:.4f} | "
            f"{row['tp']} | {row['fp']} | {row['fn']} | {row['precision']:.3f} | {row['recall']:.3f} | "
            f"{row['f1']:.3f} | {row['false_positives_per_24h']:.2f} |"
        )
    ep = ens["episode_replay_24h_balanced"]
    card_lines.extend(
        [
            "",
            "## Chronological 24h Episode Replay (`cgm_trajectory_ensemble`, `balanced`)",
            f"- **Eligible Episodes:** `{ep['eligible_episodes']}`",
            f"- **Episodes Warned Before Onset (Local):** `{ep['episodes_warned_local']}` (`{ep['episode_sensitivity_local']:.1%}`)",
            f"- **False Local Warnings / 24h:** `{ep['false_local_warnings_per_unit_hours']}`",
            f"- **Median Lead Time:** `{ep['lead_time_local_sec']['median_sec']} s`" if ep.get("lead_time_local_sec") else "- **Median Lead Time:** N/A",
            "",
            "## Note",
            "- Requires live CGM input; **not** compatible with the CGM-free ESP32-S3 wristband standalone mode (`nocturnal_low_glucose_wrist_hr_time_v2`).",
        ]
    )
    (out_dir / "cgm_hypoglycemia_v1.md").write_text("\n".join(card_lines) + "\n", encoding="utf-8")

    print(json.dumps(report["datasets"], indent=2))
    print("\n=== 5-Fold OOF Summary (Ensemble vs Baseline) ===")
    for k in ("baseline_3feat_hgb", "cgm_trajectory_logreg", "cgm_trajectory_hgb", "cgm_trajectory_ensemble"):
        r = results[k]["all_day"]["balanced"]
        rn = results[k]["overnight"]["balanced"]
        ep_r = results[k]["episode_replay_24h_balanced"]
        print(
            f"{k:26s} | All-day: Acc={r['accuracy']:.4f} ROC={r['roc_auc']:.4f} PR={r['pr_auc']:.4f} "
            f"TP={r['tp']} FP={r['fp']} FN={r['fn']} Prec={r['precision']:.3f} Rec={r['recall']:.3f} F1={r['f1']:.3f} | "
            f"Night: Acc={rn['accuracy']:.4f} F1={rn['f1']:.3f} | EpHit={ep_r['episodes_warned_local']}/{ep_r['eligible_episodes']} ({ep_r['episode_sensitivity_local']:.1%})"
        )
    return report


if __name__ == "__main__":
    run_training()
