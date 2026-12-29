"""Train & evaluate seizure forecasting models v2 on My Seizure Gauge (Steps 2-4).

Fixes implemented:
- Uses v2 manifest-validated cache (ml/cache/v2/).
- Uses nested participant-grouped outer CV + inner participant-separated tie-safe calibration.
- Replaces skipped single-class fold zeros with explicit NaN / unavailable accounting.
- Replays chronological device warnings/escalations per seizure onset and reports 24h exposure.
- Preserves v1 baseline artifacts and writes v2 artifacts under ml/artifacts/v2/.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ml.datasets.my_seizure_gauge import (
    MAYO_PARTICIPANTS,
    SEIZURE_ONLY_PARTICIPANTS,
    load_or_build_mayo_v2_cache,
    load_seizure_times,
)
from ml.eval_utils import nested_group_cv_evaluate, select_tie_safe_threshold, window_metrics
from ml.replay import aggregate_replay_reports, merge_intervals, replay_participant_predictions

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_V1_PATH = ROOT / "ml" / "artifacts" / "seizure_forecast_wrist_v1.json"
ARTIFACT_V2_DIR = ROOT / "ml" / "artifacts" / "v2"
CACHE_V2_DIR = ROOT / "ml" / "cache" / "v2"

FEATURE_NAMES = [
    "hr_mean_1m",
    "hr_std_1m",
    "hr_mean_5m",
    "hr_std_5m",
    "hr_trend_5m",
    "hr_mean_15m",
    "hr_std_15m",
    "hr_delta_1m_15m",
    "acc_enmo_mean_1m",
    "acc_enmo_mean_5m",
    "acc_enmo_std_5m",
    "acc_enmo_delta_1m_5m",
    "valid_hr_coverage_15m",
]

ACTIVITY_INDICES = [8, 9, 10, 11]
HR_ONLY_INDICES = [0, 1, 2, 3, 4, 5, 6, 7, 12]
FULL_INDICES = list(range(len(FEATURE_NAMES)))


def _build_seizure_events(data: dict) -> tuple[list[dict], list[tuple[int, int]]]:
    all_sz = [int(x) for x in data["all_seizures"].tolist()]
    matched_set = {int(x) for x in data["matched_seizures"].tolist() if int(x) > 0}
    sess_intervals = [(int(a), int(b)) for a, b in data["session_intervals"].tolist()]
    mon_intervals = [(int(a), int(b)) for a, b in data["monitored_intervals"].tolist()]

    events = []
    for idx, sz_ts in enumerate(all_sz, start=1):
        in_sess = any(a <= sz_ts <= b for a, b in sess_intervals)
        eligible = sz_ts in matched_set
        events.append(
            {
                "event_id": sz_ts,  # unique unix timestamp per seizure for this participant
                "onset_ts": sz_ts,
                "eligible": eligible,
                "missed_during_abstention": in_sess and (not eligible),
            }
        )
    return events, mon_intervals


def run_training(force_rebuild_cache: bool = False) -> dict:
    ARTIFACT_V2_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_V2_DIR.mkdir(parents=True, exist_ok=True)

    X_all, y_all, g_all, ts_all, sz_all = [], [], [], [], []
    per_part_data: dict[str, dict] = {}
    participant_hours: dict[str, float] = {}
    inventories = []

    for pid in MAYO_PARTICIPANTS:
        print(f"Loading/building Mayo v2 cache for {pid} ...")
        d = load_or_build_mayo_v2_cache(pid, CACHE_V2_DIR, force_rebuild=force_rebuild_cache)
        per_part_data[pid] = d
        inv = d["inventory"]
        inventories.append(inv)
        participant_hours[pid] = float(inv["monitored_eligible_hours"])

        if d["X"].shape[0] > 0:
            X_all.append(d["X"])
            y_all.append(d["y"])
            g_all.extend([pid] * d["X"].shape[0])
            ts_all.append(d["ts"])
            sz_all.append(d["matched_seizures"])

    for pid in SEIZURE_ONLY_PARTICIPANTS:
        sz = load_seizure_times(pid)
        inventories.append(
            {
                "participant_id": pid,
                "has_wearable": False,
                "session_count": 0,
                "total_seizures": len(sz),
                "seizures_in_session": 0,
                "seizures_with_15m_history": 0,
                "wearable_hours": 0.0,
                "monitored_eligible_hours": 0.0,
                "channels_present": [],
            }
        )

    X = np.vstack(X_all)
    y = np.concatenate(y_all)
    groups = np.array(g_all)
    ts = np.concatenate(ts_all)
    matched_sz = np.concatenate(sz_all)

    models_spec = {
        "baseline_constant_rate": ("constant", None),
        "logreg_activity_only": ("logreg", ACTIVITY_INDICES),
        "logreg_hr_only": ("logreg", HR_ONLY_INDICES),
        "logreg_hr_plus_activity": ("logreg", FULL_INDICES),
        "tree_depth3_hr_plus_activity": ("tree", FULL_INDICES),
    }

    nested = nested_group_cv_evaluate(
        X=X,
        y=y,
        groups=groups,
        participant_hours=participant_hours,
        models_spec=models_spec,
        unit_hours=24.0,
        max_fp_per_unit_hours=2.0,
        n_outer_splits=4,
        c_reg=0.2,
    )

    model_reports = {}
    for m_name, m_res in nested["models"].items():
        scores = m_res["oof_scores"]
        thresholds = m_res["oof_thresholds"]
        win_m = window_metrics(y, scores, thresholds)

        part_replays = []
        for pid in MAYO_PARTICIPANTS:
            pd = per_part_data[pid]
            events, mon_intervals = _build_seizure_events(pd)
            mask = groups == pid
            rep = replay_participant_predictions(
                participant_id=pid,
                window_ts=ts[mask],
                window_scores=scores[mask],
                window_thresholds=thresholds[mask],
                window_event_ids=matched_sz[mask],
                monitored_intervals=mon_intervals,
                events=events,
                cadence_sec=60,
                horizon_sec=180,
                unit_hours=24.0,
            )
            part_replays.append(rep)

        ep_replay = aggregate_replay_reports(part_replays, unit_hours=24.0)
        model_reports[m_name] = {
            "window_metrics": win_m,
            "episode_replay": ep_replay,
            "fold_records": m_res["fold_records"],
            "skipped_outer_folds": m_res["skipped_outer_folds"],
            "skipped_inner_folds": m_res["skipped_inner_folds"],
        }

    # Fit final regularized logistic regression
    final_scaler = StandardScaler()
    X_full_s = final_scaler.fit_transform(X)
    final_clf = LogisticRegression(C=0.2, max_iter=400, class_weight="balanced", random_state=42)
    final_clf.fit(X_full_s, y)

    hr_act_oof = nested["models"]["logreg_hr_plus_activity"]
    cal_res_global = select_tie_safe_threshold(
        y_cal=y,
        scores_cal=hr_act_oof["oof_scores"],
        monitored_hours_cal=sum(participant_hours.values()),
        max_fp_per_unit_hours=2.0,
        unit_hours=24.0,
    )

    artifact = {
        "model_id": "seizure_forecast_wrist_v2",
        "dataset": "My Seizure Gauge (Zenodo record 17380899, 8 Mayo wearable archives + 3 seizure-times-only)",
        "parser_version": "my_seizure_gauge_v2",
        "feature_schema_version": 2,
        "variant": "wrist_sensors_only",
        "release_status": "DISABLED_UNVALIDATED_OFFLINE_ONLY",
        "requires_clinical_validation": True,
        "intended_cohort": "Patients with refractory epilepsy wearing wrist PPG/ACC (retrospective Empatica E4 cohort)",
        "cadence_sec": 60,
        "horizon_min_range": [1, 3],
        "min_valid_hr_coverage_15m": 0.70,
        "feature_names": FEATURE_NAMES,
        "scaler_mean": [round(float(v), 6) for v in final_scaler.mean_],
        "scaler_scale": [round(float(v), 6) for v in final_scaler.scale_],
        "weights": [round(float(v), 6) for v in final_clf.coef_[0]],
        "intercept": round(float(final_clf.intercept_[0]), 6),
        "probability_threshold": cal_res_global["threshold"],
        "threshold_calibration_summary": cal_res_global,
        "dataset_summary": {
            "wearable_participants": len(MAYO_PARTICIPANTS),
            "seizure_times_only_participants": len(SEIZURE_ONLY_PARTICIPANTS),
            "total_eligible_minutes": int(len(y)),
            "total_monitored_hours": round(sum(participant_hours.values()), 2),
            "total_positive_horizon_bins": int(np.sum(y)),
            "base_positive_rate": round(float(np.mean(y)), 6),
        },
        "outer_fold_assignments": nested["outer_assignments"],
        "nested_cv_comparison": model_reports,
        "participant_inventories": inventories,
        "limitations": [
            "Trained on Empatica E4 BVP-derived 1 Hz HR and 32 Hz ACC; transfer to ESP32 MAX30102 + MPU6050 is unverified.",
            "Short 1-3 minute forecast minus 30s cancel window and ~15s relay means caregiver arrival is after onset for <=45s lead times.",
            "Autonomous medical escalation remains disabled until release-owner targets and clinical validation are met.",
        ],
    }

    out_path = ARTIFACT_V2_DIR / "seizure_forecast_wrist_v2.json"
    out_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    print("My Seizure Gauge v2 Summary:", json.dumps(artifact["dataset_summary"], indent=2))
    for m_name, mr in model_reports.items():
        wm = mr["window_metrics"]
        er = mr["episode_replay"]
        print(
            f"  {m_name}: win_ROC={wm['window_roc_auc']} ep_sens_local={er['episode_sensitivity_local']} "
            f"({er['episodes_warned_local']}/{er['eligible_episodes']}) "
            f"ep_sens_cg={er['episode_sensitivity_caregiver']} false_warn/24h={er['false_local_warnings_per_unit_hours']}"
        )
    return artifact


if __name__ == "__main__":
    run_training()
