"""Train & evaluate nocturnal low-glucose risk models v2 on HUPA-UCM v1 (Steps 1-4).

Fixes implemented:
- Uses v2 observed-CGM baseline/follow-up/episode extraction (ml/cache/v2/).
- Uses nested participant-grouped CV + tie-safe firmware-precision threshold calibration.
- Uses chronological Train -> Purge -> Calibrate -> Purge -> Eval for personalized check.
- Evaluates deployable 9-feature HR+time candidate alongside offline Fitbit-step comparators.
- Replays chronological warnings/escalations per episode and reports exposure per 9 monitored hours.
- Preserves v1 baseline artifacts and writes v2 artifacts under ml/artifacts/v2/.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ml.datasets.hupa_ucm import (
    FEATURE_NAMES_HR_TIME,
    RAW_BASE,
    STEP_COMPARATOR_NAMES,
    load_or_build_hupa_v2_cache,
)
from ml.eval_utils import (
    evaluate_chronological_personalized,
    nested_group_cv_evaluate,
    select_tie_safe_threshold,
    window_metrics,
)
from ml.replay import aggregate_replay_reports, replay_participant_predictions

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_V1_PATH = ROOT / "ml" / "artifacts" / "nocturnal_low_glucose_wrist_v1.json"
ARTIFACT_V2_DIR = ROOT / "ml" / "artifacts" / "v2"
CACHE_V2_DIR = ROOT / "ml" / "cache" / "v2"

# Feature indices over concatenated [9 HR+time, 3 offline steps] = 12 cols
TIME_ONLY_IDX = [7, 8]
HR_ONLY_IDX = [0, 1, 2, 3, 4, 5, 6]
HR_TIME_IDX = list(range(9))  # Deployable firmware candidate
STEPS_TIME_OFFLINE_IDX = [7, 8, 9, 10, 11]
HR_STEPS_TIME_OFFLINE_IDX = list(range(12))


def _build_participant_events(data: dict, overnight_only: bool = True, tz_offset_sec: int = 0) -> tuple[list[dict], list[tuple[int, int]]]:
    """Build reference episode inventory directly from observed episodes (independent of candidate windows)."""
    episodes = data["episodes"]
    timeline = data["timeline"]
    ep_eligible: set[int] = set()
    ep_in_abstention: set[int] = set()
    monitored_intervals: list[tuple[int, int]] = []

    for row in timeline:
        ts = int(row["ts"])
        if row["hr_covered"]:
            monitored_intervals.append((ts - 900, ts))
        ep_id = int(row["episode_id"])
        if ep_id > 0:
            if row["reason"] == "ELIGIBLE":
                ep_eligible.add(ep_id)
            elif row["reason"] == "INADEQUATE_SENSOR_COVERAGE":
                ep_in_abstention.add(ep_id)

    events = []
    for ep in episodes:
        eid = int(ep["episode_id"])
        first_ts = int(ep["first_low_ts"])
        hour = ((first_ts + int(tz_offset_sec)) % 86400) // 3600
        in_ov = hour >= 22 or hour < 7
        if overnight_only and not in_ov:
            continue
        prec_ts = ep.get("preceding_non_low_ts")
        events.append(
            {
                "event_id": eid,
                "onset_ts": first_ts,
                "scope": "overnight" if in_ov else "daytime",
                "eligible": eid in ep_eligible,
                "missed_during_abstention": (eid in ep_in_abstention) and (eid not in ep_eligible),
                "missed_no_candidate_window": (eid not in ep_eligible) and (eid not in ep_in_abstention),
                "onset_uncertain": bool(ep.get("onset_uncertain", False)),
                "preceding_non_low_to_onset_sec": (first_ts - int(prec_ts)) if prec_ts is not None else None,
            }
        )
    return events, monitored_intervals


def run_training(force_rebuild_cache: bool = False) -> dict:
    ARTIFACT_V2_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_V2_DIR.mkdir(parents=True, exist_ok=True)

    v1_inventories = {}
    if ARTIFACT_V1_PATH.exists():
        v1_art = json.loads(ARTIFACT_V1_PATH.read_text(encoding="utf-8"))
        for row in v1_art.get("participant_inventories", []):
            v1_inventories[row["participant_id"]] = row

    raw_root = RAW_BASE / "Raw_Data"
    participant_ids = sorted(p.name for p in raw_root.iterdir() if p.is_dir())

    X_all, y_all, g_all, ts_all, ep_all = [], [], [], [], []
    per_part_data: dict[str, dict] = {}
    participant_hours: dict[str, float] = {}
    before_after_table: list[dict] = []

    for pid in participant_ids:
        d = load_or_build_hupa_v2_cache(pid, CACHE_V2_DIR, force_rebuild=force_rebuild_cache)
        per_part_data[pid] = d
        inv = d["inventory"]
        participant_hours[pid] = float(inv["monitored_overnight_hours"])

        v1_row = v1_inventories.get(pid, {})
        before_after_table.append(
            {
                "participant_id": pid,
                "v1_eligible_bins": v1_row.get("eligible_overnight_bins"),
                "v1_positive_bins": v1_row.get("new_low_onset_bins"),
                "v2_unique_episodes_overnight": inv["unique_cgm_episodes_overnight"],
                "v2_eligible_bins": inv["eligible_overnight_bins"],
                "v2_positive_bins": inv["new_low_onset_bins"],
                "v2_excluded_missing_baseline": inv["excluded_missing_baseline"],
                "v2_excluded_recent_low": inv["excluded_recent_low"],
                "v2_excluded_incomplete_followup": inv["excluded_incomplete_followup"],
                "v2_excluded_inadequate_coverage": inv["excluded_inadequate_coverage"],
                "lost_all_positive_events": (v1_row.get("new_low_onset_bins", 0) or 0) > 0 and inv["new_low_onset_bins"] == 0,
            }
        )

        if d["X"].shape[0] > 0:
            X_concat = np.hstack([d["X"], d["X_steps"]])
            X_all.append(X_concat)
            y_all.append(d["y"])
            g_all.extend([pid] * d["X"].shape[0])
            ts_all.append(d["ts"])
            ep_all.append(d["episode_ids"])

    X = np.vstack(X_all)
    y = np.concatenate(y_all)
    groups = np.array(g_all)
    ts = np.concatenate(ts_all)
    ep_ids = np.concatenate(ep_all)

    models_spec = {
        "baseline_constant_rate": ("constant", None),
        "logreg_time_only": ("logreg", TIME_ONLY_IDX),
        "logreg_hr_only": ("logreg", HR_ONLY_IDX),
        "logreg_hr_plus_time_deployable": ("logreg", HR_TIME_IDX),
        "tree_depth3_hr_plus_time": ("tree", HR_TIME_IDX),
        "offline_comparator_steps_time": ("logreg", STEPS_TIME_OFFLINE_IDX),
        "offline_comparator_hr_steps_time": ("logreg", HR_STEPS_TIME_OFFLINE_IDX),
    }

    nested = nested_group_cv_evaluate(
        X=X,
        y=y,
        groups=groups,
        participant_hours=participant_hours,
        models_spec=models_spec,
        unit_hours=9.0,  # 9 monitored overnight hours
        max_fp_per_unit_hours=1.0,
        n_outer_splits=5,
        c_reg=0.25,
    )

    model_reports = {}
    for m_name, m_res in nested["models"].items():
        scores = m_res["oof_scores"]
        thresholds = m_res["oof_thresholds"]
        win_m = window_metrics(y, scores, thresholds)

        # Replay chronologically per participant
        part_replays = []
        for pid in participant_ids:
            pd = per_part_data[pid]
            events, mon_intervals = _build_participant_events(pd)
            mask = groups == pid
            rep = replay_participant_predictions(
                participant_id=pid,
                window_ts=ts[mask],
                window_scores=scores[mask],
                window_thresholds=thresholds[mask],
                window_event_ids=ep_ids[mask],
                monitored_intervals=mon_intervals,
                events=events,
                cadence_sec=900,
                horizon_sec=1800,
                unit_hours=9.0,
            )
            part_replays.append(rep)

        ep_replay = aggregate_replay_reports(part_replays, unit_hours=9.0)
        model_reports[m_name] = {
            "window_metrics": win_m,
            "episode_replay": ep_replay,
            "fold_records": m_res["fold_records"],
            "skipped_outer_folds": m_res["skipped_outer_folds"],
            "skipped_inner_folds": m_res["skipped_inner_folds"],
        }

    # Chronological personalized evaluation on deployable HR+time candidate
    personalized_eval = evaluate_chronological_personalized(
        X=X,
        y=y,
        ts=ts,
        groups=groups,
        cols=HR_TIME_IDX,
        history_sec=3600,
        horizon_sec=1800,
        unit_hours=9.0,
        max_fp_per_unit_hours=1.0,
        cadence_sec=900,
    )

    # Fit final deployable 9-feature HR+time artifact + inner-calibrated tie-safe threshold
    X_dep = X[:, HR_TIME_IDX]
    final_scaler = StandardScaler()
    X_dep_s = final_scaler.fit_transform(X_dep)
    final_clf = LogisticRegression(C=0.25, max_iter=500, class_weight="balanced", random_state=42)
    final_clf.fit(X_dep_s, y)

    dep_oof = nested["models"]["logreg_hr_plus_time_deployable"]
    cal_res_global = select_tie_safe_threshold(
        y_cal=y,
        scores_cal=dep_oof["oof_scores"],
        monitored_hours_cal=sum(participant_hours.values()),
        max_fp_per_unit_hours=1.0,
        unit_hours=9.0,
    )

    preceding_deltas = [
        ev["preceding_non_low_to_onset_sec"]
        for pid in participant_ids
        for ev in _build_participant_events(per_part_data[pid])[0]
        if ev["preceding_non_low_to_onset_sec"] is not None
    ]

    artifact = {
        "model_id": "nocturnal_low_glucose_wrist_hr_time_v2",
        "dataset": "HUPA-UCM Diabetes Dataset v1 (DOI: 10.17632/3hbcscwz44.1, CC BY 4.0)",
        "parser_version": "hupa_ucm_v2",
        "feature_schema_version": 2,
        "variant": "wrist_hr_and_schedule_only",
        "release_status": "DISABLED_UNVALIDATED_OFFLINE_ONLY",
        "requires_clinical_validation": True,
        "intended_cohort": "Adults with Type 1 Diabetes (retrospective Fitbit Ionic + FreeStyle Libre 2 cohort)",
        "cadence_sec": 900,
        "horizon_min": 30,
        "target_threshold_mg_dl": 70.0,
        "min_valid_hr_coverage_60m": 0.65,
        "feature_names": FEATURE_NAMES_HR_TIME,
        "offline_comparator_features": STEP_COMPARATOR_NAMES,
        "scaler_mean": [round(float(v), 6) for v in final_scaler.mean_],
        "scaler_scale": [round(float(v), 6) for v in final_scaler.scale_],
        "weights": [round(float(v), 6) for v in final_clf.coef_[0]],
        "intercept": round(float(final_clf.intercept_[0]), 6),
        "probability_threshold": cal_res_global["threshold"],
        "threshold_calibration_summary": cal_res_global,
        "dataset_summary": {
            "participants_total": len(participant_ids),
            "participants_with_eligible_bins": len(set(groups.tolist())),
            "total_eligible_overnight_bins": int(len(y)),
            "total_new_low_onset_bins": int(np.sum(y)),
            "total_monitored_hours": round(sum(participant_hours.values()), 2),
            "base_event_rate": round(float(np.mean(y)), 5),
            "preceding_non_low_to_first_low_median_sec": float(np.median(preceding_deltas)) if preceding_deltas else None,
        },
        "outer_fold_assignments": nested["outer_assignments"],
        "before_after_v1_vs_v2": before_after_table,
        "nested_cv_comparison": model_reports,
        "chronological_personalized_evaluation": personalized_eval,
        "limitations": [
            "Deployable model uses HR and configured overnight schedule only; Fitbit steps kept as offline comparator.",
            "Trained on Fitbit Ionic HR and FreeStyle Libre 2 CGM; hardware transfer to ESP32 MAX30102 is unverified.",
            "Does not measure blood glucose or replace CGM.",
            "Autonomous medical escalation remains disabled until release-owner sensitivity/burden targets and clinical verification are met.",
        ],
    }

    out_path = ARTIFACT_V2_DIR / "nocturnal_low_glucose_wrist_hr_time_v2.json"
    out_path.write_text(json.dumps(artifact, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")
    print("HUPA-UCM v2 Summary:", json.dumps(artifact["dataset_summary"], indent=2))
    for m_name, mr in model_reports.items():
        wm = mr["window_metrics"]
        er = mr["episode_replay"]
        print(
            f"  {m_name}: win_ROC={wm['window_roc_auc']} ep_sens_local={er['episode_sensitivity_local']} "
            f"({er['episodes_warned_local']}/{er['eligible_episodes']}) "
            f"ep_sens_cg={er['episode_sensitivity_caregiver']} false_warn/9h={er['false_local_warnings_per_unit_hours']}"
        )
    return artifact


if __name__ == "__main__":
    run_training()
