"""Tests for ML label rules, independent threshold calibration, episode replay, and Python/C++ parity (Steps 1-4)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess

import pytest
from datetime import datetime
from pathlib import Path

import numpy as np

from ml.datasets.hupa_ucm import (
    build_cgm_episodes,
    compute_hr_time_features_from_bins,
    evaluate_cgm_window_label,
    load_or_build_hupa_v2_cache,
)
from ml.datasets.my_seizure_gauge import compute_seizure_features_from_1hz, load_seizure_times
from ml.eval_utils import NO_ALERTS_THRESHOLD, nested_group_cv_evaluate, select_tie_safe_threshold
from ml.replay import aggregate_replay_reports, replay_participant_predictions
from protocol.codegen import ROOT, generate_cpp, generate_kotlin, load_json


def test_generated_protocol_files_match_spec():
    ble = load_json("ble_v1.json")
    features = load_json("feature_schemas.json")
    cpp_actual = (ROOT / "firmware" / "include" / "protocol_v1.h").read_text(encoding="utf-8")
    kt_actual = (
        ROOT / "android" / "app" / "src" / "main" / "java" / "com" / "diacontrol" / "wearable" / "protocol" / "ProtocolV1.kt"
    ).read_text(encoding="utf-8")
    assert cpp_actual == generate_cpp(ble, features)
    assert kt_actual == generate_kotlin(ble, features)


def test_step1_cgm_label_and_episode_fixtures():
    # Observed CGM timeline (unix seconds):
    # t=0: 95, t=900: 92, t=1800 (baseline at t): 85
    # t=2700 (+15m): 65 (Ep 1 start), t=3600 (+30m): 62 (Ep 1 cont),
    # t=4500: 80, t=5400: 88 (Ep 1 recovered: 2 non-low readings)
    # t=9000: 90, t=9120 (+2m after 9000): 91, then gap until t=12000 -> INCOMPLETE_FOLLOWUP at 9000
    readings = [
        (0, 95.0),
        (900, 92.0),
        (1800, 85.0),
        (2700, 65.0),
        (3600, 62.0),
        (4500, 80.0),
        (5400, 88.0),
        (9000, 90.0),
        (9120, 91.0),
        (12000, 95.0),
    ]
    eps = build_cgm_episodes("P_TEST", readings)
    assert len(eps) == 1
    assert eps[0].episode_id == 1
    assert eps[0].first_low_ts == 2700
    assert eps[0].end_low_ts == 3600

    c_t = np.array([r[0] for r in readings], dtype=np.float64)
    c_v = np.array([r[1] for r in readings], dtype=np.float32)

    # 1. Missing baseline at ts = 7500 (no reading in (6300, 7500])
    lbl, reason, _ = evaluate_cgm_window_label(c_t, c_v, eps, ts=7500)
    assert lbl is None and reason == "MISSING_BASELINE"

    # 2. Baseline exactly at t (1800) + two windows (900, 1800) pointing to same Episode 1
    lbl1, r1, ep1 = evaluate_cgm_window_label(c_t, c_v, eps, ts=900)
    lbl2, r2, ep2 = evaluate_cgm_window_label(c_t, c_v, eps, ts=1800)
    assert (lbl1, r1, ep1) == (1, "ELIGIBLE", 1)
    assert (lbl2, r2, ep2) == (1, "ELIGIBLE", 1)

    # 3. Ongoing low at ts = 2700 -> RECENT_LOW
    lbl3, r3, _ = evaluate_cgm_window_label(c_t, c_v, eps, ts=2700)
    assert lbl3 is None and r3 == "RECENT_LOW"

    # 4. Normal reading at t+2m (9120) followed by gap through t+30m -> INCOMPLETE_FOLLOWUP
    lbl4, r4, _ = evaluate_cgm_window_label(c_t, c_v, eps, ts=9000)
    assert lbl4 is None and r4 == "INCOMPLETE_FOLLOWUP"

    # 5. Confirmed negative at ts = 4500 (baseline 80 at 4500, follow-up 88 at 5400? Wait: 5400 is +15m < +20m)
    # At ts = 3900? No baseline. Add negative fixture with reading at +25m:
    neg_readings = [(0, 95.0), (900, 95.0), (1500, 96.0)]
    nt = np.array([r[0] for r in neg_readings], dtype=np.float64)
    nv = np.array([r[1] for r in neg_readings], dtype=np.float32)
    lbl5, r5, _ = evaluate_cgm_window_label(nt, nv, [], ts=0)
    assert (lbl5, r5) == (0, "ELIGIBLE")


def test_step1_versioned_cache_rebuilds_on_manifest_mismatch(tmp_path: Path):
    from ml.datasets.hupa_ucm import RAW_BASE
    if not (RAW_BASE / "Raw_Data" / "HUPA0001P").is_dir():
        pytest.skip("Requires the optional HUPA dataset")
    cache_file = tmp_path / "hupa_v2_HUPA0001P.npz"
    np.savez_compressed(cache_file, X=np.zeros((0, 9)), manifest=json.dumps({"parser_version": "old_stale_v1"}))
    rebuilt = load_or_build_hupa_v2_cache("HUPA0001P", tmp_path)
    assert rebuilt["manifest"]["parser_version"] == "hupa_ucm_v2"
    assert rebuilt["X"].shape[1] == 9
    assert rebuilt["X"].shape[0] > 0


def test_step2_nested_cv_isolation_ties_zero_budget_and_single_class():
    # Ties & zero budget tests
    y_cal = np.array([0, 0, 0, 0, 1])
    s_cal = np.array([0.8, 0.8, 0.8, 0.2, 0.9])  # 3 negatives tied at 0.8
    # Allowed FP = 1 -> admitting >= 0.8 would admit all 3 tied negatives -> must pick 0.9 or NO_ALERTS
    res = select_tie_safe_threshold(y_cal, s_cal, monitored_hours_cal=9.0, max_fp_per_unit_hours=1.0, unit_hours=9.0)
    assert res["threshold"] > 0.8
    assert res["cal_fp_at_threshold"] <= 1

    # Constant scores -> every non-empty cutoff hits all 4 negatives -> NO_ALERTS_THRESHOLD
    res_const = select_tie_safe_threshold(y_cal, np.full(5, 0.5), monitored_hours_cal=9.0, max_fp_per_unit_hours=1.0, unit_hours=9.0)
    assert res_const["threshold"] == NO_ALERTS_THRESHOLD and res_const["no_alerts_fallback"] is True

    # Zero-alert budget -> NO_ALERTS_THRESHOLD
    res_zero = select_tie_safe_threshold(y_cal, s_cal, monitored_hours_cal=9.0, max_fp_per_unit_hours=0.0, unit_hours=9.0)
    assert res_zero["threshold"] == NO_ALERTS_THRESHOLD

    # Outer test label flip invariance: changing outer test y[te] must NOT change that fold's model/threshold
    rng = np.random.default_rng(7)
    X = rng.normal(size=(120, 4)).astype(np.float32)
    groups = np.array(["P1"] * 30 + ["P2"] * 30 + ["P3"] * 30 + ["P4"] * 30)
    y1 = np.array(([0] * 25 + [1] * 5) * 4, dtype=np.int8)
    y2 = y1.copy()
    y2[:30] = 1 - y2[:30]  # Flip P1 (outer test fold) labels completely

    hrs = {"P1": 9.0, "P2": 9.0, "P3": 9.0, "P4": 9.0}
    spec = {"lr": ("logreg", [0, 1, 2, 3])}
    r1 = nested_group_cv_evaluate(X, y1, groups, hrs, spec, unit_hours=9.0, max_fp_per_unit_hours=1.0, n_outer_splits=4)
    r2 = nested_group_cv_evaluate(X, y2, groups, hrs, spec, unit_hours=9.0, max_fp_per_unit_hours=1.0, n_outer_splits=4)

    p1_mask = groups == "P1"
    assert np.allclose(r1["models"]["lr"]["oof_scores"][p1_mask], r2["models"]["lr"]["oof_scores"][p1_mask])
    assert np.allclose(r1["models"]["lr"]["oof_thresholds"][p1_mask], r2["models"]["lr"]["oof_thresholds"][p1_mask])

    # Single-class training fold -> explicit skipped fold & NaN predictions (not zeros!)
    y_single = np.array([0] * 90 + [1] * 30, dtype=np.int8)  # Only P4 has positives; when P4 is test, train is single-class
    r_sc = nested_group_cv_evaluate(X, y_single, groups, hrs, spec, unit_hours=9.0, max_fp_per_unit_hours=1.0, n_outer_splits=4)
    assert len(r_sc["models"]["lr"]["skipped_outer_folds"]) >= 1
    p4_mask = groups == "P4"
    assert np.all(np.isnan(r_sc["models"]["lr"]["oof_scores"][p4_mask]))


def test_step3_hand_calculated_episode_replay_fixture():
    # Two positive windows (t=1000, t=1060) for Episode 1 (onset_ts=1100);
    # gap between 1200..5000 adds zero exposure; late caregiver escalation arrives at 1060+45=1105 > 1100
    events = [{"event_id": 1, "onset_ts": 1100, "eligible": True, "missed_during_abstention": False}]
    # Suppose first warning fires at t=1070 (local lead = 30s, caregiver arrives at 1115 > 1100 -> LATE!)
    # and a second positive window at t=1080 is inside cooldown -> suppressed; Episode 1 counted once!
    ts = np.array([0, 60, 1070, 1080, 6000])
    scores = np.array([0.1, 0.9, 0.95, 0.99, 0.1])  # False warning at t=60, true warning at t=1070
    thresholds = np.full(5, 0.5)
    ev_ids = np.array([0, 0, 1, 1, 0])
    mon_intervals = [(0, 120), (1000, 1120), (5940, 6060)]  # Total = 120+120+120 = 360s = 0.1h

    rep = replay_participant_predictions(
        "P_FIX",
        ts,
        scores,
        thresholds,
        ev_ids,
        mon_intervals,
        events,
        cadence_sec=60,
        horizon_sec=180,
        unit_hours=24.0,
    )
    assert rep["monitored_hours"] == 0.1
    assert rep["episodes_warned_local"] == 1
    assert rep["episodes_warned_caregiver_before_onset"] == 0
    assert rep["episodes_late_caregiver_escalation"] == 1
    assert rep["false_local_warnings"] == 1
    assert rep["lead_time_local_sec"] == [30.0]


def test_step4_python_cpp_feature_parity(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("Install g++ to run firmware parity checks")
    exe = tmp_path / "parity_runner.exe"
    env = dict(os.environ, PATH=str(Path(compiler).parent) + os.pathsep + os.environ["PATH"])
    subprocess.run([compiler, "-std=c++17", "-Ifirmware/include", "firmware/test/parity_runner.cpp",
                    "firmware/src/feature_pipeline.cpp", "-o", str(exe)], cwd=ROOT, check=True, env=env)

    # Fixture A: Hypo HR-only (ACC completely offline=0!) during overnight 23:30
    bins_hr = [60.0 + 0.1 * i if (i % 7 != 0) else None for i in range(60)]
    lines = ["HYPO 23 30 1 1"]
    for v in bins_hr:
        lines.append(f"{1 if v is not None else 0} {v if v is not None else 0.0} 0 0.0")
    out = subprocess.check_output([str(exe)], env=env, input="\n".join(lines) + "\n", text=True).strip().split()
    cpp_ok = int(out[0]) == 1
    cpp_feats = np.array([float(x) for x in out[2:]], dtype=np.float32)

    py_feats = compute_hr_time_features_from_bins(datetime(2026, 1, 1, 23, 30), bins_hr)
    assert cpp_ok and py_feats is not None
    assert np.allclose(py_feats, cpp_feats, atol=1e-4)

    # Fixture B: Seizure 900s stream with missing gaps
    hr_900 = np.array([75.0 + (i % 10) * 0.3 if (i % 5 != 0) else np.nan for i in range(900)], dtype=np.float32)
    acc_900 = np.array([0.05 + (i % 4) * 0.02 for i in range(900)], dtype=np.float32)
    slines = ["SEIZURE"]
    for h, a in zip(hr_900, acc_900):
        hv = 1 if np.isfinite(h) else 0
        slines.append(f"{hv} {float(h) if hv else 0.0} 1 {float(a)} 0")
    sout = subprocess.check_output([str(exe)], env=env, input="\n".join(slines) + "\n", text=True).strip().split()
    scpp_ok = int(sout[0]) == 1
    scpp_feats = np.array([float(x) for x in sout[2:]], dtype=np.float32)
    spy_feats = compute_seizure_features_from_1hz(hr_900, acc_900)
    assert scpp_ok and spy_feats is not None
    assert np.allclose(spy_feats, scpp_feats, atol=1e-4)


def test_seizure_times_only_loaded():
    from ml.datasets.my_seizure_gauge import RAW_BASE
    if not (RAW_BASE / "SeizureTimesOnly").is_dir():
        pytest.skip("Requires optional Mayo timing annotations")
    t1219 = load_seizure_times("1219")
    assert len(t1219) == 31
    assert t1219 == sorted(t1219)


def test_exported_v2_artifacts_disabled_for_clinical_use():
    for fname, n_feats in (
        ("nocturnal_low_glucose_wrist_hr_time_v2.json", 9),
        ("seizure_forecast_wrist_v2.json", 13),
    ):
        art_path = ROOT / "ml" / "artifacts" / "v2" / fname
        if art_path.exists():
            art = json.loads(art_path.read_text(encoding="utf-8"))
            assert art["release_status"] == "DISABLED_UNVALIDATED_OFFLINE_ONLY"
            assert art["requires_clinical_validation"] is True
            assert len(art["feature_names"]) == len(art["weights"]) == n_feats
            assert "artifact_sha256" in art
