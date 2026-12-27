"""DiaControl v3 regression, causality, policy, replay, and C++/Python FSM parity tests.

Compatible with both pytest and standalone execution (`python -m ml.tests.test_v3_pipeline`).
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

from ml.cgm_v3.features import (
    FEATURE_COLS_V3,
    OnlineCgmFeatureState,
    build_causal_features_vectorized,
    generate_decision_times,
)
from ml.cgm_v3.labels import extract_reference_episodes, label_decision_times
from ml.cgm_v3.sources import CgmStream
from ml.replay import (
    COND_HYPO,
    COND_SEIZURE,
    apply_alert_policy,
    replay_and_match_v3,
    simulate_incident_controller,
)

ROOT = Path(__file__).resolve().parents[2]


def _make_stream(ts_sec: list[int], bg: list[float], receipt_sec: list[int] | None = None, pid: str = "FIX") -> CgmStream:
    m = np.asarray(ts_sec, dtype=np.int64)
    r = np.asarray(receipt_sec if receipt_sec is not None else ts_sec, dtype=np.int64)
    v = np.asarray(bg, dtype=np.float64)
    return CgmStream(
        pid=pid,
        source="synthetic",
        unit="mmol/L",
        timezone_note="UTC",
        device_info="synthetic",
        delay_assumption_sec=0,
        burst_outage_applied=False,
        meas_ts_sec=m,
        receipt_ts_sec=r,
        bg_mmol_l=v,
        session_id=np.zeros(len(m), dtype=np.int32),
        quality_flags=np.zeros(len(m), dtype=np.int32),
    )


def test_cgm_leakage_regression_fixture_0020_mutation_append_delay_delete():
    """Exact fixture from FORECAST_IMPLEMENTATION_PLAN_V3.md section 1.

    Start at midnight with 8 readings 5 min apart: 6.0 down to 5.3 mmol/L.
    Mutating 00:20 from 5.6 -> 4.2, appending future readings, delaying 00:20, or
    deleting 00:20..00:35 must leave ALL features & scores through 00:15 bit-identical.
    """
    base_ts = [i * 300 for i in range(8)]  # 00:00 .. 00:35
    base_bg = [6.0, 5.9, 5.8, 5.7, 5.6, 5.5, 5.4, 5.3]
    dec_ts = np.array([0, 300, 600, 900, 1200, 1500, 1800, 2100], dtype=np.int64)
    upto_0015 = dec_ts <= 900  # 00:00, 00:05, 00:10, 00:15

    st_orig = _make_stream(base_ts, base_bg)
    f_orig = build_causal_features_vectorized(st_orig, dec_ts)

    # 1. Mutate 00:20 from 5.6 -> 4.2
    mut_bg = list(base_bg)
    mut_bg[4] = 4.2
    f_mut = build_causal_features_vectorized(_make_stream(base_ts, mut_bg), dec_ts)
    assert np.array_equal(f_orig["X"][upto_0015], f_mut["X"][upto_0015], equal_nan=True)
    assert np.array_equal(f_orig["latest_meas_ts"][upto_0015], f_mut["latest_meas_ts"][upto_0015])
    # Verify ewma_diff at 00:15 strictly changes only when 00:20 is NOT leaked (unlike old v1 bug)
    ew_idx = FEATURE_COLS_V3.index("ewma_diff")
    assert float(f_orig["X"][3, ew_idx]) == float(f_mut["X"][3, ew_idx])
    assert float(f_orig["X"][3, ew_idx]) < 0.0  # BG dropping below prior trailing EWMA

    # 2. Append future readings
    ext_ts = base_ts + [2400, 2700, 3000]
    ext_bg = base_bg + [3.2, 3.1, 3.0]
    f_app = build_causal_features_vectorized(_make_stream(ext_ts, ext_bg), dec_ts)
    assert np.array_equal(f_orig["X"][upto_0015], f_app["X"][upto_0015], equal_nan=True)

    # 3. Delay 00:20 reading past 00:30 (out-of-order path invokes OnlineCgmFeatureState)
    del_rx = list(base_ts)
    del_rx[4] = 2000
    f_del = build_causal_features_vectorized(_make_stream(base_ts, base_bg, receipt_sec=del_rx), dec_ts)
    assert np.allclose(f_orig["X"][upto_0015], f_del["X"][upto_0015], atol=1e-6, equal_nan=True)
    # Also bit-identical against delayed-mutated 00:20 value
    f_del_mut = build_causal_features_vectorized(_make_stream(base_ts, mut_bg, receipt_sec=del_rx), dec_ts)
    assert np.array_equal(f_del["X"][upto_0015], f_del_mut["X"][upto_0015], equal_nan=True)

    # 4. Delete 00:20..00:35 completely
    f_cut = build_causal_features_vectorized(_make_stream(base_ts[:4], base_bg[:4]), dec_ts)
    assert np.array_equal(f_orig["X"][upto_0015], f_cut["X"][upto_0015], equal_nan=True)

    # 5. Online sample-by-sample vs vectorized exact parity
    state = OnlineCgmFeatureState()
    for t, v in zip(base_ts[:4], base_bg[:4]):
        state.ingest(t, v)
    online_vec, online_lm, online_fr = state.featurize(900)
    assert online_fr and online_lm == 900
    assert np.allclose(online_vec, f_orig["X"][3], atol=1e-5, equal_nan=True)


def test_hand_scored_0010_low_hit_duplicate_and_miss_fixture():
    """Exact fixture from Change 2 exit test:
    - 00:10 (t=600) low; warnings at 23:45 (t=-900) and 00:00 (t=0) -> 1 hit, 1 duplicate, 25 min lead.
    - With no prior warning, a 00:10 alert misses that onset (lead = 0, not > 0!).
    """
    ep = [{"event_id": 1, "onset_ts": 600, "preceding_non_low_ts": 300, "scope": "overnight", "eligible": True}]
    ref_cov = [(-3600, 3600)]
    dts = np.array([-900, 0, 600], dtype=np.int64)

    # Case A: warnings at 23:45 and 00:00
    sc_a = np.array([0.9, 0.9, 0.1], dtype=np.float64)
    rep_a = replay_and_match_v3(
        "P1", dts, sc_a, dts, {"kind": "single_threshold", "threshold": 0.5},
        ep, ref_cov, legal_lead_min_sec=1, legal_lead_max_sec=1800, scope="all",
    )
    assert rep_a["episodes_warned_local"] == 1
    assert rep_a["duplicate_interruptions"] == 1
    assert rep_a["false_local_incidents"] == 0
    assert rep_a["lead_time_local_sec"] == [1500.0]  # 25 minutes

    # Case B: only warning right at 00:10 -> misses onset & counts false (horizon covered)
    sc_b = np.array([0.1, 0.1, 0.9], dtype=np.float64)
    rep_b = replay_and_match_v3(
        "P1", dts, sc_b, dts, {"kind": "single_threshold", "threshold": 0.5},
        ep, ref_cov, legal_lead_min_sec=1, legal_lead_max_sec=1800, scope="all",
    )
    assert rep_b["episodes_warned_local"] == 0
    assert rep_b["episodes_missed_local"] == 1
    assert rep_b["false_local_incidents"] == 1


def test_one_to_one_matching_two_nearby_events_and_unadjudicated():
    """Single warning cannot receive credit for two same-condition episodes; missing follow-up is unadjudicated."""
    eps = [
        {"event_id": 1, "onset_ts": 1000, "preceding_non_low_ts": 700, "scope": "daytime", "eligible": True},
        {"event_id": 2, "onset_ts": 1500, "preceding_non_low_ts": 1200, "scope": "daytime", "eligible": True},
    ]
    dts = np.array([800, 5000], dtype=np.int64)
    sc = np.array([0.9, 0.9], dtype=np.float64)
    # Reference covers 0..4000 only -> warning at 5000 lacks reference follow-up -> UNADJUDICATED!
    rep = replay_and_match_v3(
        "P2", dts, sc, dts, {"kind": "single_threshold", "threshold": 0.5},
        eps, [(0, 4000)], legal_lead_min_sec=1, legal_lead_max_sec=1800,
    )
    assert rep["episodes_warned_local"] == 1  # Credited ONLY earliest episode 1
    assert rep["episodes_missed_local"] == 1
    assert rep["unadjudicated_warnings"] == 1
    assert rep["false_local_incidents"] == 0


def test_policy_confirm_requires_distinct_new_reading():
    """Repeated evaluations of the SAME measurement timestamp cannot confirm a moderate trigger."""
    dts = np.array([0, 300, 600, 900], dtype=np.int64)
    sc = np.array([0.30, 0.30, 0.30, 0.30], dtype=np.float64)
    # First three evaluations all see measurement t=0; fourth sees NEW reading t=900
    mts = np.array([0, 0, 0, 900], dtype=np.int64)
    fired, _ = apply_alert_policy(
        dts, sc, mts, {"kind": "confirm_new_reading", "threshold": 0.70, "th_lo": 0.25, "require_confirm": True}
    )
    assert fired.tolist() == [False, False, False, True]


def test_future_followup_never_erases_decision_rows():
    """Missing future reference labels mark y=-1 / INCOMPLETE_FOLLOWUP without deleting decision timestamps."""
    st = _make_stream([0, 300, 600], [5.5, 5.4, 5.3])
    dts = np.array([600], dtype=np.int64)
    eps = extract_reference_episodes(st)
    y, reason, ref_cov = label_decision_times(dts, st, eps, horizon_sec=1800)
    assert len(y) == 1
    assert int(y[0]) == -1 and reason[0] == "INCOMPLETE_FOLLOWUP" and not bool(ref_cov[0])


def test_seizure_boundaries_primary_and_secondary():
    ep = [{"event_id": 1, "onset_ts": 1000, "preceding_non_low_ts": 999, "scope": "daytime", "eligible": True}]
    # t=820 -> lead=180 (inside primary 61..180); t=940 -> lead=60 (outside primary, inside secondary 30..60)
    dts = np.array([819, 820, 940, 971], dtype=np.int64)
    sc = np.array([0.9, 0.1, 0.9, 0.1], dtype=np.float64)
    rep_p = replay_and_match_v3("S1", dts, sc, dts, {"kind": "single_threshold", "threshold": 0.5}, ep, [(0, 2000)],
                                condition_flag=COND_SEIZURE, legal_lead_min_sec=61, legal_lead_max_sec=180)
    # 819 gives lead=181 (too early -> false), 940 gives lead=60 (too late -> false)
    assert rep_p["episodes_warned_local"] == 0 and rep_p["false_local_incidents"] == 2
    rep_s = replay_and_match_v3("S1", np.array([940], dtype=np.int64), np.array([0.9]), np.array([940], dtype=np.int64),
                                {"kind": "single_threshold", "threshold": 0.5}, ep, [(0, 2000)],
                                condition_flag=COND_SEIZURE, legal_lead_min_sec=30, legal_lead_max_sec=60)
    assert rep_s["episodes_warned_local"] == 1


def test_python_cpp_fsm_trace_parity(tmp_path: Path | None = None):
    ucrt_gpp = Path(r"C:\msys64\ucrt64\bin\g++.exe")
    compiler = str(ucrt_gpp) if ucrt_gpp.is_file() else shutil.which("g++")
    if compiler is None:
        return  # Skip silently if no g++
    out_dir = tmp_path if tmp_path is not None else ROOT / "ml" / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    exe = out_dir / "fsm_trace_runner.exe"
    env = dict(os.environ, PATH=str(Path(compiler).parent) + os.pathsep + os.environ["PATH"])
    subprocess.run(
        [
            compiler, "-std=c++17", "-Ifirmware/include",
            "firmware/src/incident_fsm.cpp", "firmware/test/fsm_trace_runner.cpp",
            "-o", str(exe),
        ],
        cwd=ROOT, check=True, env=env,
    )

    trace_lines = [
        "TRIG 10 1 25000 1",     # seq 1 starts seizure at t=10 (deadline=40)
        "TRIG 20 1 28000 1",     # duplicate while active -> ignored
        "TRIG 25 2 22000 1",     # hypo joins seq 1 at offset=15s
        "TICK 40 1",             # escalates seq 1
        "RECEIPT 45 1",          # phone confirms seq 1
        "TRIG 50 2 24000 1",     # seq 2 allowed immediately (no cancel cooldown!)
        "BTN 60 1",              # cancels seq 2 at t=60 (cooldown until t=120)
        "BTN 61 0",              # release
        "TRIG 100 2 24000 1",    # suppressed during 60s cancel cooldown
        "TRIG 120 2 24000 1",    # seq 3 allowed at t=120
        "REBOOT 125 0",          # untrusted reboot -> INTERRUPTED_TIME_UNCERTAIN pending
    ]
    cpp_out = subprocess.check_output(
        [str(exe)], env=env, input="\n".join(trace_lines) + "\n", text=True
    ).strip().splitlines()
    cpp_events = [ln for ln in cpp_out if ln.startswith("EVENT ")]
    cpp_pend = [ln for ln in cpp_out if ln.startswith("PEND ")]

    py_incs, py_pend = simulate_incident_controller(
        triggers=[(10, 1, 25000, True), (20, 1, 28000, True), (25, 2, 22000, True),
                  (50, 2, 24000, True), (100, 2, 24000, True), (120, 2, 24000, True)],
        button_edges=[(60, True), (61, False)],
        reboots=[(125, False)],
        phone_receipts=[(45, 1)],
        end_ts=125,
    )
    assert len(py_incs) == 3
    assert py_incs[0].state == "PHONE_RECEIPT_CONFIRMED"
    assert py_incs[0].hypo_offset_sec == 15
    assert py_incs[1].state == "CANCELLED_LOCAL"
    assert py_incs[2].state == "INTERRUPTED_TIME_UNCERTAIN"
    assert len(py_pend) == 1
    assert len(cpp_events) == 4  # 3 starts + 1 dual-condition merge
    assert len(cpp_pend) == 1 and "seq=3 state=5" in cpp_pend[0]


if __name__ == "__main__":
    test_cgm_leakage_regression_fixture_0020_mutation_append_delay_delete()
    test_hand_scored_0010_low_hit_duplicate_and_miss_fixture()
    test_one_to_one_matching_two_nearby_events_and_unadjudicated()
    test_policy_confirm_requires_distinct_new_reading()
    test_future_followup_never_erases_decision_rows()
    test_seizure_boundaries_primary_and_secondary()
    test_python_cpp_fsm_trace_parity()
    print("ALL V3 PIPELINE TESTS PASSED")
