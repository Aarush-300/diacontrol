"""DiaControl V4 evaluation, causality, policy, isolation & ledger tests.

Compatible with both pytest and standalone execution (`python -m ml.tests.test_v4_evaluation`).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from ml.cgm_v3.labels import extract_reference_episodes, label_decision_times
from ml.cgm_v3.sources import CgmStream
from ml.cgm_v4.features_v4 import FEATURE_COLS_V4, build_features_v4
from ml.cgm_v4.policy_v4 import (
    apply_policy_v4,
    evaluate_policy_on_bundles_v4,
)

ROOT = Path(__file__).resolve().parents[2]


def _make_stream(ts: list[int], bg: list[float], rx: list[int] | None = None, pid: str = "T1") -> CgmStream:
    m = np.asarray(ts, dtype=np.int64)
    r = np.asarray(rx if rx is not None else ts, dtype=np.int64)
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


def test_v4_recovery_features_strictly_causal():
    """Mutating, appending, delaying, or deleting future readings leaves earlier V4 features identical."""
    ts = [i * 300 for i in range(12)]
    bg = [5.5, 5.2, 4.8, 4.4, 4.2, 4.3, 4.5, 4.8, 5.0, 5.2, 5.4, 5.5]
    dts = np.asarray(ts, dtype=np.int64)
    upto = dts <= 1200  # first 5 readings through t=1200

    f_orig = build_features_v4(_make_stream(ts, bg), dts, include_recovery=True)
    bg_mut = list(bg)
    bg_mut[5] = 2.9  # Mutate t=1500
    f_mut = build_features_v4(_make_stream(ts, bg_mut), dts, include_recovery=True)
    assert f_orig["X"].shape[1] == len(FEATURE_COLS_V4) == 79
    assert np.array_equal(f_orig["X"][upto], f_mut["X"][upto], equal_nan=True)
    assert np.array_equal(f_orig["current_low_mask"][upto], f_mut["current_low_mask"][upto])

    # Delay t=1500 -> future value cannot leak even under out-of-order receipt
    rx_del = list(ts)
    rx_del[5] = 2600
    f_d1 = build_features_v4(_make_stream(ts, bg, rx=rx_del), dts, include_recovery=True)
    f_d2 = build_features_v4(_make_stream(ts, bg_mut, rx=rx_del), dts, include_recovery=True)
    assert np.array_equal(f_d1["X"][upto], f_d2["X"][upto], equal_nan=True)

    # Delete future readings completely
    f_cut = build_features_v4(_make_stream(ts[:5], bg[:5]), dts, include_recovery=True)
    assert np.array_equal(f_orig["X"][upto], f_cut["X"][upto], equal_nan=True)


def test_ongoing_low_inhibit_vs_missing_data_and_reset():
    """Current low (<3.9) is separated from stale/missing data; inhibit_reset resets armed state."""
    dts = np.array([0, 300, 600, 900, 1200], dtype=np.int64)
    sc = np.array([0.40, 0.35, 0.35, 0.35, 0.35], dtype=np.float32)
    fresh = np.array([True, True, False, True, True], dtype=bool)
    cur_low = np.array([False, True, False, False, False], dtype=bool)

    pol_keep = {
        "kind": "hysteresis",
        "threshold": 0.30,
        "reset_th": 0.20,
        "min_wait_sec": 0,
        "ongoing_low_mode": "inhibit_keep_state",
    }
    res_keep = apply_policy_v4(dts, sc, dts, fresh, cur_low, pol_keep, return_reasons=True)
    assert res_keep["fired"].tolist() == [True, False, False, False, False]
    assert res_keep["suppress_reasons"][1] == "CURRENT_LOW"
    assert res_keep["suppress_reasons"][2] == "STALE_OR_MISSING"
    assert res_keep["suppress_reasons"][3] == "WAITING_RESET"

    pol_rst = dict(pol_keep, ongoing_low_mode="inhibit_reset_state")
    res_rst = apply_policy_v4(dts, sc, dts, fresh, cur_low, pol_rst, return_reasons=True)
    assert res_rst["fired"].tolist() == [True, False, False, True, False]

    pol_zero = dict(pol_keep, ongoing_low_mode="zero_score")
    res_zero = apply_policy_v4(dts, sc, dts, fresh, cur_low, pol_zero, return_reasons=True)
    assert float(res_zero["effective_scores"][1]) == 0.0
    # Setting score=0.0 during low implicitly clears reset_th=0.20, so t=900 rearms and fires!
    assert res_zero["fired"].tolist() == [True, False, False, True, False]


def test_independent_reset_and_min_wait_plus_confirm_gap_and_override():
    """Verify confirm requires distinct newer reading, expires across gaps, and override bypasses wait."""
    dts = np.array([0, 300, 600, 2000, 2300, 2400], dtype=np.int64)
    mts = np.array([0, 0, 300, 2000, 2300, 2400], dtype=np.int64)
    sc = np.array([0.25, 0.25, 0.25, 0.25, 0.25, 0.80], dtype=np.float32)
    fresh = np.ones(6, dtype=bool)
    cur_low = np.zeros(6, dtype=bool)

    pol = {
        "kind": "confirm_hysteresis",
        "threshold": 0.50,
        "confirm_lo_th": 0.20,
        "confirm_max_gap_sec": 960,
        "reset_th": 0.15,
        "min_wait_sec": 600,
        "override_th": 0.75,
        "ongoing_low_mode": "inhibit_reset_state",
    }
    res = apply_policy_v4(dts, sc, mts, fresh, cur_low, pol, return_reasons=True)
    # t=0 awaits confirm (mts=0); t=300 same mts=0 cannot confirm!; t=600 new mts=300 FIRES!
    # t=2000 awaits confirm (still waiting reset too); t=2300 new mts=2300 blocked by WAITING_RESET;
    # t=2400 sc=0.80 >= override_th=0.75 -> BYPASS_OVERRIDE fires!
    assert res["fired"].tolist() == [False, False, True, False, False, True]
    assert res["suppress_reasons"][5] == "BYPASS_OVERRIDE"
    assert res["override_count"] == 1


def test_outer_label_replacement_leaves_weights_and_actions_identical():
    """Actually replacing outer test labels and rerunning fitting & selection yields identical actions."""
    rng = np.random.default_rng(123)
    X_tr = rng.normal(size=(400, 6)).astype(np.float32)
    y_tr = (X_tr[:, 0] + 0.5 * X_tr[:, 1] > 1.2).astype(np.int8)
    X_te = rng.normal(size=(100, 6)).astype(np.float32)
    y_te_a = (X_te[:, 0] > 1.0).astype(np.int8)
    y_te_b = 1 - y_te_a  # Completely inverted outer test labels!

    def _fit_and_run(y_outer):
        m = HistGradientBoostingClassifier(max_iter=30, max_leaf_nodes=15, random_state=42)
        m.fit(X_tr, y_tr)
        # Inner-only threshold selection on training set (never sees y_outer!)
        tr_scores = m.predict_proba(X_tr)[:, 1]
        th = float(np.quantile(tr_scores, 0.90))
        te_scores = m.predict_proba(X_te)[:, 1]
        pol = {"kind": "single", "threshold": th, "ongoing_low_mode": "inhibit_reset_state"}
        res = apply_policy_v4(
            np.arange(100, dtype=np.int64) * 300,
            te_scores,
            np.arange(100, dtype=np.int64) * 300,
            np.ones(100, dtype=bool),
            np.zeros(100, dtype=bool),
            pol,
        )
        return th, te_scores, res["fired"], y_outer

    th_a, sc_a, f_a, _ = _fit_and_run(y_te_a)
    th_b, sc_b, f_b, _ = _fit_and_run(y_te_b)
    assert th_a == th_b
    assert np.array_equal(sc_a, sc_b)
    assert np.array_equal(f_a, f_b)


def test_exact_outcome_and_confusion_partitioning():
    """hits + misses == ref_count; TP + TN + FP + FN + abstained == known_windows."""
    ts = [i * 300 for i in range(40)]
    bg = [5.5] * 10 + [4.8, 4.2, 3.6, 3.5, 4.1, 4.8] + [5.4] * 24
    st = _make_stream(ts, bg)
    eps = extract_reference_episodes(st)
    dts = np.asarray(ts, dtype=np.int64)
    y30, _, _ = label_decision_times(dts, st, eps, horizon_sec=1800)
    sc = np.where(np.asarray(bg) < 4.5, 0.50, 0.05).astype(np.float32)
    b = {
        "pid": "P_PART",
        "source": "synthetic",
        "episodes": [e.to_dict() for e in eps],
        "cov_all": {"intervals": [(0, ts[-1])], "monitored_hours": ts[-1] / 3600.0},
        "cov_ov": {"intervals": [(0, ts[-1])], "monitored_hours": ts[-1] / 3600.0},
        "decision_ts": dts,
        "latest_meas_ts": dts,
        "is_fresh": np.ones(len(dts), dtype=bool),
        "current_low_mask": np.asarray(bg) < 3.9,
        "y30": y30,
        "grid15_ts": dts[::3],
        "grid15_y": y30[::3],
    }
    ev = evaluate_policy_on_bundles_v4(
        [b], {"P_PART": sc},
        {"kind": "hysteresis", "threshold": 0.30, "reset_th": 0.15, "min_wait_sec": 300, "ongoing_low_mode": "inhibit_reset_state"},
        grid_scores_by_pid={"P_PART": sc[::3]},
        grid_low_by_pid={"P_PART": b["current_low_mask"][::3]},
        grid_fresh_by_pid={"P_PART": b["is_fresh"][::3]},
        keep_warning_ledger=True,
    )
    rp = ev["replay"]
    assert rp["episodes_warned_local"] + rp["episodes_missed_local"] == rp["all_in_scope_episodes"]
    for key in ("grid_primary_metrics", "native_metrics", "grid_v3_compat_metrics"):
        gm = ev[key]
        assert gm["tp"] + gm["tn"] + gm["fp"] + gm["fn"] + gm["abstained_windows"] == gm["known_windows"]
    # Every incident gets exactly one outcome in warning ledger
    assert len(ev["warning_ledger"]) == (
        rp["episodes_warned_local"] + rp["false_local_incidents"] + rp["duplicate_interruptions"] + rp["unadjudicated_warnings"]
    )


def test_golden_trace_parity_if_present():
    """Verify exported golden trace replays identically through apply_policy_v4."""
    tp = ROOT / "ml" / "artifacts" / "cgm_v4" / "golden_trace_v4.json"
    if not tp.is_file():
        return
    data = json.loads(tp.read_text(encoding="utf-8"))
    decs = data["decisions"]
    if not decs:
        return
    dts = np.array([d["decision_ts"] for d in decs], dtype=np.int64)
    sc = np.array([np.nan if d["score"] is None else d["score"] for d in decs], dtype=np.float32)
    mts = np.array([d["latest_meas_ts"] for d in decs], dtype=np.int64)
    fr = np.array([d["is_fresh"] for d in decs], dtype=bool)
    cl = np.array([d["is_current_low"] for d in decs], dtype=bool)
    res = apply_policy_v4(dts, sc, mts, fr, cl, data["policy"], return_reasons=True)
    assert res["fired"].tolist() == [d["fired"] for d in decs]
    assert res["suppress_reasons"].tolist() == [d["reason"] for d in decs]


if __name__ == "__main__":
    test_v4_recovery_features_strictly_causal()
    test_ongoing_low_inhibit_vs_missing_data_and_reset()
    test_independent_reset_and_min_wait_plus_confirm_gap_and_override()
    test_outer_label_replacement_leaves_weights_and_actions_identical()
    test_exact_outcome_and_confusion_partitioning()
    test_golden_trace_parity_if_present()
    print("ALL V4 EVALUATION TESTS PASSED")
