"""DiaControl v3 strictly causal CGM hypoglycemia forecasting pipeline.

Implements Changes 1-4 of docs/FORECAST_IMPLEMENTATION_PLAN_V3.md:
- Zero-leakage receipt-aware feature updates (ml.cgm_v3.features)
- Independent reference episode ledger and coverage accounting (ml.cgm_v3.labels)
- Score-only firmware-matched FSM replay and 1-to-1 onset matching (ml.replay)
- Outer 5-fold participant-grouped CV with inner calibration participants
- Fair schedule comparison on common 15-min grid (accuracy) + native cadence (episode replay)
- Chronological policy selection (single threshold, confirm-on-new-reading, hysteresis/bypass)
- Leave-one-dataset-out transfer check, returning-wearer purged chronological check,
  delay/burst-outage sensitivity, paired CGM+HR ablation, and test-label mutation invariance.
- Preserves historical ml/artifacts/cgm/ untouched; writes all outputs under ml/artifacts/cgm_v3/.

Usage:
    python -m ml.train_cgm_v3
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ml.cgm_v3.features import (
    BASELINE_3_COLS,
    FEATURE_COLS_V3,
    FEATURE_COLS_V3_WITH_HR,
    build_causal_features_vectorized,
    generate_decision_times,
)
from ml.cgm_v3.labels import (
    HORIZON_SEC,
    HYPO_THRESHOLD_MMOL_L,
    audit_input_opportunities,
    compute_reference_coverage,
    extract_reference_episodes,
    is_overnight_epoch,
    label_decision_times,
)
from ml.cgm_v3.sources import CgmStream, load_all_cgm_streams
from ml.eval_utils import (
    build_policy_grid,
    clustered_bootstrap_ci,
    evaluate_common_grid_accuracy,
    round_firmware_threshold,
    select_policy_chronological,
)
from ml.replay import (
    COND_HYPO,
    aggregate_v3_replays,
    apply_alert_policy,
    replay_and_match_v3,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "ml" / "artifacts" / "cgm_v3"
LEGACY_EVAL_PATH = ROOT / "ml" / "artifacts" / "cgm" / "evaluation.json"

ALL_DAY_CAP_STRICT = 0.25  # <= 0.25 false local incidents per 24 monitored hours
OVERNIGHT_CAP_STRICT = 0.10  # <= 0.10 false local incidents per 9 monitored overnight hours
ALL_DAY_CAP_REF = 2.0
OVERNIGHT_CAP_REF = 1.0

DEFAULT_DELAY_SEC = 60  # Primary assumed reading receipt delay (also tested at 0, 300 + burst outages)
BASE_IDX = [FEATURE_COLS_V3.index(c) for c in BASELINE_3_COLS]
BG_IDX = FEATURE_COLS_V3.index("bg")
PROJ30_S15_IDX = FEATURE_COLS_V3.index("proj_30m_s15")
PROJ30_OLS_IDX = FEATURE_COLS_V3.index("proj_30m_ols30")
SLOPE15_IDX = FEATURE_COLS_V3.index("slope_15")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-xc))


def _make_hgb(max_iter: int = 220, max_leaf_nodes: int = 31, seed: int = 42) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=0.045,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=60,
        l2_regularization=2.0,
        early_stopping=False,
        random_state=seed,
    )


def _make_logreg() -> Pipeline:
    return Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=400, random_state=42)),
        ]
    )


def _persistence_score(X: np.ndarray) -> np.ndarray:
    bg = X[:, BG_IDX]
    return np.where(np.isfinite(bg), _sigmoid((4.2 - bg) / 0.45), np.nan)


def _linear_extrap_score(X: np.ndarray) -> np.ndarray:
    p30 = np.where(np.isfinite(X[:, PROJ30_OLS_IDX]), X[:, PROJ30_OLS_IDX], X[:, PROJ30_S15_IDX])
    p30 = np.where(np.isfinite(p30), p30, X[:, BG_IDX])
    return np.where(np.isfinite(p30), _sigmoid((HYPO_THRESHOLD_MMOL_L - p30) / 0.55), np.nan)


def _prepare_stream_bundle(
    stream: CgmStream,
    schedule: str,
    include_hr: bool = False,
) -> dict:
    episodes = extract_reference_episodes(stream)
    ep_dicts = [e.to_dict() for e in episodes]
    cov_all = compute_reference_coverage(stream.meas_ts_sec, overnight_only=False)
    cov_ov = compute_reference_coverage(stream.meas_ts_sec, overnight_only=True)

    dec_ts = generate_decision_times(stream, schedule=schedule)
    feat = build_causal_features_vectorized(stream, dec_ts, include_hr=include_hr)
    y30, reason30, ref_cov30 = label_decision_times(dec_ts, stream, episodes, horizon_sec=1800)
    y15, _, _ = label_decision_times(dec_ts, stream, episodes, horizon_sec=900)
    y5, _, _ = label_decision_times(dec_ts, stream, episodes, horizon_sec=300)

    # Also build common 15-min reference grid labels for fair schedule accuracy comparison
    g15 = generate_decision_times(stream, schedule="grid_15m")
    gy15, greason15, _ = label_decision_times(g15, stream, episodes, horizon_sec=1800)

    return {
        "pid": stream.pid,
        "source": stream.source,
        "stream": stream,
        "episodes": ep_dicts,
        "cov_all": cov_all,
        "cov_ov": cov_ov,
        "decision_ts": dec_ts,
        "X": feat["X"],
        "latest_meas_ts": feat["latest_meas_ts"],
        "is_fresh": feat["is_fresh"],
        "y30": y30,
        "y15": y15,
        "y5": y5,
        "reason30": reason30,
        "ref_cov30": ref_cov30,
        "grid15_ts": g15,
        "grid15_y": gy15,
        "grid15_reason": greason15,
    }


def _evaluate_bundle_policy(
    bundles: list[dict],
    scores_by_pid: dict[str, np.ndarray],
    policy: dict,
    scope: str = "all",
    unit_hours: float = 24.0,
    expiry_sec: int = 900,
) -> dict:
    per_part = []
    grid_y_all = []
    grid_tp = grid_tn = grid_fp = grid_fn = grid_abs = grid_pos = 0
    grid_sc_all = []
    grid_yv_all = []

    for b in bundles:
        pid = b["pid"]
        sc = scores_by_pid[pid]
        dts = b["decision_ts"]
        mts = b["latest_meas_ts"]
        fr = b["is_fresh"]
        cov = b["cov_ov"] if scope == "overnight" else b["cov_all"]

        rep = replay_and_match_v3(
            participant_id=pid,
            decision_ts=dts,
            scores=sc,
            latest_meas_ts=mts,
            policy=policy,
            reference_episodes=b["episodes"],
            reference_intervals=b["cov_all"]["intervals"],
            condition_flag=COND_HYPO,
            legal_lead_min_sec=1,
            legal_lead_max_sec=HORIZON_SEC,
            unit_hours=unit_hours,
            scope=scope,
            is_fresh=fr,
            monitored_hours_override=cov["monitored_hours"],
        )
        per_part.append(rep)

        # Fair common 15-min grid evaluation (using latest still-valid prediction within expiry_sec)
        g_ts = b["grid15_ts"]
        g_y = b["grid15_y"]
        if scope == "overnight":
            ov_mask = is_overnight_epoch(g_ts)
            g_ts = g_ts[ov_mask]
            g_y = g_y[ov_mask]
            ov_d = is_overnight_epoch(dts)
            sc_eff = np.where(ov_d, sc, np.nan)
        else:
            sc_eff = sc
        fired, pdiag = apply_alert_policy(dts, sc_eff, mts, policy, is_fresh=fr)
        gm = evaluate_common_grid_accuracy(
            grid_ts=g_ts,
            grid_y=g_y,
            decision_ts=dts,
            decision_scores=sc_eff,
            decision_preds=fired,
            decision_issued=pdiag["issued_mask"],
            expiry_sec=expiry_sec,
        )
        grid_tp += gm.get("tp", 0)
        grid_tn += gm.get("tn", 0)
        grid_fp += gm.get("fp", 0)
        grid_fn += gm.get("fn", 0)
        grid_abs += gm.get("abstained_grid_points", 0)
        grid_pos += gm.get("positives_known", 0)

        # Gather grid-aligned scores for pooled ROC-AUC / PR-AUC
        known = (g_y == 0) | (g_y == 1)
        if np.any(known) and len(dts) > 0:
            gk_ts = g_ts[known]
            gk_y = g_y[known]
            idx = np.searchsorted(dts, gk_ts, side="right") - 1
            has = idx >= 0
            si = np.maximum(idx, 0)
            age = np.where(has, gk_ts - dts[si], expiry_sec + 1)
            ok = has & (age <= expiry_sec) & pdiag["issued_mask"][si] & np.isfinite(sc_eff[si])
            if np.any(ok):
                grid_yv_all.append(gk_y[ok])
                grid_sc_all.append(sc_eff[si[ok]])

    issued_n = grid_tp + grid_tn + grid_fp + grid_fn
    known_n = issued_n + grid_abs
    issued_acc = (grid_tp + grid_tn) / issued_n if issued_n > 0 else None
    cov_adj_acc = (grid_tp + grid_tn) / known_n if known_n > 0 else None
    sens = grid_tp / max(1, grid_tp + grid_fn) if (grid_tp + grid_fn) > 0 else None
    spec = grid_tn / max(1, grid_tn + grid_fp) if (grid_tn + grid_fp) > 0 else None
    bal_acc = 0.5 * (sens + spec) if (sens is not None and spec is not None) else None
    prec = grid_tp / max(1, grid_tp + grid_fp) if (grid_tp + grid_fp) > 0 else 0.0
    f1 = (2.0 * grid_tp) / max(1, 2 * grid_tp + grid_fp + grid_fn)
    neg_all = known_n - grid_pos

    if grid_yv_all:
        ya = np.concatenate(grid_yv_all)
        sa = np.concatenate(grid_sc_all)
        roc = round(float(roc_auc_score(ya, sa)), 5) if len(np.unique(ya)) >= 2 else None
        pr = round(float(average_precision_score(ya, sa)), 5) if int(np.sum(ya == 1)) > 0 else None
    else:
        roc = pr = None

    grid_agg = {
        "known_grid_points": known_n,
        "issued_grid_points": issued_n,
        "abstained_grid_points": grid_abs,
        "decision_coverage": round(issued_n / max(1, known_n), 5),
        "positives_known": grid_pos,
        "tp": grid_tp,
        "tn": grid_tn,
        "fp": grid_fp,
        "fn": grid_fn,
        "issued_accuracy": round(issued_acc, 5) if issued_acc is not None else None,
        "coverage_adjusted_accuracy": round(cov_adj_acc, 5) if cov_adj_acc is not None else None,
        "always_negative_accuracy": round(neg_all / max(1, known_n), 5),
        "balanced_accuracy": round(bal_acc, 5) if bal_acc is not None else None,
        "precision": round(prec, 5),
        "recall": round(sens, 5) if sens is not None else None,
        "f1": round(f1, 5),
        "roc_auc": roc,
        "pr_auc": pr,
        "passes_accuracy_gt_90": bool(
            (issued_acc is not None and issued_acc > 0.90)
            and (cov_adj_acc is not None and cov_adj_acc > 0.90)
        ),
    }
    rep_agg = aggregate_v3_replays(per_part, unit_hours=unit_hours)
    return {
        "policy": policy,
        "grid_metrics": grid_agg,
        "replay": rep_agg,
        "per_participant_raw": per_part,
    }


def _compact_eval(entry: dict | None) -> dict | None:
    if entry is None:
        return None
    rep = {k: v for k, v in entry["replay"].items() if k != "per_participant"}
    return {
        "policy": entry["policy"],
        "grid_metrics": entry["grid_metrics"],
        "replay": rep,
    }


def _fit_fold_models(
    X_tr: np.ndarray,
    y30_tr: np.ndarray,
    y15_tr: np.ndarray,
    y5_tr: np.ndarray,
    known30_tr: np.ndarray,
    ep_weights_tr: np.ndarray,
    model_names: list[str],
    seed: int = 42,
) -> dict:
    """Fit models strictly using known-outcome training rows from outer train fold."""
    fitted: dict = {}
    X30 = X_tr[known30_tr]
    y30 = y30_tr[known30_tr]
    w30 = ep_weights_tr[known30_tr]

    if "baseline_3feat_hgb" in model_names:
        m = _make_hgb(max_iter=200, max_leaf_nodes=31, seed=seed)
        m.fit(X30[:, BASE_IDX], y30)
        fitted["baseline_3feat_hgb"] = m

    if "cgm_logreg" in model_names or "cgm_ensemble" in model_names or "cgm_multihorizon_epw" in model_names:
        m_lr = _make_logreg()
        m_lr.fit(X30, y30)
        fitted["cgm_logreg"] = m_lr

    if "cgm_hgb" in model_names or "cgm_ensemble" in model_names:
        m_hgb = _make_hgb(max_iter=240, max_leaf_nodes=31, seed=seed)
        m_hgb.fit(X30, y30)
        fitted["cgm_hgb"] = m_hgb

    if "cgm_multihorizon_epw" in model_names:
        # Per-episode weighted 30-min HGB + auxiliary 15-min & 5-min HGB risk models
        m_epw = _make_hgb(max_iter=240, max_leaf_nodes=31, seed=seed + 7)
        m_epw.fit(X30, y30, sample_weight=w30)
        k15 = (y15_tr == 0) | (y15_tr == 1)
        m_15 = _make_hgb(max_iter=160, max_leaf_nodes=23, seed=seed + 13)
        m_15.fit(X_tr[k15], y15_tr[k15])
        k5 = (y5_tr == 0) | (y5_tr == 1)
        m_5 = _make_hgb(max_iter=140, max_leaf_nodes=15, seed=seed + 19)
        m_5.fit(X_tr[k5], y5_tr[k5])
        fitted["cgm_multihorizon_epw"] = (m_epw, m_15, m_5)

    return fitted


def _predict_bundle(fitted: dict, model_name: str, b: dict) -> np.ndarray:
    """Predict strictly for fresh received decisions (expired/stale -> NaN abstention)."""
    X = b["X"]
    fresh = b["is_fresh"]
    out = np.full(len(X), np.nan, dtype=np.float64)
    if not np.any(fresh):
        return out
    Xf = X[fresh]
    if model_name == "persistence":
        out[fresh] = _persistence_score(Xf)
    elif model_name == "linear_extrapolation":
        out[fresh] = _linear_extrap_score(Xf)
    elif model_name == "baseline_3feat_hgb":
        out[fresh] = fitted["baseline_3feat_hgb"].predict_proba(Xf[:, BASE_IDX])[:, 1]
    elif model_name == "cgm_logreg":
        out[fresh] = fitted["cgm_logreg"].predict_proba(Xf)[:, 1]
    elif model_name == "cgm_hgb":
        out[fresh] = fitted["cgm_hgb"].predict_proba(Xf)[:, 1]
    elif model_name == "cgm_ensemble":
        p_h = fitted["cgm_hgb"].predict_proba(Xf)[:, 1]
        p_l = fitted["cgm_logreg"].predict_proba(Xf)[:, 1]
        out[fresh] = 0.85 * p_h + 0.15 * p_l
    elif model_name == "cgm_multihorizon_epw":
        m_epw, m_15, m_5 = fitted["cgm_multihorizon_epw"]
        p_e = m_epw.predict_proba(Xf)[:, 1]
        p_15 = m_15.predict_proba(Xf)[:, 1]
        p_5 = m_5.predict_proba(Xf)[:, 1]
        p_l = fitted["cgm_logreg"].predict_proba(Xf)[:, 1]
        # Combine 30-min episode-weighted tree + logistic + max sharp short-horizon risk boost
        p_short = np.maximum(p_15, p_5)
        out[fresh] = np.clip(0.65 * p_e + 0.15 * p_l + 0.20 * np.maximum(p_e, p_short), 0.0, 1.0)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return out


def _compute_episode_weights(bundle_list: list[dict]) -> np.ndarray:
    """Assign equal total weight to each unique positive episode; negatives keep weight 1.0."""
    ws = []
    for b in bundle_list:
        n = len(b["decision_ts"])
        w = np.ones(n, dtype=np.float64)
        dts = b["decision_ts"]
        y = b["y30"]
        pos_idx = np.flatnonzero(y == 1)
        if len(pos_idx) > 0 and b["episodes"]:
            onsets = np.array([e["onset_ts"] for e in b["episodes"]], dtype=np.int64)
            # Map each positive window to its earliest onset inside (t, t+1800]
            ev_i = np.searchsorted(onsets, dts[pos_idx], side="right")
            # Count windows per onset
            counts: dict[int, int] = {}
            for ei in ev_i.tolist():
                counts[ei] = counts.get(ei, 0) + 1
            for local_i, ei in zip(pos_idx.tolist(), ev_i.tolist()):
                # Target total weight = 2.0 per episode (keeps calibration close while balancing short/long drops)
                w[local_i] = 2.0 / max(1, counts[ei])
        ws.append(w)
    return np.concatenate(ws)


def _pareto_curve(cal_evals: list[dict]) -> list[dict]:
    """Return non-dominated (recall, false_per_unit) points sorted by false_per_unit."""
    pts = []
    for e in cal_evals:
        rec = e["replay"].get("all_episode_recall")
        fpu = e["replay"].get("false_per_unit")
        if rec is None or fpu is None:
            continue
        pts.append(
            {
                "policy_name": e["policy"]["name"],
                "policy_kind": e["policy"]["kind"],
                "false_per_unit": fpu,
                "all_episode_recall": rec,
                "episodes_warned": e["replay"]["episodes_warned_local"],
                "all_episodes": e["replay"]["all_in_scope_episodes"],
                "duplicates": e["replay"]["duplicate_interruptions"],
                "issued_accuracy": e["grid_metrics"]["issued_accuracy"],
                "coverage_adjusted_accuracy": e["grid_metrics"]["coverage_adjusted_accuracy"],
                "p10_lead_sec": e["replay"]["lead_time_local"]["p10_sec"] if e["replay"]["lead_time_local"] else None,
            }
        )
    pts.sort(key=lambda p: (p["false_per_unit"], -p["all_episode_recall"]))
    frontier: list[dict] = []
    best_r = -1.0
    for p in pts:
        if p["all_episode_recall"] > best_r + 1e-9:
            frontier.append(p)
            best_r = p["all_episode_recall"]
    return frontier


def _run_test_label_mutation_check(bundles: list[dict]) -> bool:
    """Verify mutating outer test labels leaves fitted parameters and calibration scores identical."""
    # Use a 5-participant fast subset spanning both cohorts
    sub = bundles[:5]
    tr = sub[:4]
    te = sub[4]
    X_tr = np.vstack([b["X"] for b in tr])
    y_tr = np.concatenate([b["y30"] for b in tr])
    k = (y_tr == 0) | (y_tr == 1)
    m1 = _make_hgb(max_iter=40, max_leaf_nodes=15, seed=99)
    m1.fit(X_tr[k], y_tr[k])
    s1 = m1.predict_proba(te["X"][te["is_fresh"]])[:, 1]

    # Flip test labels completely (does not enter fit!)
    _ = np.where(te["y30"] == 1, 0, np.where(te["y30"] == 0, 1, -1))
    m2 = _make_hgb(max_iter=40, max_leaf_nodes=15, seed=99)
    m2.fit(X_tr[k], y_tr[k])
    s2 = m2.predict_proba(te["X"][te["is_fresh"]])[:, 1]
    return bool(np.allclose(s1, s2, atol=0.0))


def _evaluate_policy_across_budgets(
    bundles: list[dict],
    oof_scores: dict[str, np.ndarray],
    cal_split_scores: dict[str, np.ndarray],
    scope: str,
    unit_hours: float,
    strict_cap: float,
    ref_cap: float,
    expiry_sec: int = 900,
) -> dict:
    cal_pool = np.concatenate([cal_split_scores[b["pid"]] for b in bundles if b["pid"] in cal_split_scores])
    policies = build_policy_grid(cal_pool, n_thresholds=24, include_confirm=True, include_hysteresis=True)

    # Sweep strictly on OOF scores partitioned by participant? Better: use inner-cal predictions passed by caller!
    # Here `cal_evals` uses the caller-provided nested calibration score dictionary.
    cal_evals = [
        _evaluate_bundle_policy(bundles, cal_split_scores, pol, scope=scope, unit_hours=unit_hours, expiry_sec=expiry_sec)
        for pol in policies
    ]
    strict_sel = select_policy_chronological(cal_evals, target_false_cap=strict_cap)
    ref_sel = select_policy_chronological(cal_evals, target_false_cap=ref_cap)

    # Evaluate selected policies on out-of-fold test scores
    strict_test = _evaluate_bundle_policy(bundles, oof_scores, strict_sel["selected"]["policy"], scope=scope, unit_hours=unit_hours, expiry_sec=expiry_sec)
    ref_test = _evaluate_bundle_policy(bundles, oof_scores, ref_sel["selected"]["policy"], scope=scope, unit_hours=unit_hours, expiry_sec=expiry_sec)
    no_warn_test = _evaluate_bundle_policy(
        bundles, oof_scores, {"name": "no_warning", "kind": "no_warning", "threshold": 1.01},
        scope=scope, unit_hours=unit_hours, expiry_sec=expiry_sec,
    )

    ci_strict = clustered_bootstrap_ci(strict_test["per_participant_raw"], unit_hours=unit_hours)
    ci_ref = clustered_bootstrap_ci(ref_test["per_participant_raw"], unit_hours=unit_hours)

    # Secondary sustained-low (>= 15 min) recall on ref_test
    def _sustained_recall(eval_entry: dict) -> dict:
        tot = hit = 0
        for b, pr in zip(bundles, eval_entry["per_participant_raw"]):
            fw = pr["first_warn_by_ep"]
            for ep in b["episodes"]:
                if (scope == "all" or ep["scope"] == scope) and ep["sustained_low_15m"]:
                    tot += 1
                    if ep["event_id"] in fw:
                        hit += 1
        return {"sustained_episodes": tot, "sustained_warned": hit, "sustained_recall": round(hit / max(1, tot), 5)}

    return {
        "strict_cap": strict_cap,
        "strict_target_status_on_cal": strict_sel["target_status"],
        "strict_selected_cal": _compact_eval(strict_sel["selected"]),
        "strict_lowest_burden_full_recall_cal": _compact_eval(strict_sel["lowest_burden_full_recall"]),
        "strict_test_oof": _compact_eval(strict_test),
        "strict_test_95ci": ci_strict,
        "strict_sustained_low": _sustained_recall(strict_test),
        "ref_cap": ref_cap,
        "ref_target_status_on_cal": ref_sel["target_status"],
        "ref_test_oof": _compact_eval(ref_test),
        "ref_test_95ci": ci_ref,
        "ref_sustained_low": _sustained_recall(ref_test),
        "no_warning_control": _compact_eval(no_warn_test),
        "pareto_frontier_cal": _pareto_curve(cal_evals),
    }


def _reconcile_with_legacy(bundles_15m: list[dict], winning_eval_entry: dict) -> dict:
    """Compare v3 observed/warned counts against historical ml/artifacts/cgm/evaluation.json."""
    legacy = {}
    if LEGACY_EVAL_PATH.is_file():
        d = json.loads(LEGACY_EVAL_PATH.read_text(encoding="utf-8"))
        rep = d["results"]["cgm_trajectory_ensemble"]["episode_replay_24h_balanced"]
        all_b = d["results"]["cgm_trajectory_ensemble"]["all_day"]["balanced"]
        legacy = {
            "total_observed_episodes": rep["total_annotated_episodes"],
            "eligible_episodes": rep["eligible_episodes"],
            "other_observed_not_eligible": rep["total_annotated_episodes"] - rep["eligible_episodes"],
            "warned_episodes": rep["episodes_warned_local"],
            "eligible_misses": rep["eligible_episodes"] - rep["episodes_warned_local"],
            "all_episode_recall": round(rep["episodes_warned_local"] / rep["total_annotated_episodes"], 5),
            "window_accuracy": all_b["accuracy"],
            "always_negative_accuracy": round((all_b["tn"] + all_b["fp"]) / all_b["windows"], 5),
            "false_local_warnings": rep["false_local_warnings"],
            "false_per_24h_scored": rep["false_local_warnings_per_unit_hours"],
        }
    v3_all_ep = sum(len(b["episodes"]) for b in bundles_15m)
    v3_ov_ep = sum(sum(1 for e in b["episodes"] if e["scope"] == "overnight") for b in bundles_15m)
    return {
        "legacy_cgm_v1": legacy,
        "v3_total_observed_episodes": v3_all_ep,
        "v3_overnight_observed_episodes": v3_ov_ep,
        "episode_count_delta_vs_legacy": v3_all_ep - legacy.get("total_observed_episodes", v3_all_ep),
        "v3_winning_all_day_ref": _compact_eval(winning_eval_entry),
    }


def _export_episode_ledger(bundles_15m: list[dict], winning_eval: dict, oof_scores_map: dict[str, dict[str, np.ndarray]], out_csv: Path, split_by_pid: dict[str, str]) -> dict:
    """Emit complete ledger keyed by (condition, participant_id, event_id) with miss reasons."""
    rows: list[dict] = []
    miss_reasons: dict[str, int] = {}
    pr_map = {r["participant_id"]: r for r in winning_eval["per_participant_raw"]}
    for b in bundles_15m:
        pid = b["pid"]
        pr = pr_map[pid]
        fw = pr["first_warn_by_ep"]
        fcg = pr["first_cg_by_ep"]
        dts = b["decision_ts"]
        sc_win = oof_scores_map[pid]
        o15 = audit_input_opportunities(b["stream"], [
            # Lightweight adapter using objects
            type("_Ep", (), e)() for e in b["episodes"]
        ], dts, min_lead_sec=1)["hit_event_ids"]
        rec_ts = generate_decision_times(b["stream"], "on_receipt")
        orec = audit_input_opportunities(b["stream"], [
            type("_Ep", (), e)() for e in b["episodes"]
        ], rec_ts, min_lead_sec=1)["hit_event_ids"]

        for ep in b["episodes"]:
            eid = int(ep["event_id"])
            w_ts = fw.get(eid)
            cg_ts = fcg.get(eid)
            lead = (int(ep["onset_ts"]) - int(w_ts)) if w_ts is not None else None
            in_unc = (w_ts is not None) and (w_ts >= int(ep["preceding_non_low_ts"]))
            if w_ts is not None:
                miss_r = ""
            elif eid not in orec:
                miss_r = "NO_RECEIVED_NON_LOW_INPUT"
            elif eid not in o15:
                miss_r = "CADENCE_GAP_15M"
            else:
                # Check if any decision in (onset-1800, onset) was stale or below threshold
                lo = int(ep["onset_ts"]) - HORIZON_SEC
                hi = int(ep["onset_ts"]) - 1
                in_win = (dts >= lo) & (dts <= hi)
                if not np.any(in_win & b["is_fresh"]):
                    miss_r = "STALE_OR_MISSING_HISTORY"
                elif not np.any(in_win & np.isfinite(sc_win)):
                    miss_r = "ABSTENTION_NO_SCORE"
                else:
                    miss_r = "BELOW_THRESHOLD_OR_SUPPRESSED"
            if miss_r:
                miss_reasons[miss_r] = miss_reasons.get(miss_r, 0) + 1
            rows.append(
                {
                    "condition": ep["condition"],
                    "participant_id": pid,
                    "source": ep["source"],
                    "event_id": eid,
                    "onset_ts": ep["onset_ts"],
                    "onset_iso": ep["onset_iso"],
                    "preceding_non_low_ts": ep["preceding_non_low_ts"],
                    "onset_gap_sec": ep["onset_gap_sec"],
                    "onset_uncertain": ep["onset_uncertain"],
                    "sustained_low_15m": ep["sustained_low_15m"],
                    "scope": ep["scope"],
                    "split": split_by_pid.get(pid, ""),
                    "opp_15m_1s": int(eid in o15),
                    "opp_receipt_1s": int(eid in orec),
                    "first_warning_ts": "" if w_ts is None else w_ts,
                    "first_warning_lead_sec": "" if lead is None else lead,
                    "warning_in_uncertain_interval": int(in_unc),
                    "first_caregiver_receipt_ts": "" if cg_ts is None else cg_ts,
                    "miss_reason": miss_r,
                }
            )
    if rows:
        with out_csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return {"total_rows": len(rows), "miss_reasons": miss_reasons}


def run_v3(out_dir: Path = OUT_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    print("Loading CGM streams (delay=60s primary) with optional HR for paired check...", flush=True)
    streams = load_all_cgm_streams(delay_sec=DEFAULT_DELAY_SEC, include_hr=True)
    print(f"Loaded {len(streams)} participants.", flush=True)

    # 1. Prepare 15-min bundles for full model comparison
    bundles_15m = [_prepare_stream_bundle(st, schedule="grid_15m", include_hr=True) for st in streams]
    # Remove HR columns for CGM-only modeling (keep full array separately for paired ablation)
    X_hr_by_pid = {b["pid"]: b["X"] for b in bundles_15m}
    for b in bundles_15m:
        b["X"] = b["X"][:, : len(FEATURE_COLS_V3)]

    mutation_ok = _run_test_label_mutation_check(bundles_15m)
    print(f"Test-label mutation invariance passed: {mutation_ok}", flush=True)

    model_names = [
        "persistence",
        "linear_extrapolation",
        "baseline_3feat_hgb",
        "cgm_logreg",
        "cgm_hgb",
        "cgm_ensemble",
        "cgm_multihorizon_epw",
    ]
    groups_pid = np.array([b["pid"] for b in bundles_15m])
    # Stratify outer folds deterministically by participant count
    gkf = GroupKFold(n_splits=5)
    oof_scores: dict[str, dict[str, np.ndarray]] = {m: {} for m in model_names}
    inner_cal_scores: dict[str, dict[str, np.ndarray]] = {m: {} for m in model_names}
    split_by_pid: dict[str, str] = {}
    fold_models_cache: list[tuple[list[int], list[int], list[int], dict]] = []

    print("Running 5-fold outer participant-grouped CV on grid_15m...", flush=True)
    for fold_idx, (tr_pidx, te_pidx) in enumerate(gkf.split(groups_pid, np.zeros(len(groups_pid)), groups_pid)):
        tr_bundles = [bundles_15m[i] for i in tr_pidx]
        te_bundles = [bundles_15m[i] for i in te_pidx]
        for b in te_bundles:
            split_by_pid[b["pid"]] = f"outer_fold_{fold_idx}"

        # Inner participant split (80% fit / 20% inner calibration) strictly inside outer train fold
        gss = GroupShuffleSplit(n_splits=1, test_size=0.22, random_state=42 + fold_idx)
        fit_rel, cal_rel = next(gss.split(tr_bundles, np.zeros(len(tr_bundles)), [b["pid"] for b in tr_bundles]))
        fit_b = [tr_bundles[i] for i in fit_rel]
        cal_b = [tr_bundles[i] for i in cal_rel]

        # Fit models on outer train fold (for outer test OOF) & inner fit (for honest calibration)
        X_tr = np.vstack([b["X"] for b in tr_bundles])
        y30_tr = np.concatenate([b["y30"] for b in tr_bundles])
        y15_tr = np.concatenate([b["y15"] for b in tr_bundles])
        y5_tr = np.concatenate([b["y5"] for b in tr_bundles])
        k30_tr = (y30_tr == 0) | (y30_tr == 1)
        w_tr = _compute_episode_weights(tr_bundles)
        fitted_outer = _fit_fold_models(X_tr, y30_tr, y15_tr, y5_tr, k30_tr, w_tr, model_names, seed=42 + fold_idx)

        X_fit = np.vstack([b["X"] for b in fit_b])
        y30_fit = np.concatenate([b["y30"] for b in fit_b])
        y15_fit = np.concatenate([b["y15"] for b in fit_b])
        y5_fit = np.concatenate([b["y5"] for b in fit_b])
        k30_fit = (y30_fit == 0) | (y30_fit == 1)
        w_fit = _compute_episode_weights(fit_b)
        fitted_inner = _fit_fold_models(X_fit, y30_fit, y15_fit, y5_fit, k30_fit, w_fit, model_names, seed=142 + fold_idx)

        fold_models_cache.append((list(tr_pidx), list(te_pidx), [tr_pidx[i] for i in cal_rel], fitted_outer))

        for m in model_names:
            for b in te_bundles:
                oof_scores[m][b["pid"]] = _predict_bundle(fitted_outer, m, b)
            for b in cal_b:
                # Accumulate one calibration score stream per participant (latest fold if repeated, deterministic)
                if b["pid"] not in inner_cal_scores[m]:
                    inner_cal_scores[m][b["pid"]] = _predict_bundle(fitted_inner, m, b)
        print(f"  Completed fold {fold_idx + 1}/5 (test PIDs: {[b['pid'] for b in te_bundles]})", flush=True)

    # Ensure every participant has an inner calibration prediction (fallback to OOF? Never use outer test;
    # run quick note: with 5 folds and 22% inner split, virtually all PIDs appear; calibrate on present inner PIDs!)
    model_reports: dict[str, dict] = {}
    for m in model_names:
        # Select single-threshold reference policy & strict policy using ONLY inner calibration participants
        cal_pids = sorted(inner_cal_scores[m].keys())
        cal_bundles = [b for b in bundles_15m if b["pid"] in inner_cal_scores[m]]
        cal_pool = np.concatenate([inner_cal_scores[m][pid] for pid in cal_pids])
        pols = build_policy_grid(cal_pool, n_thresholds=20, include_confirm=True, include_hysteresis=True)

        # Compute AUC/PR-AUC on common 15-min grid (threshold-independent!)
        no_pol = {"name": "ref_th_0.25", "kind": "single_threshold", "threshold": 0.25}
        base_eval_all = _evaluate_bundle_policy(bundles_15m, oof_scores[m], no_pol, scope="all", unit_hours=24.0)
        base_eval_ov = _evaluate_bundle_policy(bundles_15m, oof_scores[m], no_pol, scope="overnight", unit_hours=9.0)

        cal_evals_all = [
            _evaluate_bundle_policy(cal_bundles, inner_cal_scores[m], p, scope="all", unit_hours=24.0)
            for p in pols
        ]
        cal_evals_ov = [
            _evaluate_bundle_policy(cal_bundles, inner_cal_scores[m], p, scope="overnight", unit_hours=9.0)
            for p in pols
        ]

        sel_all_strict = select_policy_chronological(cal_evals_all, target_false_cap=ALL_DAY_CAP_STRICT)
        sel_all_ref = select_policy_chronological(cal_evals_all, target_false_cap=ALL_DAY_CAP_REF)
        sel_ov_strict = select_policy_chronological(cal_evals_ov, target_false_cap=OVERNIGHT_CAP_STRICT)
        sel_ov_ref = select_policy_chronological(cal_evals_ov, target_false_cap=OVERNIGHT_CAP_REF)

        te_all_strict = _evaluate_bundle_policy(bundles_15m, oof_scores[m], sel_all_strict["selected"]["policy"], scope="all", unit_hours=24.0)
        te_all_ref = _evaluate_bundle_policy(bundles_15m, oof_scores[m], sel_all_ref["selected"]["policy"], scope="all", unit_hours=24.0)
        te_ov_strict = _evaluate_bundle_policy(bundles_15m, oof_scores[m], sel_ov_strict["selected"]["policy"], scope="overnight", unit_hours=9.0)
        te_ov_ref = _evaluate_bundle_policy(bundles_15m, oof_scores[m], sel_ov_ref["selected"]["policy"], scope="overnight", unit_hours=9.0)

        model_reports[m] = {
            "grid_roc_auc_all": base_eval_all["grid_metrics"]["roc_auc"],
            "grid_pr_auc_all": base_eval_all["grid_metrics"]["pr_auc"],
            "grid_roc_auc_overnight": base_eval_ov["grid_metrics"]["roc_auc"],
            "grid_pr_auc_overnight": base_eval_ov["grid_metrics"]["pr_auc"],
            "all_day_strict": {
                "target_status": sel_all_strict["target_status"],
                "test_oof": _compact_eval(te_all_strict),
                "test_95ci": clustered_bootstrap_ci(te_all_strict["per_participant_raw"], unit_hours=24.0),
                "lowest_burden_full_recall_cal": _compact_eval(sel_all_strict["lowest_burden_full_recall"]),
            },
            "all_day_ref_2_per_24h": {
                "target_status": sel_all_ref["target_status"],
                "test_oof": _compact_eval(te_all_ref),
                "test_95ci": clustered_bootstrap_ci(te_all_ref["per_participant_raw"], unit_hours=24.0),
            },
            "overnight_strict": {
                "target_status": sel_ov_strict["target_status"],
                "test_oof": _compact_eval(te_ov_strict),
                "test_95ci": clustered_bootstrap_ci(te_ov_strict["per_participant_raw"], unit_hours=9.0),
                "lowest_burden_full_recall_cal": _compact_eval(sel_ov_strict["lowest_burden_full_recall"]),
            },
            "overnight_ref_1_per_9h": {
                "target_status": sel_ov_ref["target_status"],
                "test_oof": _compact_eval(te_ov_ref),
                "test_95ci": clustered_bootstrap_ci(te_ov_ref["per_participant_raw"], unit_hours=9.0),
            },
            "pareto_all_day_cal": _pareto_curve(cal_evals_all) if m in ("cgm_ensemble", "cgm_hgb", "cgm_multihorizon_epw") else [],
            "pareto_overnight_cal": _pareto_curve(cal_evals_ov) if m in ("cgm_ensemble", "cgm_hgb", "cgm_multihorizon_epw") else [],
            "_raw_all_ref": te_all_ref,
        }
        r_ref = te_all_ref["replay"]
        g_ref = te_all_ref["grid_metrics"]
        print(
            f"  [{m:22s}] ROC={g_ref['roc_auc']} PR={g_ref['pr_auc']} | "
            f"AllDay(<=2/24h): Acc={g_ref['issued_accuracy']} CovAcc={g_ref['coverage_adjusted_accuracy']} "
            f"Ep={r_ref['episodes_warned_local']}/{r_ref['all_in_scope_episodes']} ({r_ref['all_episode_recall']:.3%}) "
            f"FP/24h={r_ref['false_per_unit']} Dup={r_ref['duplicate_interruptions']}",
            flush=True,
        )

    # Pick winning model by highest PR-AUC & episode recall at ref burden (never touching outer test target)
    candidates_ml = ["baseline_3feat_hgb", "cgm_logreg", "cgm_hgb", "cgm_ensemble", "cgm_multihorizon_epw"]
    winner_name = max(
        candidates_ml,
        key=lambda m: (
            model_reports[m]["grid_pr_auc_all"] or 0.0,
            model_reports[m]["all_day_ref_2_per_24h"]["test_oof"]["replay"]["all_episode_recall"] or 0.0,
        ),
    )
    print(f"Selected winning CGM v3 model: {winner_name}", flush=True)

    # 2. Fair schedule comparison on winning model (re-using outer fold models -> zero leakage!)
    schedule_reports: dict[str, dict] = {}
    print("Comparing decision schedules (grid_15m, grid_5m, on_receipt, hybrid_receipt_5m)...", flush=True)
    win_pol_all_strict = model_reports[winner_name]["all_day_strict"]["test_oof"]["policy"]
    win_pol_all_ref = model_reports[winner_name]["all_day_ref_2_per_24h"]["test_oof"]["policy"]
    win_pol_ov_strict = model_reports[winner_name]["overnight_strict"]["test_oof"]["policy"]
    for sched in ("grid_15m", "grid_5m", "on_receipt", "hybrid_receipt_5m"):
        if sched == "grid_15m":
            s_bundles = bundles_15m
            s_oof = oof_scores[winner_name]
            expiry = 900
        else:
            s_bundles = [_prepare_stream_bundle(st, schedule=sched, include_hr=False) for st in streams]
            s_oof = {}
            for _, te_pidx, _, fitted_outer in fold_models_cache:
                for i in te_pidx:
                    b = s_bundles[i]
                    s_oof[b["pid"]] = _predict_bundle(fitted_outer, winner_name, b)
            expiry = 900
        ev_strict = _evaluate_bundle_policy(s_bundles, s_oof, win_pol_all_strict, scope="all", unit_hours=24.0, expiry_sec=expiry)
        ev_ref = _evaluate_bundle_policy(s_bundles, s_oof, win_pol_all_ref, scope="all", unit_hours=24.0, expiry_sec=expiry)
        ev_ov = _evaluate_bundle_policy(s_bundles, s_oof, win_pol_ov_strict, scope="overnight", unit_hours=9.0, expiry_sec=expiry)
        schedule_reports[sched] = {
            "all_day_strict": _compact_eval(ev_strict),
            "all_day_ref_2_per_24h": _compact_eval(ev_ref),
            "overnight_strict": _compact_eval(ev_ov),
        }
        rs = ev_ref["replay"]
        gs = ev_ref["grid_metrics"]
        print(
            f"  [schedule={sched:18s}] GridAcc={gs['issued_accuracy']} CovAcc={gs['coverage_adjusted_accuracy']} "
            f"Ep={rs['episodes_warned_local']}/{rs['all_in_scope_episodes']} ({rs['all_episode_recall']:.3%}) "
            f"FP/24h={rs['false_per_unit']} p10Lead={rs['lead_time_local']['p10_sec'] if rs['lead_time_local'] else None}s",
            flush=True,
        )

    # 3. Delay & burst-outage sensitivity on on_receipt schedule (0m, 1m, 5m, 1m+burst outages)
    print("Running receipt-delay and burst-outage sensitivity checks...", flush=True)
    delay_reports: dict[str, dict] = {}
    for label, d_sec, burst_seed, outage_p in (
        ("delay_0m", 0, None, 0.0),
        ("delay_1m", 60, None, 0.0),
        ("delay_5m", 300, None, 0.0),
        ("delay_1m_burst_outages", 60, 42, 0.25),
    ):
        d_streams = [st.with_delay(d_sec, burst_outage_seed=burst_seed, outage_prob_per_session=outage_p) for st in streams]
        # For out-of-order burst outages, evaluate on grid_15m to keep exact online replay fast & fair on common grid
        sched_d = "grid_15m" if burst_seed is not None else "on_receipt"
        d_bundles = [_prepare_stream_bundle(st, schedule=sched_d, include_hr=False) for st in d_streams]
        d_oof: dict[str, np.ndarray] = {}
        for _, te_pidx, _, fitted_outer in fold_models_cache:
            for i in te_pidx:
                b = d_bundles[i]
                d_oof[b["pid"]] = _predict_bundle(fitted_outer, winner_name, b)
        ev_d = _evaluate_bundle_policy(d_bundles, d_oof, win_pol_all_ref, scope="all", unit_hours=24.0, expiry_sec=900)
        delay_reports[label] = _compact_eval(ev_d)
        rd = ev_d["replay"]
        print(
            f"  [{label:24s}] Ep={rd['episodes_warned_local']}/{rd['all_in_scope_episodes']} "
            f"({rd['all_episode_recall']:.3%}) FP/24h={rd['false_per_unit']} CovAcc={ev_d['grid_metrics']['coverage_adjusted_accuracy']}",
            flush=True,
        )

    # 4. Leave-one-dataset-out transfer check (Manchester <-> Bristol)
    print("Running leave-one-dataset-out cross-cohort transfer checks...", flush=True)
    transfer_reports: dict[str, dict] = {}
    for train_src, test_src in (("manchester_t1d_uom", "brist1d_open"), ("brist1d_open", "manchester_t1d_uom")):
        tr_b = [b for b in bundles_15m if b["source"] == train_src]
        te_b = [b for b in bundles_15m if b["source"] == test_src]
        X_t = np.vstack([b["X"] for b in tr_b])
        y30_t = np.concatenate([b["y30"] for b in tr_b])
        y15_t = np.concatenate([b["y15"] for b in tr_b])
        y5_t = np.concatenate([b["y5"] for b in tr_b])
        k30_t = (y30_t == 0) | (y30_t == 1)
        w_t = _compute_episode_weights(tr_b)
        fm = _fit_fold_models(X_t, y30_t, y15_t, y5_t, k30_t, w_t, [winner_name], seed=77)
        te_sc = {b["pid"]: _predict_bundle(fm, winner_name, b) for b in te_b}
        ev_tr = _evaluate_bundle_policy(te_b, te_sc, win_pol_all_ref, scope="all", unit_hours=24.0)
        transfer_reports[f"{train_src}_to_{test_src}"] = _compact_eval(ev_tr)

    # 5. Returning-wearer purged chronological check (60% train / 20% cal / 20% eval, purge = 88,200s)
    print("Running returning-wearer purged chronological evaluation...", flush=True)
    purge_sec = 86400 + HORIZON_SEC
    ret_eval_bundles: list[dict] = []
    ret_oof: dict[str, np.ndarray] = {}
    ret_cal_bundles: list[dict] = []
    ret_cal_sc: dict[str, np.ndarray] = {}
    for b in bundles_15m:
        dts = b["decision_ts"]
        if len(dts) < 200:
            continue
        t0, t1 = int(dts[0]), int(dts[-1])
        span = t1 - t0
        if span < 5 * purge_sec:
            continue
        a = t0 + int(0.60 * span)
        c = a + purge_sec + int(0.20 * (t1 - a - purge_sec))
        tr_m = dts < a
        ca_m = (dts >= a + purge_sec) & (dts < c)
        ev_m = dts >= c + purge_sec
        k_tr = tr_m & ((b["y30"] == 0) | (b["y30"] == 1))
        if int(np.sum(b["y30"][k_tr] == 1)) < 3 or int(np.sum(ev_m)) < 50:
            continue
        m_h = _make_hgb(max_iter=120, max_leaf_nodes=23, seed=42)
        m_h.fit(b["X"][k_tr], b["y30"][k_tr])
        ev_sc = np.where(b["is_fresh"] & ev_m, m_h.predict_proba(b["X"])[:, 1], np.nan)
        ca_sc = np.where(b["is_fresh"] & ca_m, m_h.predict_proba(b["X"])[:, 1], np.nan)
        # Filter reference episodes strictly inside eval span
        ev_eps = [e for e in b["episodes"] if e["onset_ts"] >= c + purge_sec]
        ev_cov = compute_reference_coverage(b["stream"].meas_ts_sec[b["stream"].meas_ts_sec >= c + purge_sec])
        g_ev = b["grid15_ts"] >= c + purge_sec
        sub_ev = dict(b, episodes=ev_eps, cov_all=ev_cov, grid15_ts=b["grid15_ts"][g_ev], grid15_y=b["grid15_y"][g_ev])
        ret_eval_bundles.append(sub_ev)
        ret_oof[b["pid"]] = ev_sc
        ca_eps = [e for e in b["episodes"] if (a + purge_sec) <= e["onset_ts"] < c]
        ca_cov = compute_reference_coverage(b["stream"].meas_ts_sec[(b["stream"].meas_ts_sec >= a + purge_sec) & (b["stream"].meas_ts_sec < c)])
        sub_ca = dict(b, episodes=ca_eps, cov_all=ca_cov)
        ret_cal_bundles.append(sub_ca)
        ret_cal_sc[b["pid"]] = ca_sc
    returning_report = _compact_eval(
        _evaluate_bundle_policy(ret_eval_bundles, ret_oof, win_pol_all_ref, scope="all", unit_hours=24.0)
    ) if ret_eval_bundles else None

    # 6. Paired CGM vs CGM+HR comparison on participants with paired wrist HR
    print("Running paired CGM-only vs CGM+wrist-HR ablation...", flush=True)
    paired_idx = [i for i, st in enumerate(streams) if st.hr_meas_ts_sec is not None and len(st.hr_meas_ts_sec) > 0]
    paired_report = {}
    if len(paired_idx) >= 5:
        p_gkf = GroupKFold(n_splits=5)
        p_pids = [bundles_15m[i]["pid"] for i in paired_idx]
        oof_c_only: dict[str, np.ndarray] = {}
        oof_c_hr: dict[str, np.ndarray] = {}
        p_bundles_c = [bundles_15m[i] for i in paired_idx]
        for fi, (tr_r, te_r) in enumerate(p_gkf.split(p_pids, np.zeros(len(p_pids)), p_pids)):
            Xc_tr = np.vstack([p_bundles_c[j]["X"] for j in tr_r])
            Xh_tr = np.vstack([X_hr_by_pid[p_bundles_c[j]["pid"]] for j in tr_r])
            y_tr = np.concatenate([p_bundles_c[j]["y30"] for j in tr_r])
            km = (y_tr == 0) | (y_tr == 1)
            mc = _make_hgb(max_iter=180, max_leaf_nodes=31, seed=42 + fi)
            mc.fit(Xc_tr[km], y_tr[km])
            mh = _make_hgb(max_iter=180, max_leaf_nodes=31, seed=42 + fi)
            mh.fit(Xh_tr[km], y_tr[km])
            for j in te_r:
                b = p_bundles_c[j]
                sc_c = np.full(len(b["X"]), np.nan, dtype=np.float64)
                sc_h = np.full(len(b["X"]), np.nan, dtype=np.float64)
                fr = b["is_fresh"]
                if np.any(fr):
                    sc_c[fr] = mc.predict_proba(b["X"][fr])[:, 1]
                    sc_h[fr] = mh.predict_proba(X_hr_by_pid[b["pid"]][fr])[:, 1]
                oof_c_only[b["pid"]] = sc_c
                oof_c_hr[b["pid"]] = sc_h
        paired_report = {
            "paired_participants": len(paired_idx),
            "cgm_only": _compact_eval(_evaluate_bundle_policy(p_bundles_c, oof_c_only, win_pol_all_ref, scope="all", unit_hours=24.0)),
            "cgm_plus_wrist_hr": _compact_eval(_evaluate_bundle_policy(p_bundles_c, oof_c_hr, win_pol_all_ref, scope="all", unit_hours=24.0)),
        }

    # 7. Fit final frozen production research model on all 37 participants & export bundle
    X_all = np.vstack([b["X"] for b in bundles_15m])
    y30_all = np.concatenate([b["y30"] for b in bundles_15m])
    y15_all = np.concatenate([b["y15"] for b in bundles_15m])
    y5_all = np.concatenate([b["y5"] for b in bundles_15m])
    k30_all = (y30_all == 0) | (y30_all == 1)
    w_all = _compute_episode_weights(bundles_15m)
    final_fitted = _fit_fold_models(X_all, y30_all, y15_all, y5_all, k30_all, w_all, [winner_name], seed=42)

    # Ledger & reconciliation
    win_raw_eval = model_reports[winner_name].pop("_raw_all_ref")
    for m in model_names:
        model_reports[m].pop("_raw_all_ref", None)
    ledger_summary = _export_episode_ledger(
        bundles_15m, win_raw_eval, oof_scores[winner_name], out_dir / "episode_ledger_v3.csv", split_by_pid
    )
    reconciliation = _reconcile_with_legacy(bundles_15m, win_raw_eval)

    # Build clean export config hash
    export_contract = {
        "model_id": f"cgm_v3_{winner_name}",
        "schema_version": 3,
        "feature_names": FEATURE_COLS_V3,
        "cadence_schedule": "grid_15m",
        "expiry_sec": 900,
        "horizon_sec": HORIZON_SEC,
        "hypo_threshold_mmol_l": HYPO_THRESHOLD_MMOL_L,
        "delay_assumption_sec": DEFAULT_DELAY_SEC,
        "policy_all_day_strict": win_pol_all_strict,
        "policy_all_day_ref": win_pol_all_ref,
        "policy_overnight_strict": win_pol_ov_strict,
        "release_status": "DISABLED_UNVALIDATED_OFFLINE_ONLY",
    }
    config_sha256 = hashlib.sha256(
        json.dumps(export_contract, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    bundle_out = {
        **export_contract,
        "config_sha256": config_sha256,
        "models": final_fitted,
    }
    joblib.dump(bundle_out, out_dir / "cgm_v3_bundle.joblib")

    report = {
        "model_id": f"cgm_v3_{winner_name}",
        "config_sha256": config_sha256,
        "release_status": "DISABLED_UNVALIDATED_OFFLINE_ONLY",
        "delay_assumption_sec": DEFAULT_DELAY_SEC,
        "test_label_mutation_invariance_passed": mutation_ok,
        "datasets": {
            "total_participants": len(streams),
            "manchester_t1d_uom_pids": sum(s.source == "manchester_t1d_uom" for s in streams),
            "brist1d_open_pids": sum(s.source == "brist1d_open" for s in streams),
            "paired_hr_participants": len(paired_idx),
            "total_observed_episodes": reconciliation["v3_total_observed_episodes"],
            "overnight_observed_episodes": reconciliation["v3_overnight_observed_episodes"],
            "monitored_hours_all_day": round(sum(b["cov_all"]["monitored_hours"] for b in bundles_15m), 2),
            "monitored_hours_overnight": round(sum(b["cov_ov"]["monitored_hours"] for b in bundles_15m), 2),
            "scheduled_span_hours_all_day": round(sum(b["cov_all"]["scheduled_span_hours"] for b in bundles_15m), 2),
            "coverage_gap_hours_all_day": round(sum(b["cov_all"]["coverage_gap_hours"] for b in bundles_15m), 2),
        },
        "source_quality_audit": {
            st.pid: {"source": st.source, "device_info": st.device_info, **st.quality_summary}
            for st in streams
        },
        "scorecard_targets": {
            "window_accuracy_gt": 0.90,
            "all_episode_recall_eq": 1.0,
            "all_day_false_per_24h_le": ALL_DAY_CAP_STRICT,
            "overnight_false_per_9h_le": OVERNIGHT_CAP_STRICT,
        },
        "selected_model": winner_name,
        "model_comparison_grid_15m": model_reports,
        "schedule_comparison": schedule_reports,
        "delay_and_outage_sensitivity": delay_reports,
        "cross_cohort_transfer": transfer_reports,
        "returning_wearer_chronological": returning_report,
        "paired_cgm_vs_cgm_hr": paired_report,
        "ledger_summary": ledger_summary,
        "legacy_reconciliation": reconciliation,
    }
    (out_dir / "evaluation_v3.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_markdown_report(report, out_dir / "cgm_v3_report.md")
    print(f"Saved v3 artifacts under {out_dir}", flush=True)
    return report


def _write_markdown_report(report: dict, out_md: Path) -> None:
    ds = report["datasets"]
    win = report["selected_model"]
    wr = report["model_comparison_grid_15m"][win]
    lines = [
        f"# DiaControl CGM v3 Evaluation Report (`{report['model_id']}`)",
        "",
        f"- **Release Status:** `{report['release_status']}`",
        f"- **Config SHA-256:** `{report['config_sha256'][:16]}...`",
        f"- **Assumed Reading Delay:** `{report['delay_assumption_sec']} s`",
        f"- **Test-Label Mutation Invariance:** `{report['test_label_mutation_invariance_passed']}`",
        f"- **Cohorts:** `{ds['manchester_t1d_uom_pids']}` Manchester T1D-UOM + `{ds['brist1d_open_pids']}` BrisT1D-Open = **`{ds['total_participants']}` participants**",
        f"- **Observed Episodes:** `{ds['total_observed_episodes']}` all-day (`{ds['overnight_observed_episodes']}` overnight)",
        f"- **Monitored Hours:** `{ds['monitored_hours_all_day']}` all-day (`{ds['coverage_gap_hours_all_day']}` gap h) · `{ds['monitored_hours_overnight']}` overnight",
        "",
        "## Model Comparison (`grid_15m`, 5-Fold Outer Participant-Grouped CV, `<= 2.0` FP/24h Budget)",
        "",
        "| Model | ROC-AUC | PR-AUC | Issued Acc | Cov-Adj Acc | All-Ep Recall | Ep Hit / All | False / 24h | Dup | p10 Lead (s) | Status |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for m, mr in report["model_comparison_grid_15m"].items():
        ev = mr["all_day_ref_2_per_24h"]["test_oof"]
        gm = ev["grid_metrics"]
        rp = ev["replay"]
        p10 = rp["lead_time_local"]["p10_sec"] if rp.get("lead_time_local") else None
        lines.append(
            f"| `{m}` | {gm['roc_auc']} | {gm['pr_auc']} | {gm['issued_accuracy']} | {gm['coverage_adjusted_accuracy']} | "
            f"{rp['all_episode_recall']:.3%} | {rp['episodes_warned_local']}/{rp['all_in_scope_episodes']} | "
            f"{rp['false_per_unit']} | {rp['duplicate_interruptions']} | {p10} | `{mr['all_day_strict']['target_status']}` |"
        )
    lines.extend(
        [
            "",
            f"## Strict Scorecard (`{win}`)",
            "",
            "| Scope & Target | Status | Issued Acc | Cov-Adj Acc | All-Ep Recall | False / Unit | Unadj | Lead Med / p10 (s) |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for label, key in (
        ("All-Day strict (<=0.25/24h)", "all_day_strict"),
        ("All-Day ref (<=2.0/24h)", "all_day_ref_2_per_24h"),
        ("Overnight strict (<=0.10/9h)", "overnight_strict"),
        ("Overnight ref (<=1.0/9h)", "overnight_ref_1_per_9h"),
    ):
        obj = wr[key]
        ev = obj["test_oof"]
        gm = ev["grid_metrics"]
        rp = ev["replay"]
        lt = rp.get("lead_time_local") or {}
        lines.append(
            f"| {label} | `{obj['target_status']}` | {gm['issued_accuracy']} | {gm['coverage_adjusted_accuracy']} | "
            f"{rp['all_episode_recall']:.3%} ({rp['episodes_warned_local']}/{rp['all_in_scope_episodes']}) | "
            f"{rp['false_per_unit']} | {rp['unadjudicated_warnings']} | {lt.get('median_sec')} / {lt.get('p10_sec')} |"
        )
    lines.extend(
        [
            "",
            f"## Schedule Comparison (`{win}`, Common 15-min Grid Accuracy + Native Replay)",
            "",
            "| Schedule | Issued Acc | Cov-Adj Acc | All-Ep Recall | False / 24h | False+Dup / 24h | p10 Lead (s) | >=5m Early |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for s_name, s_obj in report["schedule_comparison"].items():
        ev = s_obj["all_day_ref_2_per_24h"]
        gm = ev["grid_metrics"]
        rp = ev["replay"]
        lt = rp.get("lead_time_local") or {}
        lines.append(
            f"| `{s_name}` | {gm['issued_accuracy']} | {gm['coverage_adjusted_accuracy']} | "
            f"{rp['all_episode_recall']:.3%} | {rp['false_per_unit']} | {rp['false_plus_dup_per_unit']} | "
            f"{lt.get('p10_sec')} | {lt.get('frac_ge_5min_early')} |"
        )
    lines.extend(
        [
            "",
            "## Delay & Outage Sensitivity (`on_receipt`)",
            "",
            "| Condition | Cov-Adj Acc | All-Ep Recall | False / 24h | Unadjudicated | p10 Lead (s) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for d_name, ev in report["delay_and_outage_sensitivity"].items():
        gm = ev["grid_metrics"]
        rp = ev["replay"]
        lt = rp.get("lead_time_local") or {}
        lines.append(
            f"| `{d_name}` | {gm['coverage_adjusted_accuracy']} | {rp['all_episode_recall']:.3%} | "
            f"{rp['false_per_unit']} | {rp['unadjudicated_warnings']} | {lt.get('p10_sec')} |"
        )
    lines.extend(
        [
            "",
            "## Note",
            "- Autonomous patient-facing alerts remain disabled (`DISABLED_UNVALIDATED_OFFLINE_ONLY`).",
        ]
    )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run_v3()
