"""Independent nested threshold calibration, tie-safe cutoffs, and chronological splits (Step 2)."""
from __future__ import annotations

import math
from typing import Callable

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

NO_ALERTS_THRESHOLD = 1.01  # Strictly > max sigmoid probability 1.0


def round_firmware_threshold(val: float) -> float:
    return float(np.float32(round(float(val), 6)))


def select_tie_safe_threshold(
    y_cal: np.ndarray,
    scores_cal: np.ndarray,
    monitored_hours_cal: float,
    max_fp_per_unit_hours: float,
    unit_hours: float,
) -> dict:
    """Select threshold on calibration scores using exact >= firmware comparison and whole-tie groups.

    Returns dict with threshold, calibration_budget_met, expected_cal_fp_rate, and no_alerts_fallback.
    """
    valid = np.isfinite(scores_cal)
    y_v = y_cal[valid]
    s_v = np.array([round_firmware_threshold(x) for x in scores_cal[valid]], dtype=np.float32)

    allowed_fp = int(math.floor(max_fp_per_unit_hours * max(0.0, monitored_hours_cal) / unit_hours))
    if y_v.size == 0 or monitored_hours_cal <= 0.0 or allowed_fp <= 0:
        return {
            "threshold": NO_ALERTS_THRESHOLD,
            "calibration_budget_met": allowed_fp >= 0,
            "allowed_fp_cal": max(0, allowed_fp),
            "cal_fp_at_threshold": 0,
            "no_alerts_fallback": True,
        }

    neg_mask = y_v == 0
    neg_scores = s_v[neg_mask]
    if neg_scores.size == 0:
        return {
            "threshold": float(np.min(s_v)),
            "calibration_budget_met": True,
            "allowed_fp_cal": allowed_fp,
            "cal_fp_at_threshold": 0,
            "no_alerts_fallback": False,
        }

    # Group tied scores via vectorized searchsorted (O(N log N), exact match to >= cand_f).
    uniq_scores_desc = np.unique(s_v)[::-1]
    neg_sorted = np.sort(neg_scores)
    first_ge = np.searchsorted(neg_sorted, uniq_scores_desc, side="left")
    fp_counts = neg_sorted.size - first_ge
    ok_indices = np.flatnonzero(fp_counts <= allowed_fp)

    if ok_indices.size == 0:
        chosen = NO_ALERTS_THRESHOLD
        chosen_fp = 0
    else:
        best_i = int(ok_indices[-1])
        chosen = round_firmware_threshold(float(uniq_scores_desc[best_i]))
        chosen_fp = int(fp_counts[best_i])

    no_alerts = chosen > 1.0
    return {
        "threshold": chosen,
        "calibration_budget_met": chosen_fp <= allowed_fp,
        "allowed_fp_cal": allowed_fp,
        "cal_fp_at_threshold": chosen_fp,
        "no_alerts_fallback": no_alerts,
    }


def _fit_predict_candidate(
    kind: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    cols: list[int] | None,
    c_reg: float = 0.25,
) -> np.ndarray:
    if len(np.unique(y_tr)) < 2:
        return np.full(X_te.shape[0], np.nan, dtype=np.float64)
    if kind == "constant":
        return np.full(X_te.shape[0], float(np.mean(y_tr)), dtype=np.float64)
    assert cols is not None
    if kind == "logreg":
        sc = StandardScaler()
        X_trs = sc.fit_transform(X_tr[:, cols])
        X_tes = sc.transform(X_te[:, cols])
        clf = LogisticRegression(C=c_reg, max_iter=500, class_weight="balanced", random_state=42)
        clf.fit(X_trs, y_tr)
        return clf.predict_proba(X_tes)[:, 1]
    if kind == "tree":
        clf = DecisionTreeClassifier(max_depth=3, min_samples_leaf=25, class_weight="balanced", random_state=42)
        clf.fit(X_tr[:, cols], y_tr)
        return clf.predict_proba(X_te[:, cols])[:, 1]
    raise ValueError(f"Unknown model kind: {kind}")


def nested_group_cv_evaluate(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    participant_hours: dict[str, float],
    models_spec: dict[str, tuple[str, list[int] | None]],
    unit_hours: float,
    max_fp_per_unit_hours: float,
    n_outer_splits: int = 5,
    c_reg: float = 0.25,
) -> dict:
    """Run participant-grouped outer CV with inner participant-separated calibration.

    Outer test labels NEVER touch preprocessing, model fitting, or threshold calibration.
    """
    unique_groups = sorted(set(groups.tolist()))
    k_outer = min(n_outer_splits, len(unique_groups))
    outer_gkf = GroupKFold(n_splits=k_outer)

    results_per_model: dict[str, dict] = {}
    for m_name in models_spec:
        results_per_model[m_name] = {
            "oof_scores": np.full(len(y), np.nan, dtype=np.float64),
            "oof_thresholds": np.full(len(y), np.nan, dtype=np.float64),
            "fold_records": [],
            "skipped_outer_folds": [],
            "skipped_inner_folds": 0,
        }

    outer_assignments: dict[int, list[str]] = {}
    for fold_idx, (tr_idx, te_idx) in enumerate(outer_gkf.split(X, y, groups)):
        te_pids = sorted(set(groups[te_idx].tolist()))
        tr_pids = sorted(set(groups[tr_idx].tolist()))
        outer_assignments[fold_idx] = te_pids

        X_tr, y_tr, g_tr = X[tr_idx], y[tr_idx], groups[tr_idx]
        X_te = X[te_idx]

        # Check outer training class support
        if len(np.unique(y_tr)) < 2:
            skipped_hrs = round(sum(participant_hours.get(p, 0.0) for p in te_pids), 2)
            skipped_ev = int(np.sum(y[te_idx] == 1))
            for m_name in models_spec:
                results_per_model[m_name]["skipped_outer_folds"].append(
                    {
                        "fold": fold_idx,
                        "test_participants": te_pids,
                        "events_in_skipped_test": skipped_ev,
                        "monitored_hours_in_skipped_test": skipped_hrs,
                        "reason": "SINGLE_CLASS_OUTER_TRAIN",
                    }
                )
            continue

        # Inner participant-grouped CV strictly inside outer training set to calibrate threshold
        k_inner = min(4, len(tr_pids))
        inner_gkf = GroupKFold(n_splits=k_inner)

        for m_name, (kind, cols) in models_spec.items():
            inner_scores = np.full(len(tr_idx), np.nan, dtype=np.float64)
            skipped_inner = 0
            for itr, iva in inner_gkf.split(X_tr, y_tr, g_tr):
                if len(np.unique(y_tr[itr])) < 2:
                    skipped_inner += 1
                    continue
                inner_scores[iva] = _fit_predict_candidate(kind, X_tr[itr], y_tr[itr], X_tr[iva], cols, c_reg=c_reg)

            valid_inner = np.isfinite(inner_scores)
            cal_pids = set(g_tr[valid_inner].tolist())
            cal_hours = sum(participant_hours.get(p, 0.0) for p in cal_pids)

            if kind == "constant":
                # Constant baseline has a single constant score per fold; calibrate on inner scores
                cal_res = select_tie_safe_threshold(y_tr, inner_scores, cal_hours, max_fp_per_unit_hours, unit_hours)
            else:
                cal_res = select_tie_safe_threshold(y_tr, inner_scores, cal_hours, max_fp_per_unit_hours, unit_hours)

            # Freeze model and threshold from outer training set ONLY, then score outer test participants
            te_scores = _fit_predict_candidate(kind, X_tr, y_tr, X_te, cols, c_reg=c_reg)
            results_per_model[m_name]["oof_scores"][te_idx] = te_scores
            results_per_model[m_name]["oof_thresholds"][te_idx] = cal_res["threshold"]
            results_per_model[m_name]["skipped_inner_folds"] += skipped_inner
            results_per_model[m_name]["fold_records"].append(
                {
                    "fold": fold_idx,
                    "test_participants": te_pids,
                    "threshold": cal_res["threshold"],
                    "calibration_budget_met": cal_res["calibration_budget_met"],
                    "no_alerts_fallback": cal_res["no_alerts_fallback"],
                    "cal_monitored_hours": round(cal_hours, 2),
                    "cal_fp_at_threshold": cal_res["cal_fp_at_threshold"],
                    "allowed_fp_cal": cal_res["allowed_fp_cal"],
                    "outer_test_alerts": int(np.sum(te_scores >= cal_res["threshold"])),
                    "outer_test_tp": int(np.sum((y[te_idx] == 1) & (te_scores >= cal_res["threshold"]))),
                    "outer_test_fp": int(np.sum((y[te_idx] == 0) & (te_scores >= cal_res["threshold"]))),
                }
            )

    return {
        "outer_assignments": outer_assignments,
        "models": results_per_model,
    }


def evaluate_chronological_personalized(
    X: np.ndarray,
    y: np.ndarray,
    ts: np.ndarray,
    groups: np.ndarray,
    cols: list[int],
    history_sec: int,
    horizon_sec: int,
    unit_hours: float,
    max_fp_per_unit_hours: float,
    cadence_sec: int,
) -> dict:
    """Chronological Train -> Purge -> Calibrate -> Purge -> Final Eval per participant."""
    purge_sec = history_sec + horizon_sec
    included_pids = []
    excluded = []
    all_eval_scores = []
    all_eval_labels = []
    all_eval_thresh = []
    all_eval_ts = []
    all_eval_groups = []
    per_participant = {}

    for pid in sorted(set(groups.tolist())):
        m = groups == pid
        order = np.argsort(ts[m])
        Xp = X[m][order][:, cols]
        yp = y[m][order]
        tp = ts[m][order]

        if len(yp) < 40 or int(np.sum(yp)) < 3:
            excluded.append({"participant_id": pid, "reason": "INSUFFICIENT_SAMPLES_OR_EVENTS", "bins": int(len(yp)), "pos_bins": int(np.sum(yp))})
            continue

        t_min, t_max = int(tp[0]), int(tp[-1])
        span = t_max - t_min
        if span < 4 * purge_sec:
            excluded.append({"participant_id": pid, "reason": "SPAN_TOO_SHORT_FOR_PURGE", "bins": int(len(yp)), "pos_bins": int(np.sum(yp))})
            continue

        tr_end_ts = t_min + int(0.50 * span)
        cal_start_ts = tr_end_ts + purge_sec
        cal_end_ts = cal_start_ts + int(0.25 * (t_max - cal_start_ts))
        ev_start_ts = cal_end_ts + purge_sec

        tr_mask = tp <= tr_end_ts
        cal_mask = (tp >= cal_start_ts) & (tp <= cal_end_ts)
        ev_mask = tp >= ev_start_ts

        if np.sum(tr_mask) < 15 or np.sum(cal_mask) < 10 or np.sum(ev_mask) < 10:
            excluded.append({"participant_id": pid, "reason": "EMPTY_SPLIT_AFTER_PURGE", "bins": int(len(yp)), "pos_bins": int(np.sum(yp))})
            continue
        if len(np.unique(yp[tr_mask])) < 2:
            excluded.append({"participant_id": pid, "reason": "SINGLE_CLASS_TRAIN_SPLIT", "bins": int(len(yp)), "pos_bins": int(np.sum(yp))})
            continue

        sc = StandardScaler()
        clf = LogisticRegression(C=0.25, max_iter=500, class_weight="balanced", random_state=42)
        clf.fit(sc.fit_transform(Xp[tr_mask]), yp[tr_mask])

        cal_scores = clf.predict_proba(sc.transform(Xp[cal_mask]))[:, 1]
        cal_hours = float(np.sum(cal_mask)) * (cadence_sec / 3600.0)
        cal_res = select_tie_safe_threshold(yp[cal_mask], cal_scores, cal_hours, max_fp_per_unit_hours, unit_hours)

        ev_scores = clf.predict_proba(sc.transform(Xp[ev_mask]))[:, 1]
        ev_labels = yp[ev_mask]
        ev_hours = float(np.sum(ev_mask)) * (cadence_sec / 3600.0)
        thr = cal_res["threshold"]
        preds = ev_scores >= thr
        tp_c = int(np.sum((ev_labels == 1) & preds))
        fp_c = int(np.sum((ev_labels == 0) & preds))
        pos_c = int(np.sum(ev_labels == 1))

        included_pids.append(pid)
        all_eval_scores.append(ev_scores)
        all_eval_labels.append(ev_labels)
        all_eval_thresh.append(np.full(len(ev_labels), thr))
        all_eval_ts.append(tp[ev_mask])
        all_eval_groups.extend([pid] * len(ev_labels))

        per_participant[pid] = {
            "eval_bins": int(len(ev_labels)),
            "eval_hours": round(ev_hours, 2),
            "pos_bins": pos_c,
            "tp_bins": tp_c,
            "fp_bins": fp_c,
            "threshold": thr,
            "roc_auc": float(roc_auc_score(ev_labels, ev_scores)) if len(np.unique(ev_labels)) >= 2 else None,
        }

    pooled = None
    if all_eval_scores:
        sc_a = np.concatenate(all_eval_scores)
        lb_a = np.concatenate(all_eval_labels)
        th_a = np.concatenate(all_eval_thresh)
        preds_a = sc_a >= th_a
        total_h = sum(v["eval_hours"] for v in per_participant.values())
        pooled = {
            "included_participants": included_pids,
            "excluded_participants_count": len(excluded),
            "eval_bins": int(len(lb_a)),
            "eval_hours": round(total_h, 2),
            "pos_bins": int(np.sum(lb_a == 1)),
            "tp_bins": int(np.sum((lb_a == 1) & preds_a)),
            "fp_bins": int(np.sum((lb_a == 0) & preds_a)),
            "false_alerts_per_unit": round(float(np.sum((lb_a == 0) & preds_a)) / max(1e-6, total_h / unit_hours), 3),
            "roc_auc": float(roc_auc_score(lb_a, sc_a)) if len(np.unique(lb_a)) >= 2 else None,
            "pr_auc": float(average_precision_score(lb_a, sc_a)) if int(np.sum(lb_a)) > 0 else None,
        }

    return {
        "purge_sec": purge_sec,
        "pooled": pooled,
        "per_participant": per_participant,
        "excluded": excluded,
    }


def window_metrics(y_true: np.ndarray, scores: np.ndarray, thresholds: np.ndarray) -> dict:
    valid = np.isfinite(scores) & np.isfinite(thresholds)
    if not np.any(valid):
        return {
            "evaluated_windows": 0,
            "abstained_or_skipped_windows": int(len(y_true)),
            "window_roc_auc": None,
            "window_pr_auc": None,
            "window_sensitivity": None,
            "window_specificity": None,
            "window_tp": 0,
            "window_fp": 0,
        }
    yv = y_true[valid]
    sv = scores[valid]
    tv = thresholds[valid]
    preds = sv >= tv
    pos = int(np.sum(yv == 1))
    neg = int(np.sum(yv == 0))
    tp = int(np.sum((yv == 1) & preds))
    fp = int(np.sum((yv == 0) & preds))
    return {
        "evaluated_windows": int(len(yv)),
        "abstained_or_skipped_windows": int(len(y_true) - len(yv)),
        "window_roc_auc": round(float(roc_auc_score(yv, sv)), 5) if len(np.unique(yv)) >= 2 else None,
        "window_pr_auc": round(float(average_precision_score(yv, sv)), 6) if pos > 0 else None,
        "window_sensitivity": round(tp / pos, 5) if pos > 0 else None,
        "window_specificity": round(1.0 - (fp / max(1, neg)), 5),
        "window_tp": tp,
        "window_fp": fp,
    }


# ---------------------------------------------------------------------------
# v3 Common-grid accuracy, chronological policy selection & clustered CIs
# ---------------------------------------------------------------------------

def evaluate_common_grid_accuracy(
    grid_ts: np.ndarray,
    grid_y: np.ndarray,
    decision_ts: np.ndarray,
    decision_scores: np.ndarray,
    decision_preds: np.ndarray,
    decision_issued: np.ndarray,
    expiry_sec: int = 900,
) -> dict:
    """Evaluate any schedule fairly on a common reference grid using latest still-valid prediction.

    Expired or missing predictions count as abstentions.
    Reports BOTH issued-only accuracy and coverage-adjusted accuracy (abstentions count as failures).
    """
    known = (grid_y == 0) | (grid_y == 1)
    g_ts = grid_ts[known]
    g_y = grid_y[known]
    n_known = int(len(g_y))
    if n_known == 0:
        return {"known_grid_points": 0, "issued_grid_points": 0, "abstained_grid_points": 0}

    order = np.argsort(decision_ts, kind="mergesort")
    dts = decision_ts[order]
    dsc = np.asarray(decision_scores[order], dtype=np.float64)
    dpr = np.asarray(decision_preds[order], dtype=bool)
    dis = np.asarray(decision_issued[order], dtype=bool)

    idx = np.searchsorted(dts, g_ts, side="right") - 1
    has = idx >= 0
    safe_idx = np.maximum(idx, 0)
    age = np.where(has, g_ts - dts[safe_idx], expiry_sec + 1)
    valid = has & (age <= expiry_sec) & dis[safe_idx] & np.isfinite(dsc[safe_idx])

    yv = g_y[valid]
    pv = dpr[safe_idx[valid]]
    sv = dsc[safe_idx[valid]]

    tp = int(np.sum((yv == 1) & pv))
    tn = int(np.sum((yv == 0) & (~pv)))
    fp = int(np.sum((yv == 0) & pv))
    fn = int(np.sum((yv == 1) & (~pv)))
    issued_n = tp + tn + fp + fn
    abstained_n = n_known - issued_n
    pos_all = int(np.sum(g_y == 1))
    neg_all = n_known - pos_all

    issued_acc = (tp + tn) / issued_n if issued_n > 0 else None
    cov_adj_acc = (tp + tn) / n_known
    sens = tp / max(1, tp + fn) if (tp + fn) > 0 else None
    spec = tn / max(1, tn + fp) if (tn + fp) > 0 else None
    bal_acc = 0.5 * (sens + spec) if (sens is not None and spec is not None) else None
    prec = tp / max(1, tp + fp) if (tp + fp) > 0 else 0.0
    f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)

    return {
        "known_grid_points": n_known,
        "issued_grid_points": issued_n,
        "abstained_grid_points": abstained_n,
        "decision_coverage": round(issued_n / n_known, 5),
        "positives_known": pos_all,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "issued_accuracy": round(issued_acc, 5) if issued_acc is not None else None,
        "coverage_adjusted_accuracy": round(cov_adj_acc, 5),
        "always_negative_accuracy": round(neg_all / n_known, 5),
        "balanced_accuracy": round(bal_acc, 5) if bal_acc is not None else None,
        "precision": round(prec, 5),
        "recall": round(sens, 5) if sens is not None else None,
        "f1": round(f1, 5),
        "roc_auc": round(float(roc_auc_score(yv, sv)), 5) if len(np.unique(yv)) >= 2 else None,
        "pr_auc": round(float(average_precision_score(yv, sv)), 5) if int(np.sum(yv == 1)) > 0 else None,
        "passes_accuracy_gt_90": bool((issued_acc is not None and issued_acc > 0.90) and (cov_adj_acc > 0.90)),
    }


def build_policy_grid(
    cal_scores: np.ndarray,
    n_thresholds: int = 28,
    include_confirm: bool = True,
    include_hysteresis: bool = True,
) -> list[dict]:
    """Generate tie-safe runtime-precision candidate alert policies (Change 4)."""
    valid = np.asarray(cal_scores, dtype=np.float32)
    valid = valid[np.isfinite(valid)]
    policies: list[dict] = [{"name": "no_warning", "kind": "no_warning", "threshold": 1.01}]
    if len(valid) == 0:
        return policies

    qs = np.unique(
        np.r_[
            np.linspace(0.50, 0.95, max(6, n_thresholds // 3)),
            np.linspace(0.955, 0.9995, n_thresholds),
        ]
    )
    ths = sorted({round_firmware_threshold(float(x)) for x in np.quantile(valid, qs)}, reverse=True)
    # Also ensure ultra-low threshold is tested for full-recall feasibility check
    for extra in (0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80):
        ths.append(round_firmware_threshold(extra))
    uniq_ths = sorted(set(ths), reverse=True)

    for th in uniq_ths:
        policies.append({"name": f"single@{th:.4f}", "kind": "single_threshold", "threshold": th})

    if include_confirm:
        hi_cands = [round_firmware_threshold(x) for x in (0.90, 0.75, 0.60, 0.50, 0.40, 0.30)]
        lo_cands = [round_firmware_threshold(x) for x in (0.45, 0.35, 0.25, 0.18, 0.12, 0.08)]
        for hi in hi_cands:
            for lo in lo_cands:
                if lo < hi:
                    policies.append(
                        {
                            "name": f"confirm@{hi:.2f}/{lo:.2f}",
                            "kind": "confirm_new_reading",
                            "threshold": hi,
                            "th_lo": lo,
                            "require_confirm": True,
                        }
                    )

    if include_hysteresis:
        for hi, lo, rst, sup in (
            (0.60, 0.30, 0.15, 1800),
            (0.50, 0.25, 0.12, 1800),
            (0.45, 0.22, 0.10, 1800),
            (0.40, 0.20, 0.10, 2700),
            (0.35, 0.18, 0.08, 1800),
            (0.75, 0.35, 0.15, 1800),
        ):
            policies.append(
                {
                    "name": f"hyst@{hi:.2f}/{lo:.2f}/r{rst:.2f}/s{sup}",
                    "kind": "hysteresis_cooldown",
                    "threshold": round_firmware_threshold(hi),
                    "th_lo": round_firmware_threshold(lo),
                    "th_reset": round_firmware_threshold(rst),
                    "th_bypass": round_firmware_threshold(min(0.95, hi + 0.25)),
                    "suppress_sec": sup,
                    "require_confirm": True,
                }
            )
    return policies


def select_policy_chronological(
    cal_evals: list[dict],
    target_false_cap: float,
) -> dict:
    """Apply Change 4 selection rule on calibration-replayed policy results.

    Rule:
      1. Pass issued_acc > 0.90, cov_adj_acc > 0.90, all_episode_recall == 1.0, false_per_unit <= target_false_cap.
         Minimize false_incidents, then duplicate_interruptions, then maximize p10 lead.
      2. If none passes, report TARGET UNMET plus best_under_cap and lowest_burden_full_recall.
    """
    def _p10(entry: dict) -> float:
        lt = entry["replay"].get("lead_time_local")
        return float(lt["p10_sec"]) if lt else -1.0

    def _fpu(entry: dict) -> float:
        v = entry["replay"].get("false_per_unit")
        return float(v) if v is not None else math.inf

    def _rec(entry: dict) -> float:
        v = entry["replay"].get("all_episode_recall")
        return float(v) if v is not None else 0.0

    passing = [
        e
        for e in cal_evals
        if e["grid_metrics"].get("passes_accuracy_gt_90", False)
        and _rec(e) >= 1.0 - 1e-12
        and e["replay"]["episodes_missed_local"] == 0
        and _fpu(e) <= target_false_cap
    ]
    if passing:
        best = min(
            passing,
            key=lambda e: (
                e["replay"]["false_local_incidents"],
                e["replay"]["duplicate_interruptions"],
                -_p10(e),
            ),
        )
        return {
            "target_status": "MET",
            "selected": best,
            "best_under_cap": best,
            "lowest_burden_full_recall": best,
        }

    under_cap = [
        e
        for e in cal_evals
        if e["grid_metrics"].get("passes_accuracy_gt_90", False) and _fpu(e) <= target_false_cap
    ]
    if not under_cap:
        under_cap = [e for e in cal_evals if _fpu(e) <= target_false_cap]
    best_under_cap = (
        max(
            under_cap,
            key=lambda e: (
                _rec(e),
                -e["replay"]["false_local_incidents"],
                -e["replay"]["duplicate_interruptions"],
                _p10(e),
            ),
        )
        if under_cap
        else None
    )

    full_rec = [e for e in cal_evals if e["replay"]["episodes_missed_local"] == 0 and e["replay"]["all_in_scope_episodes"] > 0]
    lowest_full = (
        min(
            full_rec,
            key=lambda e: (
                _fpu(e),
                e["replay"]["duplicate_interruptions"],
                -_p10(e),
            ),
        )
        if full_rec
        else None
    )

    return {
        "target_status": "TARGET UNMET",
        "selected": best_under_cap if best_under_cap is not None else cal_evals[0],
        "best_under_cap": best_under_cap,
        "lowest_burden_full_recall": lowest_full,
    }


def clustered_bootstrap_ci(
    per_participant_replay: list[dict],
    unit_hours: float = 24.0,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Participant-clustered 95% bootstrap CIs for episode recall and false-incident rate."""
    k = len(per_participant_replay)
    if k == 0:
        return {"all_episode_recall_95ci": None, "false_per_unit_95ci": None}
    rng = np.random.default_rng(seed)
    all_ep = np.array([r["all_in_scope_episodes"] for r in per_participant_replay], dtype=np.float64)
    warned = np.array([r["episodes_warned_local"] for r in per_participant_replay], dtype=np.float64)
    false_c = np.array([r["false_local_incidents"] for r in per_participant_replay], dtype=np.float64)
    hours = np.array([r["monitored_hours"] for r in per_participant_replay], dtype=np.float64)

    rec_samples = []
    fpu_samples = []
    for _ in range(n_boot):
        idx = rng.integers(0, k, size=k)
        ep_s = float(all_ep[idx].sum())
        if ep_s > 0:
            rec_samples.append(float(warned[idx].sum()) / ep_s)
        h_s = float(hours[idx].sum())
        if h_s > 0:
            fpu_samples.append(float(false_c[idx].sum()) / (h_s / unit_hours))

    return {
        "all_episode_recall_95ci": [
            round(float(np.percentile(rec_samples, 2.5)), 5),
            round(float(np.percentile(rec_samples, 97.5)), 5),
        ]
        if rec_samples
        else None,
        "false_per_unit_95ci": [
            round(float(np.percentile(fpu_samples, 2.5)), 4),
            round(float(np.percentile(fpu_samples, 97.5)), 4),
        ]
        if fpu_samples
        else None,
    }
