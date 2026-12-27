"""DiaControl V4 precision-focused causal CGM hypoglycemia forecasting pipeline.

Implements docs/CGM_PRECISION_PLAN_V4.md:
- Section 1: Reproduces exact V3 baselines (on_receipt & grid_15m), separates raw
  classifier predictions from suppressed notification actions, enforces strict nested
  outer participant CV (zero outer peeking for features, model, calibration, or policy).
- Section 2: Ongoing-low exclusion/reset separation, isolated reset_th x min_wait_sec
  2D grid, confirm-on-new-reading with gap expiry, bounded high-risk override, ID diffs.
- Section 3: Experiments A (on-receipt training + episode/person weights), B (inner-OOF
  hard-negative error mining), C (24 causal trajectory recovery features + optional
  Stage-2 candidate filter), D (Platt & isotonic calibration), E (overnight-specific &
  returning-wearer purged chronological personalization).
- Section 4: Strict First/Final Milestone pass/fail checks, full validation matrix
  (all-day, overnight, per-cohort, transfer, 0/1/5m delay + burst + connectivity drops),
  paired participant-clustered 95% CIs, separate event/warning ledgers (gitignored),
  signed manifest, and golden cross-runtime trace for Android parity.

Preserves ml/artifacts/cgm_v3/ untouched; writes all outputs under ml/artifacts/cgm_v4/.

Usage:
    python -m ml.train_cgm_v4
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

from ml.cgm_v3.features import FEATURE_COLS_V3, generate_decision_times
from ml.cgm_v3.labels import (
    HORIZON_SEC,
    HYPO_THRESHOLD_MMOL_L,
    compute_reference_coverage,
    extract_reference_episodes,
    is_overnight_epoch,
    label_decision_times,
)
from ml.cgm_v3.sources import (
    DEFAULT_BRISTOL_ZIP,
    DEFAULT_UOM_DIR,
    CgmStream,
    load_all_cgm_streams,
)
from ml.cgm_v4.features_v4 import FEATURE_COLS_V4, build_features_v4
from ml.cgm_v4.policy_v4 import (
    apply_policy_v4,
    check_milestones_v4,
    compute_ece,
    diff_episode_outcomes,
    evaluate_policy_on_bundles_v4,
    paired_clustered_diff_ci,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "ml" / "artifacts" / "cgm_v4"
V3_EVAL_PATH = ROOT / "ml" / "artifacts" / "cgm_v3" / "evaluation_v3.json"
V3_ON_RECEIPT_TH = 0.32618701457977295
PRIMARY_DELAY_SEC = 60

_V3_DIM = len(FEATURE_COLS_V3)
_IDX_BG = FEATURE_COLS_V4.index("bg")
_IDX_SLOPE15 = FEATURE_COLS_V4.index("slope_15")
_IDX_SLOPE30 = FEATURE_COLS_V4.index("slope_30")
_IDX_REBOUND60 = FEATURE_COLS_V4.index("rebound_from_min_60m")
_IDX_MAX_ABS30 = FEATURE_COLS_V4.index("max_abs_step_30m")
_IDX_DIST39 = FEATURE_COLS_V4.index("dist_39")


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_hgb(max_iter: int = 240, max_leaf_nodes: int = 31, seed: int = 42) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=0.045,
        max_leaf_nodes=max_leaf_nodes,
        min_samples_leaf=60,
        l2_regularization=2.0,
        early_stopping=False,
        random_state=seed,
    )


def _prepare_bundle(stream: CgmStream, schedule: str, include_recovery: bool = True) -> dict:
    eps = extract_reference_episodes(stream)
    ep_dicts = [e.to_dict() for e in eps]
    cov_all = compute_reference_coverage(stream.meas_ts_sec, overnight_only=False)
    cov_ov = compute_reference_coverage(stream.meas_ts_sec, overnight_only=True)

    dec_ts = generate_decision_times(stream, schedule=schedule)
    feat = build_features_v4(stream, dec_ts, include_recovery=include_recovery)
    y30, reason30, ref_cov30 = label_decision_times(dec_ts, stream, eps, horizon_sec=HORIZON_SEC)

    g15 = generate_decision_times(stream, schedule="grid_15m")
    gy15, _, _ = label_decision_times(g15, stream, eps, horizon_sec=HORIZON_SEC)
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
        "bg0": feat["bg0"],
        "current_low_mask": feat["current_low_mask"],
        "y30": y30,
        "reason30": reason30,
        "ref_cov30": ref_cov30,
        "grid15_ts": g15,
        "grid15_y": gy15,
    }


def _strip_eval(entry: dict) -> dict:
    return {
        "policy": entry["policy"],
        "grid_primary_metrics": entry["grid_primary_metrics"],
        "native_metrics": entry["native_metrics"],
        "grid_v3_compat_metrics": entry["grid_v3_compat_metrics"],
        "replay": entry["replay"],
    }


def _compute_sample_weights(bundles: list[dict], mode: str = "uniform") -> np.ndarray:
    """Weight modes for Experiment A: uniform | episode | person | episode_person."""
    ws = []
    for b in bundles:
        n = len(b["decision_ts"])
        if mode == "uniform":
            ws.append(np.ones(n, dtype=np.float64))
            continue
        w = np.ones(n, dtype=np.float64)
        if mode in ("episode", "episode_person"):
            pos_idx = np.flatnonzero(b["y30"] == 1)
            if len(pos_idx) > 0 and b["episodes"]:
                onsets = np.array([e["onset_ts"] for e in b["episodes"]], dtype=np.int64)
                ev_i = np.searchsorted(onsets, b["decision_ts"][pos_idx], side="right")
                cnt: dict[int, int] = {}
                for ei in ev_i.tolist():
                    cnt[ei] = cnt.get(ei, 0) + 1
                # Average window count target keeps positive/negative prior balanced
                avg_c = float(np.mean(list(cnt.values())))
                for li, ei in zip(pos_idx.tolist(), ev_i.tolist()):
                    w[li] = avg_c / max(1, cnt[ei])
        if mode in ("person", "episode_person"):
            known_n = max(1, int(np.sum((b["y30"] == 0) | (b["y30"] == 1))))
            # Scale each participant toward median ~30k receipt samples
            w *= float(np.clip(30000.0 / known_n, 0.25, 4.0))
        ws.append(w)
    return np.concatenate(ws)


def _classify_hard_negatives(X: np.ndarray, y: np.ndarray, oof_scores: np.ndarray, th: float = 0.20) -> tuple[np.ndarray, dict]:
    """Categorize inner-train OOF false forecasts (Experiment B, strictly training-only!)."""
    fp_mask = (y == 0) & np.isfinite(oof_scores) & (oof_scores >= th)
    cats = {
        "recovering_fall": 0,
        "stable_near_threshold": 0,
        "isolated_jump": 0,
        "repeated_alert": 0,
        "other_hard_negative": 0,
    }
    weights = np.ones(len(y), dtype=np.float64)
    idx = np.flatnonzero(fp_mask)
    if len(idx) == 0:
        return weights, cats

    has_v4 = X.shape[1] > max(_IDX_REBOUND60, _IDX_MAX_ABS30)
    reb = X[idx, _IDX_REBOUND60] if has_v4 else np.full(len(idx), np.nan)
    s15 = X[idx, _IDX_SLOPE15]
    s30 = X[idx, _IDX_SLOPE30]
    dist = X[idx, _IDX_DIST39]
    mabs = X[idx, _IDX_MAX_ABS30] if has_v4 else np.full(len(idx), np.nan)
    prev_fp = np.r_[False, np.diff(idx) <= 2]

    for k, row_i in enumerate(idx.tolist()):
        if prev_fp[k]:
            cats["repeated_alert"] += 1
            weights[row_i] = 1.5
        elif np.isfinite(reb[k]) and reb[k] >= 0.4 and (np.isfinite(s15[k]) and s15[k] > -0.02):
            cats["recovering_fall"] += 1
            weights[row_i] = 1.75
        elif np.isfinite(dist[k]) and dist[k] <= 0.8 and (not np.isfinite(s30[k]) or abs(s30[k]) < 0.025):
            cats["stable_near_threshold"] += 1
            weights[row_i] = 1.5
        elif np.isfinite(mabs[k]) and mabs[k] >= 0.25:
            cats["isolated_jump"] += 1
            weights[row_i] = 1.5
        else:
            cats["other_hard_negative"] += 1
            weights[row_i] = 1.25
    return weights, cats


def _fit_calibrator(kind: str, raw_scores: np.ndarray, y: np.ndarray):
    valid = np.isfinite(raw_scores) & ((y == 0) | (y == 1))
    rs = np.clip(np.asarray(raw_scores[valid], dtype=np.float64), 1e-6, 1.0 - 1e-6)
    yt = y[valid]
    if kind == "uncalibrated" or len(np.unique(yt)) < 2:
        return ("uncalibrated", None)
    if kind == "platt":
        logits = np.log(rs / (1.0 - rs)).reshape(-1, 1)
        lr = LogisticRegression(C=1.0, max_iter=200)
        lr.fit(logits, yt)
        return ("platt", lr)
    if kind == "isotonic":
        iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        iso.fit(rs, yt)
        return ("isotonic", iso)
    raise ValueError(f"Unknown calibrator: {kind}")


def _apply_calibrator(cal: tuple, raw_scores: np.ndarray) -> np.ndarray:
    kind, model = cal
    out = np.asarray(raw_scores, dtype=np.float64).copy()
    fin = np.isfinite(out)
    if not np.any(fin) or kind == "uncalibrated" or model is None:
        return out
    rs = np.clip(out[fin], 1e-6, 1.0 - 1e-6)
    if kind == "platt":
        logits = np.log(rs / (1.0 - rs)).reshape(-1, 1)
        out[fin] = model.predict_proba(logits)[:, 1]
    elif kind == "isotonic":
        out[fin] = model.predict(rs)
    return out


def _predict_bundle_scores(model, b: dict, n_cols: int, calibrator=("uncalibrated", None), stage2=None) -> np.ndarray:
    out = np.full(len(b["decision_ts"]), np.nan, dtype=np.float64)
    fr = b["is_fresh"]
    if not np.any(fr):
        return out
    Xf = b["X"][fr, :n_cols]
    raw = model.predict_proba(Xf)[:, 1]
    if stage2 is not None:
        s2_model, cand_th = stage2
        cm = raw >= cand_th
        if np.any(cm):
            X2 = np.column_stack([Xf[cm], raw[cm]])
            raw_refined = raw.copy()
            raw_refined[cm] = 0.5 * raw[cm] + 0.5 * s2_model.predict_proba(X2)[:, 1]
            raw = raw_refined
    out[fr] = _apply_calibrator(calibrator, raw)
    return out


def _build_grid_score_maps(
    bundles: list[dict],
    grid_bundles_by_pid: dict[str, dict],
    model,
    n_cols: int,
    calibrator=("uncalibrated", None),
    stage2=None,
) -> tuple[dict, dict, dict]:
    gs_map, gl_map, gf_map = {}, {}, {}
    for b in bundles:
        gb = grid_bundles_by_pid[b["pid"]]
        gs_map[b["pid"]] = _predict_bundle_scores(model, gb, n_cols, calibrator=calibrator, stage2=stage2)
        gl_map[b["pid"]] = gb["current_low_mask"]
        gf_map[b["pid"]] = gb["is_fresh"]
    return gs_map, gl_map, gf_map


def _select_candidate_policy(
    cal_bundles: list[dict],
    cal_scores: dict[str, np.ndarray],
    cal_g_sc: dict[str, np.ndarray],
    cal_g_low: dict[str, np.ndarray],
    cal_g_fr: dict[str, np.ndarray],
    policies: list[dict],
    target_recall: float = 0.80,
    scope: str = "all",
    unit_hours: float = 24.0,
) -> dict:
    """Section 4 selection rule on calibration-only excluded participants."""
    evals = []
    for pol in policies:
        ev = evaluate_policy_on_bundles_v4(
            cal_bundles, cal_scores, pol, scope=scope, unit_hours=unit_hours,
            grid_scores_by_pid=cal_g_sc, grid_low_by_pid=cal_g_low, grid_fresh_by_pid=cal_g_fr,
        )
        rp = ev["replay"]
        gm = ev["grid_v3_compat_metrics"]
        rec = rp["all_episode_recall"] or 0.0
        fhp = rp["first_hit_precision"] or 0.0
        fpd = rp["false_plus_dup_per_unit"] if rp["false_plus_dup_per_unit"] is not None else math.inf
        fpu = rp["false_per_unit"] if rp["false_per_unit"] is not None else math.inf
        lt = rp.get("lead_time_local") or {}
        med_l = float(lt.get("median_sec", 0.0))
        p10_l = float(lt.get("p10_sec", 0.0))
        evals.append((ev, rec, fhp, gm["precision"], fpd, fpu, med_l, p10_l, gm["issued_accuracy"] or 0.0, gm["coverage_adjusted_accuracy"] or 0.0))

    # Tier 1: Meets First Milestone core constraints on calibration (recall>=target, fpd<=2, lead, acc>0.90)
    t1 = [e for e in evals if e[1] >= target_recall and e[4] <= 2.0 and e[6] >= 600.0 and e[7] >= 240.0 and e[8] > 0.90 and e[9] > 0.90]
    if t1:
        # Highest first-hit precision, then window precision, fewer false, higher recall, higher p10 lead
        best = max(t1, key=lambda e: (e[2], e[3], -e[5], e[1], e[7]))
        return {"tier": "meets_m1_core_on_cal", "eval": best[0], "policy": best[0]["policy"]}

    # Tier 2: Lowest false+dup burden achieving >= target_recall and lead guardrails (acc>0.90)
    t2 = [e for e in evals if e[1] >= target_recall and e[6] >= 600.0 and e[7] >= 240.0 and e[8] > 0.90 and e[9] > 0.90]
    if t2:
        best = min(t2, key=lambda e: (e[4], -e[2], -e[3], -e[1]))
        return {"tier": "lowest_burden_at_target_recall_with_lead", "eval": best[0], "policy": best[0]["policy"]}

    # Tier 3: Lowest false+dup burden achieving >= target_recall (acc>0.90)
    t3 = [e for e in evals if e[1] >= target_recall and e[8] > 0.90 and e[9] > 0.90]
    if t3:
        best = min(t3, key=lambda e: (e[4], -e[2], -e[3], -e[1]))
        return {"tier": "lowest_burden_at_target_recall", "eval": best[0], "policy": best[0]["policy"]}

    # Fallback: best recall under 2.0 fpd/day
    t4 = [e for e in evals if e[4] <= 2.0 and e[8] > 0.90]
    if t4:
        best = max(t4, key=lambda e: (e[1], e[2], e[3]))
        return {"tier": "best_recall_under_2_fpd", "eval": best[0], "policy": best[0]["policy"]}
    best = max(evals, key=lambda e: (e[2], e[1]))
    return {"tier": "fallback_best_fhp", "eval": best[0], "policy": best[0]["policy"]}


def _policy_sweep_grid(include_override: bool = True) -> list[dict]:
    """Focused, isolated V4 notification policy grid for inner calibration selection."""
    pols: list[dict] = [{"name": "no_warning", "kind": "no_warning", "threshold": 1.01, "ongoing_low_mode": "inhibit_reset_state"}]
    for th in (0.18, 0.20, 0.22, 0.24, 0.255, 0.28, 0.30, 0.3262, 0.36, 0.40, 0.45):
        pols.append({"name": f"single_nolow@{th}", "kind": "single", "threshold": th, "ongoing_low_mode": "inhibit_reset_state"})
    for th in (0.18, 0.20, 0.22, 0.24, 0.255, 0.28, 0.30, 0.33, 0.36, 0.40):
        for rst in (0.10, 0.12, 0.15, 0.18, 0.20):
            if rst < th:
                for wait in (0, 300, 600, 900):
                    pols.append(
                        {
                            "name": f"hyst@{th}/r{rst}/w{wait}",
                            "kind": "hysteresis",
                            "threshold": th,
                            "reset_th": rst,
                            "min_wait_sec": wait,
                            "ongoing_low_mode": "inhibit_reset_state",
                        }
                    )
    # Confirm-on-new-reading (immediate high-risk + moderate confirmation on distinct newer sample)
    for hi, lo, rst, wait in (
        (0.32, 0.18, 0.12, 300),
        (0.32, 0.20, 0.12, 300),
        (0.35, 0.20, 0.15, 300),
        (0.35, 0.22, 0.15, 600),
        (0.40, 0.20, 0.12, 300),
        (0.40, 0.22, 0.15, 300),
        (0.45, 0.22, 0.12, 300),
        (0.45, 0.25, 0.15, 600),
        (0.30, 0.16, 0.10, 300),
        (0.30, 0.18, 0.12, 600),
        (0.28, 0.15, 0.10, 300),
    ):
        pols.append(
            {
                "name": f"conf@{hi}/{lo}/r{rst}/w{wait}",
                "kind": "confirm_hysteresis",
                "threshold": hi,
                "confirm_lo_th": lo,
                "confirm_max_gap_sec": 960,
                "reset_th": rst,
                "min_wait_sec": wait,
                "ongoing_low_mode": "inhibit_reset_state",
            }
        )
        if include_override:
            pols.append(
                {
                    "name": f"conf_ovr@{hi}/{lo}/r{rst}/w{wait}/o{min(0.85, hi+0.25):.2f}",
                    "kind": "confirm_hysteresis",
                    "threshold": hi,
                    "confirm_lo_th": lo,
                    "confirm_max_gap_sec": 960,
                    "reset_th": rst,
                    "min_wait_sec": wait,
                    "override_th": round(min(0.85, hi + 0.25), 2),
                    "ongoing_low_mode": "inhibit_reset_state",
                }
            )
    return pols


def _fast_select_policy(
    cal_bundles: list[dict],
    cal_scores: dict[str, np.ndarray],
    policies: list[dict],
    target_recall: float = 0.80,
    scope: str = "all",
    unit_hours: float = 24.0,
) -> dict:
    """Ultra-fast inner replay sweep (skips redundant grid evaluation during inner search)."""
    candidates = []
    for pol in policies:
        # Lightweight native-only sweep
        ev = evaluate_policy_on_bundles_v4(
            cal_bundles, cal_scores, pol, scope=scope, unit_hours=unit_hours,
        )
        rp = ev["replay"]
        gm = ev["grid_v3_compat_metrics"]
        rec = rp["all_episode_recall"] or 0.0
        fhp = rp["first_hit_precision"] or 0.0
        fpd = rp["false_plus_dup_per_unit"] if rp["false_plus_dup_per_unit"] is not None else math.inf
        fpu = rp["false_per_unit"] if rp["false_per_unit"] is not None else math.inf
        lt = rp.get("lead_time_local") or {}
        med_l = float(lt.get("median_sec", 0.0))
        p10_l = float(lt.get("p10_sec", 0.0))
        i_acc = gm["issued_accuracy"] or 0.0
        c_acc = gm["coverage_adjusted_accuracy"] or 0.0
        candidates.append((pol, rec, fhp, gm["precision"], fpd, fpu, med_l, p10_l, i_acc, c_acc))

    t1 = [c for c in candidates if c[1] >= target_recall and c[4] <= 2.0 and c[6] >= 600.0 and c[7] >= 240.0 and c[8] > 0.90 and c[9] > 0.90]
    if t1:
        b = max(t1, key=lambda c: (c[2], c[3], -c[5], c[1], c[7]))
        return {"tier": "meets_m1_core_on_cal", "policy": b[0]}
    t2 = [c for c in candidates if c[1] >= target_recall and c[6] >= 600.0 and c[7] >= 240.0 and c[8] > 0.90 and c[9] > 0.90]
    if t2:
        b = min(t2, key=lambda c: (c[4], -c[2], -c[3], -c[1]))
        return {"tier": "lowest_burden_at_target_recall_with_lead", "policy": b[0]}
    t3 = [c for c in candidates if c[1] >= target_recall and c[8] > 0.90 and c[9] > 0.90]
    if t3:
        b = min(t3, key=lambda c: (c[4], -c[2], -c[3], -c[1]))
        return {"tier": "lowest_burden_at_target_recall", "policy": b[0]}
    t4 = [c for c in candidates if c[4] <= 2.0 and c[8] > 0.90]
    if t4:
        b = max(t4, key=lambda c: (c[1], c[2], c[3]))
        return {"tier": "best_recall_under_2_fpd", "policy": b[0]}
    b = max(candidates, key=lambda c: (c[2], c[1]))
    return {"tier": "fallback_best_fhp", "policy": b[0]}


def _write_private_ledgers(bundles: list[dict], eval_entry: dict, out_dir: Path, prefix: str) -> dict:
    """Save separate event and warning ledgers (gitignored under ml/artifacts/cgm_v4/*ledger*)."""
    ev_rows = []
    pr_map = {r["participant_id"]: r for r in eval_entry["per_participant_raw"]}
    for b in bundles:
        pr = pr_map[b["pid"]]
        fw = pr["first_warn_by_ep"]
        fcg = pr["first_cg_by_ep"]
        for ep in b["episodes"]:
            eid = int(ep["event_id"])
            wt = fw.get(eid)
            cgt = fcg.get(eid)
            ev_rows.append(
                {
                    "participant_id": b["pid"],
                    "source": b["source"],
                    "event_id": eid,
                    "onset_ts": ep["onset_ts"],
                    "preceding_non_low_ts": ep["preceding_non_low_ts"],
                    "scope": ep["scope"],
                    "sustained_low_15m": ep["sustained_low_15m"],
                    "first_warning_ts": "" if wt is None else wt,
                    "first_lead_sec": "" if wt is None else (int(ep["onset_ts"]) - int(wt)),
                    "warning_in_uncertain_interval": int(wt is not None and wt >= int(ep["preceding_non_low_ts"])),
                    "first_caregiver_receipt_ts": "" if cgt is None else cgt,
                    "hit": int(wt is not None),
                }
            )
    ev_path = out_dir / f"{prefix}_event_ledger.csv"
    if ev_rows:
        with ev_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(ev_rows[0].keys()))
            w.writeheader()
            w.writerows(ev_rows)
    w_rows = eval_entry.get("warning_ledger", [])
    w_path = out_dir / f"{prefix}_warning_ledger.csv"
    if w_rows:
        with w_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(w_rows[0].keys()))
            w.writeheader()
            w.writerows(w_rows)
    return {"event_ledger_rows": len(ev_rows), "warning_ledger_rows": len(w_rows)}


def _build_golden_trace(bundle: dict, model, n_cols: int, calibrator, policy: dict, out_path: Path) -> None:
    """Export small deterministic receipt trace for Python vs Android CgmReplayAdapter parity."""
    st = bundle["stream"]
    # Pick a contiguous window containing at least one low crossing
    eps = bundle["episodes"]
    center = int(eps[0]["onset_ts"]) if eps else int(st.meas_ts_sec[min(50, len(st.meas_ts_sec) - 1)])
    m_mask = (st.meas_ts_sec >= center - 7200) & (st.meas_ts_sec <= center + 3600)
    m_ts = st.meas_ts_sec[m_mask]
    r_ts = st.receipt_ts_sec[m_mask]
    bg = st.bg_mmol_l[m_mask]
    # Evaluate policy on those receipts
    d_mask = (bundle["decision_ts"] >= center - 7200) & (bundle["decision_ts"] <= center + 3600)
    dts = bundle["decision_ts"][d_mask]
    sc = _predict_bundle_scores(model, bundle, n_cols, calibrator=calibrator)[d_mask]
    mts = bundle["latest_meas_ts"][d_mask]
    fr = bundle["is_fresh"][d_mask]
    cl = bundle["current_low_mask"][d_mask]
    res = apply_policy_v4(dts, sc, mts, fr, cl, policy, return_reasons=True)
    trace = {
        "participant_redacted": "GOLDEN_TRACE_01",
        "policy": policy,
        "readings": [
            {"meas_ts": int(a), "receipt_ts": int(b), "bg_mmol_l": round(float(c), 3)}
            for a, b, c in zip(m_ts[:60], r_ts[:60], bg[:60])
        ],
        "decisions": [
            {
                "decision_ts": int(t),
                "score": None if not np.isfinite(s) else round(float(s), 6),
                "latest_meas_ts": int(lm),
                "is_fresh": bool(f),
                "is_current_low": bool(c),
                "fired": bool(fi),
                "reason": str(rn),
            }
            for t, s, lm, f, c, fi, rn in zip(
                dts[:60], sc[:60], mts[:60], fr[:60], cl[:60], res["fired"][:60], res["suppress_reasons"][:60]
            )
        ],
    }
    out_path.write_text(json.dumps(trace, indent=2), encoding="utf-8")


def run_v4(out_dir: Path = OUT_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    print("=== DiaControl CGM V4 Precision Pipeline ===", flush=True)

    # Source hashes & frozen cohort split manifest
    source_hashes = {
        "brist1d_open_zip_sha256": _sha256_file(DEFAULT_BRISTOL_ZIP),
        "uom_glucose_files_count": len(list((DEFAULT_UOM_DIR / "Glucose Data").glob("UoMGlucose*.csv"))),
        "v3_evaluation_sha256": _sha256_file(V3_EVAL_PATH),
    }

    print("1. Loading streams & building causal V4 feature bundles (grid_15m + on_receipt)...", flush=True)
    streams = load_all_cgm_streams(delay_sec=PRIMARY_DELAY_SEC)
    b15_list = [_prepare_bundle(st, "grid_15m", include_recovery=True) for st in streams]
    brec_list = [_prepare_bundle(st, "on_receipt", include_recovery=True) for st in streams]
    b15_by_pid = {b["pid"]: b for b in b15_list}
    brec_by_pid = {b["pid"]: b for b in brec_list}
    pids = np.array([b["pid"] for b in b15_list])

    gkf = GroupKFold(n_splits=5)
    outer_splits = [(list(tr), list(te)) for tr, te in gkf.split(pids, np.zeros(len(pids)), pids)]
    split_manifest = {
        f"outer_fold_{fi}": {
            "train_pids": [str(pids[i]) for i in tr],
            "test_pids": [str(pids[i]) for i in te],
        }
        for fi, (tr, te) in enumerate(outer_splits)
    }

    # ------------------------------------------------------------------
    # Section 1: Reproduce exact V3 baseline (grid_15m model -> on_receipt & grid_15m)
    # ------------------------------------------------------------------
    print("2. Reproducing exact V3 baseline models & verifying saved V3 counts...", flush=True)
    v3_rec_oof: dict[str, np.ndarray] = {}
    v3_g15_oof: dict[str, np.ndarray] = {}
    v3_g15_low = {b["pid"]: b["current_low_mask"] for b in b15_list}
    v3_g15_fr = {b["pid"]: b["is_fresh"] for b in b15_list}
    for fi, (tr_i, te_i) in enumerate(outer_splits):
        X_tr = np.vstack([b15_list[i]["X"][:, :_V3_DIM] for i in tr_i])
        y_tr = np.concatenate([b15_list[i]["y30"] for i in tr_i])
        km = (y_tr == 0) | (y_tr == 1)
        m_v3 = _make_hgb(max_iter=240, max_leaf_nodes=31, seed=42 + fi)
        m_v3.fit(X_tr[km], y_tr[km])
        for i in te_i:
            p = b15_list[i]["pid"]
            v3_g15_oof[p] = _predict_bundle_scores(m_v3, b15_list[i], _V3_DIM)
            v3_rec_oof[p] = _predict_bundle_scores(m_v3, brec_list[i], _V3_DIM)

    v3_pol_rec = {"name": "v3_single@0.3262", "kind": "single", "threshold": V3_ON_RECEIPT_TH, "ongoing_low_mode": "none"}
    v3_rec_eval = evaluate_policy_on_bundles_v4(
        brec_list, v3_rec_oof, v3_pol_rec, scope="all", unit_hours=24.0,
        grid_scores_by_pid=v3_g15_oof, grid_low_by_pid=v3_g15_low, grid_fresh_by_pid=v3_g15_fr,
        keep_warning_ledger=True,
    )
    v3_g15_eval = evaluate_policy_on_bundles_v4(
        b15_list, v3_g15_oof, v3_pol_rec, scope="all", unit_hours=24.0,
        grid_scores_by_pid=v3_g15_oof, grid_low_by_pid=v3_g15_low, grid_fresh_by_pid=v3_g15_fr,
    )
    v3_rec_ov_eval = evaluate_policy_on_bundles_v4(
        brec_list, v3_rec_oof, v3_pol_rec, scope="overnight", unit_hours=9.0,
        grid_scores_by_pid=v3_g15_oof, grid_low_by_pid=v3_g15_low, grid_fresh_by_pid=v3_g15_fr,
    )
    v3_saved = json.loads(V3_EVAL_PATH.read_text(encoding="utf-8"))["schedule_comparison"]["on_receipt"]["all_day_ref_2_per_24h"]
    v3_repro_ok = (
        v3_rec_eval["replay"]["episodes_warned_local"] == v3_saved["replay"]["episodes_warned_local"]
        and v3_rec_eval["replay"]["false_local_incidents"] == v3_saved["replay"]["false_local_incidents"]
        and v3_rec_eval["replay"]["duplicate_interruptions"] == v3_saved["replay"]["duplicate_interruptions"]
        and v3_rec_eval["grid_v3_compat_metrics"]["tp"] == v3_saved["grid_metrics"]["tp"]
        and v3_rec_eval["grid_v3_compat_metrics"]["fp"] == v3_saved["grid_metrics"]["fp"]
    )
    print(
        f"  V3 exact reproduction match: {v3_repro_ok} | hits={v3_rec_eval['replay']['episodes_warned_local']} "
        f"false={v3_rec_eval['replay']['false_local_incidents']} dup={v3_rec_eval['replay']['duplicate_interruptions']} "
        f"TP={v3_rec_eval['grid_v3_compat_metrics']['tp']} FP={v3_rec_eval['grid_v3_compat_metrics']['fp']}",
        flush=True,
    )
    _write_private_ledgers(brec_list, v3_rec_eval, out_dir, "v3_on_receipt")

    # ------------------------------------------------------------------
    # Section 2: Ongoing-low & notification policy ablations on existing V3 model
    # ------------------------------------------------------------------
    print("3. Running Section 2 policy & ongoing-low ablations on V3 model (on_receipt)...", flush=True)
    sec2_policies = [
        ("v3_baseline", v3_pol_rec),
        ("excl_low_zero_score", {"name": "excl_low_zero_score", "kind": "single", "threshold": V3_ON_RECEIPT_TH, "ongoing_low_mode": "zero_score"}),
        ("excl_low_inhibit_keep_state", {"name": "excl_low_inhibit_keep", "kind": "single", "threshold": V3_ON_RECEIPT_TH, "ongoing_low_mode": "inhibit_keep_state"}),
        ("excl_low_inhibit_reset_state", {"name": "excl_low_inhibit_reset", "kind": "single", "threshold": V3_ON_RECEIPT_TH, "ongoing_low_mode": "inhibit_reset_state"}),
        ("plan_th0255_r020_w5m", {"name": "plan_0255_r020_w300", "kind": "hysteresis", "threshold": 0.255, "reset_th": 0.20, "min_wait_sec": 300, "ongoing_low_mode": "inhibit_reset_state"}),
        ("plan_th0255_r015_w10m", {"name": "plan_0255_r015_w600", "kind": "hysteresis", "threshold": 0.255, "reset_th": 0.15, "min_wait_sec": 600, "ongoing_low_mode": "inhibit_reset_state"}),
        ("confirm_hi045_lo022_r015_w5m", {"name": "confirm_045_022_r015_w300", "kind": "confirm_hysteresis", "threshold": 0.45, "confirm_lo_th": 0.22, "confirm_max_gap_sec": 960, "reset_th": 0.15, "min_wait_sec": 300, "ongoing_low_mode": "inhibit_reset_state"}),
        ("confirm_hi045_lo022_r015_w5m_ovr065", {"name": "confirm_ovr_045_022_r015_w300_o065", "kind": "confirm_hysteresis", "threshold": 0.45, "confirm_lo_th": 0.22, "confirm_max_gap_sec": 960, "reset_th": 0.15, "min_wait_sec": 300, "override_th": 0.65, "ongoing_low_mode": "inhibit_reset_state"}),
    ]
    sec2_results = {}
    for label, pol in sec2_policies:
        ev = evaluate_policy_on_bundles_v4(
            brec_list, v3_rec_oof, pol, scope="all", unit_hours=24.0,
            grid_scores_by_pid=v3_g15_oof, grid_low_by_pid=v3_g15_low, grid_fresh_by_pid=v3_g15_fr,
        )
        sec2_results[label] = {
            **_strip_eval(ev),
            "diff_vs_v3": diff_episode_outcomes(ev["per_participant_raw"], v3_rec_eval["per_participant_raw"]),
        }
        rp = ev["replay"]
        print(
            f"  [{label:36s}] Hits={rp['episodes_warned_local']} ({rp['all_episode_recall']:.2%}) "
            f"False/d={rp['false_per_unit']:.2f} F+D/d={rp['false_plus_dup_per_unit']:.2f} "
            f"FHP={rp['first_hit_precision']:.2%}",
            flush=True,
        )

    # Isolated 2D grid: reset_th x min_wait_sec at trigger=0.255
    sec2_isolated_grid = []
    for rst in (None, 0.22, 0.20, 0.17, 0.15, 0.12):
        for wait in (0, 300, 600, 900):
            pol = {"name": f"iso_r{rst}_w{wait}", "kind": "hysteresis", "threshold": 0.255, "reset_th": rst, "min_wait_sec": wait, "ongoing_low_mode": "inhibit_reset_state"}
            ev = evaluate_policy_on_bundles_v4(brec_list, v3_rec_oof, pol, scope="all", unit_hours=24.0)
            rp = ev["replay"]
            sec2_isolated_grid.append(
                {
                    "reset_th": rst,
                    "min_wait_sec": wait,
                    "hits": rp["episodes_warned_local"],
                    "all_episode_recall": rp["all_episode_recall"],
                    "false_per_day": rp["false_per_unit"],
                    "false_plus_dup_per_day": rp["false_plus_dup_per_unit"],
                    "duplicates": rp["duplicate_interruptions"],
                    "first_hit_precision": rp["first_hit_precision"],
                    "p10_lead_sec": rp["lead_time_local"]["p10_sec"] if rp["lead_time_local"] else None,
                    "median_lead_sec": rp["lead_time_local"]["median_sec"] if rp["lead_time_local"] else None,
                }
            )

    # ------------------------------------------------------------------
    # Section 3: One-factor-at-a-time discrimination experiments A-D (on-receipt outer OOF)
    # ------------------------------------------------------------------
    print("4. Running Section 3 Experiments A-D (strict outer participant CV)...", flush=True)
    # Comparator policy matching plan Section 2 first comparator
    comp_pol = {"name": "comp_hyst@0.255/r0.20/w300", "kind": "hysteresis", "threshold": 0.255, "reset_th": 0.20, "min_wait_sec": 300, "ongoing_low_mode": "inhibit_reset_state"}
    exp_results: dict[str, dict] = {}
    hard_neg_categories_agg: dict[str, int] = {}

    def _run_oof_variant(
        name: str,
        train_on_receipt: bool,
        n_cols: int,
        weight_mode: str = "uniform",
        hard_neg: bool = False,
        calibrator_kind: str = "uncalibrated",
        use_stage2: bool = False,
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
        rec_oof: dict[str, np.ndarray] = {}
        g15_oof: dict[str, np.ndarray] = {}
        for fi, (tr_i, te_i) in enumerate(outer_splits):
            tr_src = [brec_list[i] for i in tr_i] if train_on_receipt else [b15_list[i] for i in tr_i]
            X_tr_full = np.vstack([b["X"] for b in tr_src])
            X_tr = X_tr_full[:, :n_cols]
            y_tr = np.concatenate([b["y30"] for b in tr_src])
            w_all = _compute_sample_weights(tr_src, mode=weight_mode)
            km = (y_tr == 0) | (y_tr == 1)
            X_km, y_km, w_km = X_tr[km], y_tr[km], w_all[km]
            X_km_full = X_tr_full[km]

            # Inner 3-fold participant CV inside outer train ONLY (for hard-neg, calibration, stage2)
            cal_obj = ("uncalibrated", None)
            s2_obj = None
            if hard_neg or calibrator_kind != "uncalibrated" or use_stage2:
                g_tr = np.concatenate([np.full(len(b["decision_ts"]), b["pid"]) for b in tr_src])[km]
                in_oof = np.full(len(y_km), np.nan, dtype=np.float64)
                igkf = GroupKFold(n_splits=3)
                for itr, iva in igkf.split(X_km, y_km, g_tr):
                    im = _make_hgb(max_iter=150, max_leaf_nodes=31, seed=100 + fi)
                    im.fit(X_km[itr], y_km[itr], sample_weight=w_km[itr])
                    in_oof[iva] = im.predict_proba(X_km[iva])[:, 1]
                if hard_neg:
                    hn_w, cats = _classify_hard_negatives(X_km_full, y_km, in_oof, th=0.20)
                    for ck, cv in cats.items():
                        hard_neg_categories_agg[ck] = hard_neg_categories_agg.get(ck, 0) + cv
                    w_km = w_km * hn_w
                if use_stage2:
                    cm = np.isfinite(in_oof) & (in_oof >= 0.12)
                    if int(np.sum(cm)) >= 100 and len(np.unique(y_km[cm])) == 2:
                        s2_m = _make_hgb(max_iter=120, max_leaf_nodes=15, seed=200 + fi)
                        s2_m.fit(np.column_stack([X_km[cm], in_oof[cm]]), y_km[cm])
                        s2_obj = (s2_m, 0.12)
                if calibrator_kind != "uncalibrated":
                    cal_obj = _fit_calibrator(calibrator_kind, in_oof, y_km)

            m = _make_hgb(max_iter=200, max_leaf_nodes=31, seed=42 + fi)
            m.fit(X_km, y_km, sample_weight=w_km)
            for i in te_i:
                p = brec_list[i]["pid"]
                rec_oof[p] = _predict_bundle_scores(m, brec_list[i], n_cols, calibrator=cal_obj, stage2=s2_obj)
                g15_oof[p] = _predict_bundle_scores(m, b15_list[i], n_cols, calibrator=cal_obj, stage2=s2_obj)

        ev = evaluate_policy_on_bundles_v4(
            brec_list, rec_oof, comp_pol, scope="all", unit_hours=24.0,
            grid_scores_by_pid=g15_oof, grid_low_by_pid=v3_g15_low, grid_fresh_by_pid=v3_g15_fr,
        )
        # Also evaluate matched-recall (80% & 85%) single-low-excluded operating points for fair comparison
        gp = ev["grid_primary_metrics"]
        rp = ev["replay"]
        print(
            f"  [Exp {name:28s}] G_PR={gp['pr_auc']} G_ROC={gp['roc_auc']} Brier={gp['brier_score']} "
            f"G_Prec={gp['precision']:.3f} Hits={rp['episodes_warned_local']} ({rp['all_episode_recall']:.2%}) "
            f"F+D/d={rp['false_plus_dup_per_unit']:.2f} FHP={rp['first_hit_precision']:.2%}",
            flush=True,
        )
        exp_results[name] = _strip_eval(ev)
        return rec_oof, g15_oof, ev

    oof_a_unw_rec, oof_a_unw_g, _ = _run_oof_variant("A1_receipt_uniform_v3f", True, _V3_DIM, "uniform")
    _run_oof_variant("A2_receipt_episode_w_v3f", True, _V3_DIM, "episode")
    _run_oof_variant("A3_receipt_person_w_v3f", True, _V3_DIM, "person")
    _run_oof_variant("B1_receipt_hard_neg_v3f", True, _V3_DIM, "uniform", hard_neg=True)
    oof_c_rec, oof_c_g, _ = _run_oof_variant("C1_receipt_recovery_v4f", True, len(FEATURE_COLS_V4), "uniform")
    _run_oof_variant("C2_receipt_v4f_stage2", True, len(FEATURE_COLS_V4), "uniform", use_stage2=True)
    _run_oof_variant("D1_receipt_v4f_platt", True, len(FEATURE_COLS_V4), "uniform", calibrator_kind="platt")
    _run_oof_variant("D2_receipt_v4f_isotonic", True, len(FEATURE_COLS_V4), "uniform", calibrator_kind="isotonic")

    # ------------------------------------------------------------------
    # Section 4: STRICT NESTED OUTER CV (inner-only model, calibration & policy selection!)
    # ------------------------------------------------------------------
    print("5. Running strict nested 5-fold outer CV (inner-only selection -> frozen outer eval)...", flush=True)
    inner_pol_grid = _policy_sweep_grid(include_override=True)
    nested_rec_oof: dict[str, np.ndarray] = {}
    nested_g15_oof: dict[str, np.ndarray] = {}
    nested_fold_records: list[dict] = []
    outer_fold_pipelines: list[tuple[list[int], object, int, tuple]] = []
    nested_all_day_parts: list[dict] = []
    nested_overnight_parts: list[dict] = []
    nested_ov_only_pol_parts: list[dict] = []
    nested_warn_ledger: list[dict] = []

    # Candidate configs evaluated strictly inside each outer training fold
    inner_candidates = [
        ("v3f_uniform_uncal", _V3_DIM, "uniform", False, "uncalibrated"),
        ("v4f_uniform_uncal", len(FEATURE_COLS_V4), "uniform", False, "uncalibrated"),
        ("v4f_uniform_platt", len(FEATURE_COLS_V4), "uniform", False, "platt"),
        ("v4f_hardneg_uncal", len(FEATURE_COLS_V4), "uniform", True, "uncalibrated"),
    ]

    for fi, (tr_i, te_i) in enumerate(outer_splits):
        tr_bundles = [brec_list[i] for i in tr_i]
        te_bundles = [brec_list[i] for i in te_i]
        X_tr = np.vstack([b["X"] for b in tr_bundles])
        y_tr = np.concatenate([b["y30"] for b in tr_bundles])
        g_tr_full = np.concatenate([np.full(len(b["decision_ts"]), b["pid"]) for b in tr_bundles])
        km = (y_tr == 0) | (y_tr == 1)

        # Generate 3-fold inner OOF predictions strictly among outer training participants
        igkf = GroupKFold(n_splits=3)
        inner_splits = list(igkf.split(tr_bundles, np.zeros(len(tr_bundles)), [b["pid"] for b in tr_bundles]))

        best_cand = None
        best_pr = -1.0
        best_inner_oof = None
        best_cal_kind = "uncalibrated"
        best_n_cols = len(FEATURE_COLS_V4)
        best_w_mode = "uniform"
        best_hn = False

        # Inner candidate comparison (model/features/hard-neg ranked strictly by inner OOF PR-AUC)
        in_y_all = np.concatenate([b["y30"] for b in tr_bundles])
        for cname, n_cols, w_mode, hn, ckind in inner_candidates:
            if ckind != "uncalibrated":
                continue  # Monotone calibration selected by Brier score below
            in_oof_by_pid: dict[str, np.ndarray] = {}
            for itr_r, iva_r in inner_splits:
                ib_tr = [tr_bundles[r] for r in itr_r]
                ib_va = [tr_bundles[r] for r in iva_r]
                Xi = np.vstack([b["X"][:, :n_cols] for b in ib_tr])
                yi = np.concatenate([b["y30"] for b in ib_tr])
                wi = _compute_sample_weights(ib_tr, mode=w_mode)
                ki = (yi == 0) | (yi == 1)
                im = _make_hgb(max_iter=150, max_leaf_nodes=31, seed=300 + fi)
                im.fit(Xi[ki], yi[ki], sample_weight=wi[ki])
                for b in ib_va:
                    in_oof_by_pid[b["pid"]] = _predict_bundle_scores(im, b, n_cols)
            in_s = np.concatenate([in_oof_by_pid[b["pid"]] for b in tr_bundles])
            in_k = ((in_y_all == 0) | (in_y_all == 1)) & np.isfinite(in_s)
            pr_val = float(average_precision_score(in_y_all[in_k], in_s[in_k])) if np.any(in_y_all[in_k] == 1) else 0.0
            if pr_val > best_pr:
                best_pr = pr_val
                best_cand = cname
                best_inner_oof = in_oof_by_pid
                best_n_cols = n_cols
                best_w_mode = w_mode
                best_hn = hn

        # Choose calibrator strictly on inner OOF excluded participants by lowest Brier score
        in_s_all = np.concatenate([best_inner_oof[b["pid"]] for b in tr_bundles])
        in_k_cal = ((in_y_all == 0) | (in_y_all == 1)) & np.isfinite(in_s_all)
        best_brier = math.inf
        best_cal_obj = ("uncalibrated", None)
        best_cal_kind = "uncalibrated"
        for ck in ("uncalibrated", "platt", "isotonic"):
            cobj = _fit_calibrator(ck, in_s_all, in_y_all)
            cs = np.clip(_apply_calibrator(cobj, in_s_all[in_k_cal]), 1e-7, 1.0 - 1e-7)
            bs = float(brier_score_loss(in_y_all[in_k_cal], cs))
            if bs < best_brier:
                best_brier = bs
                best_cal_obj = cobj
                best_cal_kind = ck
        best_cand = f"{best_cand}+{best_cal_kind}"
        cal_obj = best_cal_obj
        cal_in_oof = {b["pid"]: _apply_calibrator(cal_obj, best_inner_oof[b["pid"]]) for b in tr_bundles}

        # Select winning all-day & overnight-specific policies strictly on inner OOF!
        sel_all = _fast_select_policy(tr_bundles, cal_in_oof, inner_pol_grid, target_recall=0.80, scope="all", unit_hours=24.0)
        sel_ov = _fast_select_policy(tr_bundles, cal_in_oof, inner_pol_grid, target_recall=0.80, scope="overnight", unit_hours=9.0)

        # Fit frozen model on outer training fold only
        w_tr_all = _compute_sample_weights(tr_bundles, mode=best_w_mode)
        X_km, y_km, w_km = X_tr[km, :best_n_cols], y_tr[km], w_tr_all[km]
        if best_hn:
            in_s_km = in_s_all[km]
            hn_w, _ = _classify_hard_negatives(X_tr[km], y_km, in_s_km, th=0.20)
            w_km = w_km * hn_w
        frozen_model = _make_hgb(max_iter=200, max_leaf_nodes=31, seed=42 + fi)
        frozen_model.fit(X_km, y_km, sample_weight=w_km)
        outer_fold_pipelines.append((list(te_i), frozen_model, best_n_cols, cal_obj))

        # Score outer fold ONCE (completely untouched!)
        te_sc_rec = {b["pid"]: _predict_bundle_scores(frozen_model, b, best_n_cols, calibrator=cal_obj) for b in te_bundles}
        te_g_b = [b15_by_pid[b["pid"]] for b in te_bundles]
        te_sc_g15 = {gb["pid"]: _predict_bundle_scores(frozen_model, gb, best_n_cols, calibrator=cal_obj) for gb in te_g_b}
        for p, s in te_sc_rec.items():
            nested_rec_oof[p] = s
        for p, s in te_sc_g15.items():
            nested_g15_oof[p] = s

        ev_all = evaluate_policy_on_bundles_v4(
            te_bundles, te_sc_rec, sel_all["policy"], scope="all", unit_hours=24.0,
            grid_scores_by_pid=te_sc_g15, grid_low_by_pid=v3_g15_low, grid_fresh_by_pid=v3_g15_fr,
            keep_warning_ledger=True,
        )
        ev_ov = evaluate_policy_on_bundles_v4(
            te_bundles, te_sc_rec, sel_all["policy"], scope="overnight", unit_hours=9.0,
            grid_scores_by_pid=te_sc_g15, grid_low_by_pid=v3_g15_low, grid_fresh_by_pid=v3_g15_fr,
        )
        ev_ov_pol = evaluate_policy_on_bundles_v4(
            te_bundles, te_sc_rec, sel_ov["policy"], scope="overnight", unit_hours=9.0,
            grid_scores_by_pid=te_sc_g15, grid_low_by_pid=v3_g15_low, grid_fresh_by_pid=v3_g15_fr,
        )
        nested_all_day_parts.extend(ev_all["per_participant_raw"])
        nested_overnight_parts.extend(ev_ov["per_participant_raw"])
        nested_ov_only_pol_parts.extend(ev_ov_pol["per_participant_raw"])
        nested_warn_ledger.extend(ev_all.get("warning_ledger", []))

        nested_fold_records.append(
            {
                "fold": fi,
                "test_pids": [b["pid"] for b in te_bundles],
                "selected_candidate": best_cand,
                "inner_oof_pr_auc": round(best_pr, 5),
                "selected_policy_all_day": sel_all["policy"],
                "selected_policy_all_day_tier": sel_all["tier"],
                "selected_policy_overnight": sel_ov["policy"],
                "outer_all_day_replay": {k: v for k, v in ev_all["replay"].items() if k != "lead_time_local"},
                "outer_all_day_grid_primary": ev_all["grid_primary_metrics"],
                "outer_all_day_grid_v3_compat": ev_all["grid_v3_compat_metrics"],
                "outer_all_day_native": ev_all["native_metrics"],
                "outer_overnight_replay": ev_ov["replay"],
            }
        )
        print(
            f"  Fold {fi+1}/5 selected={best_cand} pol={sel_all['policy']['name']} ({sel_all['tier']}) | "
            f"Outer Hits={ev_all['replay']['episodes_warned_local']}/{ev_all['replay']['all_in_scope_episodes']} "
            f"F+D/d={ev_all['replay']['false_plus_dup_per_unit']} FHP={ev_all['replay']['first_hit_precision']}",
            flush=True,
        )

    # Aggregate strictly-nested outer predictions (using each fold's OWN frozen policy!)
    def _agg_nested_parts(parts: list[dict], unit_hours: float) -> dict:
        tot_h = sum(r["monitored_hours"] for r in parts)
        denom = max(1e-9, tot_h / unit_hours)
        all_ep = sum(r["all_in_scope_episodes"] for r in parts)
        hits = sum(r["episodes_warned_local"] for r in parts)
        cg = sum(r["episodes_warned_caregiver_before_onset"] for r in parts)
        cg_l = sum(r["episodes_late_caregiver"] for r in parts)
        oos = sum(r["out_of_scope_hits"] for r in parts)
        unc = sum(r["warnings_in_uncertain_interval"] for r in parts)
        fp = sum(r["false_local_incidents"] for r in parts)
        dup = sum(r["duplicate_interruptions"] for r in parts)
        unadj = sum(r["unadjudicated_warnings"] for r in parts)
        tiw = sum(r["time_in_warning_sec"] for r in parts)
        ovr = sum(r["override_count"] for r in parts)
        fpu_l = [r["false_per_unit"] for r in parts if r["false_per_unit"] is not None]
        fpd_l = [r["false_plus_dup_per_unit"] for r in parts if r["false_plus_dup_per_unit"] is not None]
        lt_loc = [x for r in parts for x in r["lead_time_local_sec"]]
        lt_cg = [x for r in parts for x in r["lead_time_caregiver_sec"]]
        def _lts(arr):
            if not arr:
                return None
            a = np.asarray(arr, dtype=np.float64)
            ge5 = int(np.sum(a >= 300.0))
            return {
                "count": int(len(a)),
                "min_sec": round(float(a.min()), 1),
                "p10_sec": round(float(np.percentile(a, 10)), 1),
                "median_sec": round(float(np.median(a)), 1),
                "max_sec": round(float(a.max()), 1),
                "ge_5min_early_count": ge5,
                "frac_warned_ge_5min_early": round(ge5 / len(a), 5),
                "frac_all_episodes_ge_5min_early": round(ge5 / max(1, all_ep), 5),
            }
        cls_w = hits + fp + dup
        return {
            "unit_hours": unit_hours,
            "monitored_hours": round(tot_h, 2),
            "participants": len(parts),
            "all_in_scope_episodes": all_ep,
            "episodes_warned_local": hits,
            "episodes_missed_local": all_ep - hits,
            "all_episode_recall": round(hits / max(1, all_ep), 5),
            "episodes_warned_caregiver_before_onset": cg,
            "caregiver_before_onset_rate": round(cg / max(1, all_ep), 5),
            "episodes_late_caregiver": cg_l,
            "out_of_scope_hits": oos,
            "warnings_in_uncertain_interval": unc,
            "false_local_incidents": fp,
            "duplicate_interruptions": dup,
            "false_plus_duplicate": fp + dup,
            "unadjudicated_warnings": unadj,
            "first_hit_precision": round(hits / max(1, cls_w), 5),
            "first_hit_precision_excl_dup": round(hits / max(1, hits + fp), 5),
            "first_hit_precision_incl_unadj": round(hits / max(1, cls_w + unadj), 5),
            "false_per_unit": round(fp / denom, 4),
            "false_per_unit_worst_case": round((fp + unadj) / denom, 4),
            "false_plus_dup_per_unit": round((fp + dup) / denom, 4),
            "worst_decile_false_per_unit": round(float(np.percentile(fpu_l, 90)), 4) if fpu_l else None,
            "worst_decile_false_plus_dup_per_unit": round(float(np.percentile(fpd_l, 90)), 4) if fpd_l else None,
            "median_false_per_unit": round(float(np.median(fpu_l)), 4) if fpu_l else None,
            "time_in_warning_sec": int(tiw),
            "time_in_warning_pct": round(tiw / max(1.0, tot_h * 3600.0) * 100.0, 4),
            "override_count": int(ovr),
            "lead_time_local": _lts(lt_loc),
            "lead_time_caregiver": _lts(lt_cg),
        }

    # Aggregate window confusion matrices across outer folds (each fold uses its own frozen threshold!)
    def _agg_grid_folds(key: str) -> dict:
        tp = sum(fr[key]["tp"] for fr in nested_fold_records)
        tn = sum(fr[key]["tn"] for fr in nested_fold_records)
        fp = sum(fr[key]["fp"] for fr in nested_fold_records)
        fn = sum(fr[key]["fn"] for fr in nested_fold_records)
        abst = sum(fr[key]["abstained_windows"] for fr in nested_fold_records)
        pos = sum(fr[key]["positives_known"] for fr in nested_fold_records)
        iss = tp + tn + fp + fn
        kn = iss + abst
        rec = tp / max(1, tp + fn)
        spec = tn / max(1, tn + fp)
        prec = tp / max(1, tp + fp)
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        mcc_d = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
        return {
            "known_windows": kn, "issued_windows": iss, "abstained_windows": abst,
            "decision_coverage": round(iss / max(1, kn), 5), "positives_known": pos,
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "issued_accuracy": round((tp + tn) / max(1, iss), 5),
            "coverage_adjusted_accuracy": round((tp + tn) / max(1, kn), 5),
            "always_negative_accuracy": round((kn - pos) / max(1, kn), 5),
            "balanced_accuracy": round(0.5 * (rec + spec), 5),
            "precision": round(prec, 5), "recall": round(rec, 5), "f1": round(f1, 5),
            "specificity": round(spec, 5), "fpr": round(fp / max(1, fp + tn), 5),
            "fnr": round(fn / max(1, fn + tp), 5), "npv": round(tn / max(1, tn + fn), 5),
            "fdr": round(fp / max(1, fp + tp), 5),
            "mcc": round(((tp * tn) - (fp * fn)) / mcc_d, 5) if mcc_d > 0 else 0.0,
        }

    # Global threshold-independent ranking & calibration metrics on concatenated outer scores
    from ml.cgm_v4.policy_v4 import compute_full_window_metrics
    all_g_y = np.concatenate([b["grid15_y"] for b in b15_list])
    all_g_s = np.concatenate([nested_g15_oof[b["pid"]] for b in b15_list])
    all_g_i = np.concatenate([b["is_fresh"] for b in b15_list]) & np.isfinite(all_g_s)
    nested_grid_auc_m = compute_full_window_metrics(all_g_y, all_g_s, np.zeros(len(all_g_y), dtype=bool), all_g_i)
    all_n_y = np.concatenate([b["y30"] for b in brec_list])
    all_n_s = np.concatenate([nested_rec_oof[b["pid"]] for b in brec_list])
    all_n_i = np.concatenate([b["is_fresh"] for b in brec_list]) & np.isfinite(all_n_s)
    nested_nat_auc_m = compute_full_window_metrics(all_n_y, all_n_s, np.zeros(len(all_n_y), dtype=bool), all_n_i)
    _, rel_bins_v4 = compute_ece(all_n_y[(all_n_y == 0) | (all_n_y == 1)][all_n_i[(all_n_y == 0) | (all_n_y == 1)]],
                                 np.clip(all_n_s[(all_n_y == 0) | (all_n_y == 1)][all_n_i[(all_n_y == 0) | (all_n_y == 1)]], 1e-7, 1 - 1e-7))

    nested_gp = _agg_grid_folds("outer_all_day_grid_primary")
    nested_gp.update({k: nested_grid_auc_m.get(k) for k in ("roc_auc", "pr_auc", "brier_score", "log_loss", "ece")})
    nested_v3c = _agg_grid_folds("outer_all_day_grid_v3_compat")
    nested_nat = _agg_grid_folds("outer_all_day_native")
    nested_nat.update({k: nested_nat_auc_m.get(k) for k in ("roc_auc", "pr_auc", "brier_score", "log_loss", "ece")})
    nested_all_rep = _agg_nested_parts(nested_all_day_parts, 24.0)
    nested_ov_rep = _agg_nested_parts(nested_overnight_parts, 9.0)
    nested_ov_pol_rep = _agg_nested_parts(nested_ov_only_pol_parts, 9.0)

    nested_bundle_summary = {
        "grid_primary_metrics": nested_gp,
        "native_metrics": nested_nat,
        "grid_v3_compat_metrics": nested_v3c,
        "replay": nested_all_rep,
        "overnight_all_day_policy_replay": nested_ov_rep,
        "overnight_specific_policy_replay": nested_ov_pol_rep,
        "paired_diff_vs_v3_on_receipt_95ci": paired_clustered_diff_ci(nested_all_day_parts, v3_rec_eval["per_participant_raw"], 24.0),
        "diff_ids_vs_v3_on_receipt": diff_episode_outcomes(nested_all_day_parts, v3_rec_eval["per_participant_raw"]),
        "milestones": check_milestones_v4(
            {"grid_v3_compat_metrics": nested_v3c, "replay": nested_all_rep},
            {"replay": nested_ov_rep},
            v3_rec_eval["grid_v3_compat_metrics"],
        ),
        "reliability_bins_native": rel_bins_v4,
    }
    _write_private_ledgers(
        brec_list,
        {"per_participant_raw": nested_all_day_parts, "warning_ledger": nested_warn_ledger},
        out_dir,
        "v4_nested_outer",
    )

    # Also evaluate most frequently selected V4 pipeline for final export & transfer/delay matrix
    from collections import Counter
    top_cand_name = Counter(fr["selected_candidate"] for fr in nested_fold_records).most_common(1)[0][0]
    base_part, top_cal_override = top_cand_name.split("+", 1)
    top_cfg = next(c for c in inner_candidates if c[0] == base_part)
    _, top_n_cols, top_w_mode, top_hn, _ = top_cfg
    top_cal_kind = top_cal_override
    top_pol = nested_fold_records[0]["selected_policy_all_day"]
    # Pick median-threshold policy among outer folds as reference export policy (note: never tuned on outer scores!)
    export_pol = sorted(
        (fr["selected_policy_all_day"] for fr in nested_fold_records),
        key=lambda p: float(p.get("threshold", 1.0)),
    )[len(nested_fold_records) // 2]

    # Fit final full-cohort V4 model for export & golden trace
    print(f"6. Fitting final frozen V4 model ({top_cand_name}) & running Validation Matrix...", flush=True)
    X_full = np.vstack([b["X"] for b in brec_list])
    y_full = np.concatenate([b["y30"] for b in brec_list])
    km_full = (y_full == 0) | (y_full == 1)
    w_full = _compute_sample_weights(brec_list, mode=top_w_mode)[km_full]
    cal_final = ("uncalibrated", None)
    if top_hn or top_cal_kind != "uncalibrated":
        g_full = np.concatenate([np.full(len(b["decision_ts"]), b["pid"]) for b in brec_list])[km_full]
        foof = np.full(int(np.sum(km_full)), np.nan, dtype=np.float64)
        for itr, iva in GroupKFold(n_splits=3).split(X_full[km_full, :top_n_cols], y_full[km_full], g_full):
            im = _make_hgb(max_iter=150, max_leaf_nodes=31, seed=42)
            im.fit(X_full[km_full, :top_n_cols][itr], y_full[km_full][itr], sample_weight=w_full[itr])
            foof[iva] = im.predict_proba(X_full[km_full, :top_n_cols][iva])[:, 1]
        if top_hn:
            hn_w, _ = _classify_hard_negatives(X_full[km_full], y_full[km_full], foof, th=0.20)
            w_full = w_full * hn_w
        if top_cal_kind != "uncalibrated":
            cal_final = _fit_calibrator(top_cal_kind, foof, y_full[km_full])
    final_model = _make_hgb(max_iter=200, max_leaf_nodes=31, seed=42)
    final_model.fit(X_full[km_full, :top_n_cols], y_full[km_full], sample_weight=w_full)

    # Validation Matrix: Per-cohort, Transfer, Delay/Outage/Connectivity, Returning-Wearer Personalization
    per_cohort = {}
    for src_name in ("manchester_t1d_uom", "brist1d_open"):
        cb = [b for b in brec_list if b["source"] == src_name]
        cg = [b15_by_pid[b["pid"]] for b in cb]
        cs = {b["pid"]: nested_rec_oof[b["pid"]] for b in cb}
        cgs = {gb["pid"]: nested_g15_oof[gb["pid"]] for gb in cg}
        per_cohort[src_name] = _strip_eval(
            evaluate_policy_on_bundles_v4(cb, cs, export_pol, scope="all", unit_hours=24.0,
                                          grid_scores_by_pid=cgs, grid_low_by_pid=v3_g15_low, grid_fresh_by_pid=v3_g15_fr)
        )

    transfer = {}
    for tr_s, te_s in (("manchester_t1d_uom", "brist1d_open"), ("brist1d_open", "manchester_t1d_uom")):
        tr_b = [b for b in brec_list if b["source"] == tr_s]
        te_b = [b for b in brec_list if b["source"] == te_s]
        Xt = np.vstack([b["X"][:, :top_n_cols] for b in tr_b])
        yt = np.concatenate([b["y30"] for b in tr_b])
        kt = (yt == 0) | (yt == 1)
        mt = _make_hgb(max_iter=200, max_leaf_nodes=31, seed=77)
        mt.fit(Xt[kt], yt[kt])
        te_sc = {b["pid"]: _predict_bundle_scores(mt, b, top_n_cols) for b in te_b}
        te_g_sc = {b["pid"]: _predict_bundle_scores(mt, b15_by_pid[b["pid"]], top_n_cols) for b in te_b}
        transfer[f"{tr_s}_to_{te_s}"] = _strip_eval(
            evaluate_policy_on_bundles_v4(te_b, te_sc, export_pol, scope="all", unit_hours=24.0,
                                          grid_scores_by_pid=te_g_sc, grid_low_by_pid=v3_g15_low, grid_fresh_by_pid=v3_g15_fr)
        )

    # Delay & burst outage sensitivity (reusing exact frozen outer-fold models & calibrators!)
    delay_matrix = {}
    need_rec_d = any(nc == len(FEATURE_COLS_V4) for _, _, nc, _ in outer_fold_pipelines)
    for d_label, d_sec, b_seed, o_prob in (
        ("delay_0m", 0, None, 0.0),
        ("delay_1m", 60, None, 0.0),
        ("delay_5m", 300, None, 0.0),
        ("delay_1m_burst_outages", 60, 42, 0.25),
    ):
        ds = [st.with_delay(d_sec, burst_outage_seed=b_seed, outage_prob_per_session=o_prob) for st in streams]
        sched = "grid_15m" if b_seed is not None else "on_receipt"
        db = [_prepare_bundle(s, sched, include_recovery=need_rec_d) for s in ds]
        d_sc = {}
        for te_i, fm, f_nc, f_cal in outer_fold_pipelines:
            for i in te_i:
                d_sc[db[i]["pid"]] = _predict_bundle_scores(fm, db[i], f_nc, calibrator=f_cal)
        delay_matrix[d_label] = _strip_eval(
            evaluate_policy_on_bundles_v4(db, d_sc, export_pol, scope="all", unit_hours=24.0)
        )
        rp = delay_matrix[d_label]["replay"]
        print(f"  [{d_label:24s}] Hits={rp['episodes_warned_local']} ({rp['all_episode_recall']:.2%}) F+D/d={rp['false_plus_dup_per_unit']} Cov={delay_matrix[d_label]['grid_v3_compat_metrics']['decision_coverage']}", flush=True)

    # Experiment E: Returning-wearer purged chronological check (pooled vs shrunk personal threshold)
    print("7. Running Experiment E (returning-wearer purged chronological personalization)...", flush=True)
    purge_sec = 86400 + HORIZON_SEC
    ret_pool_parts, ret_pers_parts = [], []
    for b in brec_list:
        dts = b["decision_ts"]
        if len(dts) < 400:
            continue
        t0, t1 = int(dts[0]), int(dts[-1])
        span = t1 - t0
        if span < 5 * purge_sec:
            continue
        a = t0 + int(0.60 * span)
        c = a + purge_sec + int(0.20 * (t1 - a - purge_sec))
        ca_m = (dts >= a + purge_sec) & (dts < c)
        ev_m = dts >= c + purge_sec
        if int(np.sum(ev_m)) < 100 or int(np.sum(ca_m)) < 100:
            continue
        sc = nested_rec_oof[b["pid"]]
        ev_eps = [e for e in b["episodes"] if e["onset_ts"] >= c + purge_sec]
        ev_cov = compute_reference_coverage(b["stream"].meas_ts_sec[b["stream"].meas_ts_sec >= c + purge_sec])
        sub_ev = dict(b, decision_ts=dts[ev_m], latest_meas_ts=b["latest_meas_ts"][ev_m],
                      is_fresh=b["is_fresh"][ev_m], current_low_mask=b["current_low_mask"][ev_m],
                      y30=b["y30"][ev_m], episodes=ev_eps, cov_all=ev_cov)
        ret_pool_parts.extend(evaluate_policy_on_bundles_v4([sub_ev], {b["pid"]: sc[ev_m]}, export_pol)["per_participant_raw"])
        # Simple shrunk personal adjustment on prior cal block (shrink 0.5 toward population threshold)
        ca_eps = [e for e in b["episodes"] if (a + purge_sec) <= e["onset_ts"] < c]
        ca_cov = compute_reference_coverage(b["stream"].meas_ts_sec[(b["stream"].meas_ts_sec >= a + purge_sec) & (b["stream"].meas_ts_sec < c)])
        sub_ca = dict(b, decision_ts=dts[ca_m], latest_meas_ts=b["latest_meas_ts"][ca_m],
                      is_fresh=b["is_fresh"][ca_m], current_low_mask=b["current_low_mask"][ca_m],
                      y30=b["y30"][ca_m], episodes=ca_eps, cov_all=ca_cov)
        base_th = float(export_pol.get("threshold", 0.255))
        if len(ca_eps) >= 5:
            best_pt, best_sc = base_th, -1e9
            for delta in (-0.06, -0.03, 0.0, 0.03, 0.06):
                p_try = dict(export_pol, threshold=round(max(0.08, min(0.75, base_th + delta)), 4))
                er = evaluate_policy_on_bundles_v4([sub_ca], {b["pid"]: sc[ca_m]}, p_try)["replay"]
                obj = (er["all_episode_recall"] or 0.0) - 0.15 * (er["false_plus_dup_per_unit"] or 0.0)
                if obj > best_sc:
                    best_sc, best_pt = obj, p_try["threshold"]
            shrunk_th = round(0.5 * base_th + 0.5 * best_pt, 4)
        else:
            shrunk_th = base_th
        pers_pol = dict(export_pol, threshold=shrunk_th)
        ret_pers_parts.extend(evaluate_policy_on_bundles_v4([sub_ev], {b["pid"]: sc[ev_m]}, pers_pol)["per_participant_raw"])
    ret_summary = {
        "pooled_policy": _agg_nested_parts(ret_pool_parts, 24.0) if ret_pool_parts else None,
        "shrunk_personal_policy": _agg_nested_parts(ret_pers_parts, 24.0) if ret_pers_parts else None,
    }

    # Export golden trace for Python <-> Android parity verification
    _build_golden_trace(brec_list[0], final_model, top_n_cols, cal_final, export_pol, out_dir / "golden_trace_v4.json")

    feat_order = FEATURE_COLS_V4[:top_n_cols]
    contract = {
        "model_id": f"cgm_v4_{top_cand_name}",
        "schema_version": 4,
        "training_schedule": "on_receipt",
        "inference_schedule": "on_receipt",
        "feature_names": feat_order,
        "calibration_kind": top_cal_kind,
        "expiry_sec": 900,
        "max_reading_age_sec": 900,
        "horizon_sec": HORIZON_SEC,
        "hypo_threshold_mmol_l": HYPO_THRESHOLD_MMOL_L,
        "delay_assumption_sec": PRIMARY_DELAY_SEC,
        "exported_policy": export_pol,
        "release_status": "DISABLED_UNVALIDATED_OFFLINE_ONLY",
        "requires_clinical_validation": True,
        "enabled_for_patient_alerts": False,
        "split_manifest": split_manifest,
        "source_hashes": source_hashes,
    }
    config_sha256 = hashlib.sha256(
        json.dumps(contract, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    joblib.dump({**contract, "config_sha256": config_sha256, "model": final_model, "calibrator": cal_final}, out_dir / "cgm_v4_bundle.joblib")

    report = {
        "model_id": contract["model_id"],
        "config_sha256": config_sha256,
        "release_status": "DISABLED_UNVALIDATED_OFFLINE_ONLY",
        "v3_exact_reproduction_matched": v3_repro_ok,
        "source_hashes": source_hashes,
        "split_manifest": split_manifest,
        "exported_policy": export_pol,
        "baselines_v3": {
            "v3_grid_15m": _strip_eval(v3_g15_eval),
            "v3_on_receipt": _strip_eval(v3_rec_eval),
            "v3_on_receipt_overnight": _strip_eval(v3_rec_ov_eval),
        },
        "section2_policy_ablations_on_v3": sec2_results,
        "section2_isolated_reset_x_wait_grid": sec2_isolated_grid,
        "section3_experiments_A_to_D": exp_results,
        "section3_hard_negative_error_categories": hard_neg_categories_agg,
        "section4_strict_nested_v4": nested_bundle_summary,
        "section4_nested_fold_records": nested_fold_records,
        "validation_matrix": {
            "per_cohort": per_cohort,
            "cross_cohort_transfer": transfer,
            "delay_and_outage_sensitivity": delay_matrix,
            "returning_wearer_personalization": ret_summary,
        },
    }
    (out_dir / "evaluation_v4.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _write_markdown_v4(report, out_dir / "cgm_v4_report.md")
    print(f"Saved V4 artifacts to {out_dir}", flush=True)
    return report


def _write_markdown_v4(report: dict, out_md: Path) -> None:
    v3r = report["baselines_v3"]["v3_on_receipt"]
    v3g = report["baselines_v3"]["v3_grid_15m"]
    v4 = report["section4_strict_nested_v4"]
    ms = v4["milestones"]
    lines = [
        f"# DiaControl CGM V4 Evaluation Report (`{report['model_id']}`)",
        "",
        f"- **Release Status:** `{report['release_status']}`",
        f"- **Config SHA-256:** `{report['config_sha256'][:16]}...`",
        f"- **V3 Exact Baseline Reproduced:** `{report['v3_exact_reproduction_matched']}`",
        f"- **First Milestone:** `{ms['first_milestone_status']}` · **Final Milestone:** `{ms['final_milestone_status']}`",
        f"- **Exported Reference Policy:** `{report['exported_policy']}`",
        "",
        "## V3 vs V4 Headline Metrics (All-Day, 37 Participants)",
        "",
        "| Model / Setup | Grid Pri TP/FP/FN/TN | Grid Prec | Grid Rec | Grid F1 | Issued Acc | Cov-Adj Acc | ROC-AUC | PR-AUC | Ep Hits / All (Rec) | False / d | False+Dup / d | First-Hit Prec | Med / p10 Lead |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, g, r in [
        ("V3 `grid_15m`", v3g["grid_primary_metrics"], v3g["replay"]),
        ("V3 `on_receipt`", v3r["grid_primary_metrics"], v3r["replay"]),
        ("V4 strict nested `on_receipt`", v4["grid_primary_metrics"], v4["replay"]),
    ]:
        lt = r.get("lead_time_local") or {}
        lines.append(
            f"| {label} | {g['tp']}/{g['fp']}/{g['fn']}/{g['tn']} | {g['precision']:.2%} | {g['recall']:.2%} | {g['f1']:.2%} | "
            f"{g['issued_accuracy']:.2%} | {g['coverage_adjusted_accuracy']:.2%} | {g['roc_auc']} | {g['pr_auc']} | "
            f"{r['episodes_warned_local']}/{r['all_in_scope_episodes']} ({r['all_episode_recall']:.2%}) | "
            f"{r['false_per_unit']:.2f} | {r['false_plus_dup_per_unit']:.2f} | {r['first_hit_precision']:.2%} | "
            f"{lt.get('median_sec')}s / {lt.get('p10_sec')}s |"
        )
    lines.extend(["", "## Section 2 Policy Ablations on Existing V3 Model (`on_receipt`)", ""])
    lines.append("| Experiment | Hits | Ep Recall | False/d | False+Dup/d | First-Hit Prec | Hits Lost vs V3 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|")
    for k, obj in report["section2_policy_ablations_on_v3"].items():
        rp = obj["replay"]
        lines.append(
            f"| `{k}` | {rp['episodes_warned_local']} | {rp['all_episode_recall']:.2%} | "
            f"{rp['false_per_unit']:.2f} | {rp['false_plus_dup_per_unit']:.2f} | {rp['first_hit_precision']:.2%} | "
            f"{obj['diff_vs_v3']['hits_lost']} |"
        )
    lines.extend(["", "## Section 3 Discrimination Experiments A–D (Comparator: `hyst@0.255/r0.20/w300`)", ""])
    lines.append("| Experiment | G_PR-AUC | G_ROC-AUC | Brier | G_Prec | G_Rec | G_F1 | Ep Rec | False+Dup/d | FHP |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k, obj in report["section3_experiments_A_to_D"].items():
        gp = obj["grid_primary_metrics"]
        rp = obj["replay"]
        lines.append(
            f"| `{k}` | {gp['pr_auc']} | {gp['roc_auc']} | {gp['brier_score']} | {gp['precision']:.2%} | {gp['recall']:.2%} | "
            f"{gp['f1']:.2%} | {rp['all_episode_recall']:.2%} | {rp['false_plus_dup_per_unit']:.2f} | {rp['first_hit_precision']:.2%} |"
        )
    lines.extend(["", "## Milestone Checks (Unrounded)", "```json", json.dumps(ms, indent=2), "```"])
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    run_v4()
