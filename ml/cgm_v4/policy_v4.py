"""V4 notification policy engine, strict outcome auditing, and full metric suite.

Separates:
- raw classifier score
- calibrated score
- binary risk decision (cal_score >= risk_threshold)
- issued status (fresh & finite)
- current low status (fresh & latest_bg < 3.9 mmol/L, separate from missing/stale)
- actual alert notification action (`fired`) & suppression reason
"""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from ml.replay import (
    ASSUMED_RELAY_DELAY_SEC,
    CANCEL_WINDOW_SEC,
    COND_HYPO,
    REARM_COOLDOWN_SEC,
    _interval_covers,
    merge_intervals,
    simulate_incident_controller,
)


def apply_policy_v4(
    decision_ts: np.ndarray,
    scores: np.ndarray,
    latest_meas_ts: np.ndarray,
    is_fresh: np.ndarray,
    current_low_mask: np.ndarray,
    policy: dict,
    return_reasons: bool = False,
) -> dict:
    """Apply V4 notification policy strictly from received scores & freshness flags.

    Supported policy fields:
      - ongoing_low_mode: "none" | "zero_score" | "inhibit_keep_state" | "inhibit_reset_state"
      - threshold (float): immediate high-risk trigger
      - confirm_lo_th (float | None): moderate-risk threshold requiring 2nd distinct reading
      - confirm_max_gap_sec (int): max gap before pending moderate confirmation expires (default 960s)
      - reset_th (float | None): hysteresis rearm level (score must drop strictly below reset_th)
      - min_wait_sec (int): minimum interval after previous alert before rearming
      - override_th (float | None): bounded high-risk bypass during suppression
      - risk_threshold (float): threshold for raw classifier binary risk decision (defaults to threshold)
    """
    n = len(decision_ts)
    s32 = np.asarray(scores, dtype=np.float32)
    fresh = np.asarray(is_fresh, dtype=bool)
    cur_low = np.asarray(current_low_mask, dtype=bool) & fresh
    low_mode = policy.get("ongoing_low_mode", "inhibit_reset_state")
    kind = policy.get("kind", "hysteresis")

    issued = np.isfinite(s32) & fresh
    if low_mode == "zero_score":
        eff_s32 = np.where(cur_low, np.float32(0.0), s32)
    else:
        eff_s32 = s32

    risk_th = np.float32(round(float(policy.get("risk_threshold", policy.get("threshold", 1.01))), 6))
    risk_pred = issued & (eff_s32 >= risk_th)

    fired = np.zeros(n, dtype=bool)
    reasons = np.full(n, "", dtype=object) if return_reasons else None
    suppressed_counts: dict[str, int] = {}
    override_count = 0

    def _bump(code: str, idx: int) -> None:
        suppressed_counts[code] = suppressed_counts.get(code, 0) + 1
        if reasons is not None:
            reasons[idx] = code

    if n == 0 or kind == "no_warning":
        if reasons is not None:
            reasons[:] = "NO_WARNING_POLICY"
        return {
            "effective_scores": eff_s32,
            "issued": issued,
            "risk_pred": np.zeros(n, dtype=bool),
            "fired": fired,
            "suppress_reasons": reasons,
            "suppressed_counts": suppressed_counts,
            "override_count": 0,
        }

    th_hi = float(np.float32(round(float(policy.get("threshold", 1.01)), 6)))
    use_confirm = policy.get("confirm_lo_th") is not None
    th_lo = float(np.float32(round(float(policy.get("confirm_lo_th", th_hi)), 6))) if use_confirm else th_hi
    confirm_max_gap = int(policy.get("confirm_max_gap_sec", 960))
    use_reset = policy.get("reset_th") is not None
    th_reset = float(np.float32(round(float(policy["reset_th"]), 6))) if use_reset else None
    min_wait_sec = int(policy.get("min_wait_sec", 0))
    use_override = policy.get("override_th") is not None
    th_override = float(np.float32(round(float(policy["override_th"]), 6))) if use_override else 1.01

    # Fast path for pure single_threshold with no ongoing-low special handling
    if (
        not use_confirm
        and not use_reset
        and min_wait_sec == 0
        and low_mode in ("none", "zero_score")
    ):
        fired = issued & (eff_s32 >= np.float32(th_hi))
        if return_reasons:
            reasons[~issued] = "STALE_OR_MISSING"
            reasons[issued & cur_low & (low_mode == "zero_score")] = "CURRENT_LOW_ZEROED"
            reasons[fired] = "FIRED"
            reasons[issued & (~fired) & (reasons == "")] = "BELOW_THRESHOLD"
        return {
            "effective_scores": eff_s32,
            "issued": issued,
            "risk_pred": risk_pred,
            "fired": fired,
            "suppress_reasons": reasons,
            "suppressed_counts": suppressed_counts,
            "override_count": 0,
        }

    # Convert to Python lists for ~10x faster iteration on 1.15M+ receipt rows
    ts_l = decision_ts.tolist()
    sc_l = eff_s32.tolist()
    mt_l = latest_meas_ts.tolist()
    is_l = issued.tolist()
    cl_l = cur_low.tolist()
    fired_l = [False] * n

    armed_reset = True  # True if reset_th cleared (or unused)
    last_fire_ts = -10**18
    in_mod = False
    prev_mod_ts = -1
    prev_mod_meas = -1

    inhibit_low = low_mode in ("inhibit_keep_state", "inhibit_reset_state")
    reset_on_low = low_mode == "inhibit_reset_state"

    for i in range(n):
        if not is_l[i]:
            in_mod = False
            prev_mod_meas = -1
            if reasons is not None:
                reasons[i] = "STALE_OR_MISSING"
            continue
        t = ts_l[i]
        sc = sc_l[i]
        mts = mt_l[i]

        if inhibit_low and cl_l[i]:
            if reset_on_low:
                armed_reset = True
                in_mod = False
                prev_mod_meas = -1
            _bump("CURRENT_LOW", i)
            continue

        # Reset check (independent of min_wait_sec!)
        if use_reset and (not armed_reset) and sc < th_reset:  # type: ignore[operator]
            armed_reset = True

        # Check trigger qualification
        want_fire = False
        if sc >= th_hi:
            want_fire = True
            in_mod = False
            prev_mod_meas = -1
        elif use_confirm and sc >= th_lo:
            if in_mod and (t - prev_mod_ts) <= confirm_max_gap and mts != prev_mod_meas and mts >= 0:
                want_fire = True
                in_mod = False
                prev_mod_meas = -1
            else:
                if in_mod and (t - prev_mod_ts) > confirm_max_gap:
                    _bump("CONFIRM_GAP_EXPIRED", i)
                else:
                    _bump("AWAITING_CONFIRM", i)
                in_mod = True
                prev_mod_ts = t
                prev_mod_meas = mts
        else:
            in_mod = False
            prev_mod_meas = -1

        if not want_fire:
            if reasons is not None and reasons[i] == "":
                reasons[i] = "BELOW_THRESHOLD"
            continue

        wait_blocked = (t - last_fire_ts) < min_wait_sec
        reset_blocked = use_reset and (not armed_reset)

        if wait_blocked or reset_blocked:
            if use_override and sc >= th_override:
                override_count += 1
                if reasons is not None:
                    reasons[i] = "BYPASS_OVERRIDE"
            else:
                code = "MIN_WAIT" if wait_blocked else "WAITING_RESET"
                _bump(code, i)
                continue
        elif reasons is not None:
            reasons[i] = "FIRED"

        fired_l[i] = True
        last_fire_ts = t
        if use_reset:
            armed_reset = False

    fired = np.asarray(fired_l, dtype=bool)
    return {
        "effective_scores": eff_s32,
        "issued": issued,
        "risk_pred": risk_pred,
        "fired": fired,
        "suppress_reasons": reasons,
        "suppressed_counts": suppressed_counts,
        "override_count": int(override_count),
    }


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> tuple[float | None, list[dict]]:
    if len(y_true) == 0:
        return None, []
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rel_rows: list[dict] = []
    n = float(len(y_true))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        cnt = int(np.sum(m))
        if cnt == 0:
            continue
        p_m = float(np.mean(probs[m]))
        y_m = float(np.mean(y_true[m]))
        ece += (cnt / n) * abs(y_m - p_m)
        rel_rows.append({"bin_lo": round(lo, 2), "bin_hi": round(hi, 2), "count": cnt, "mean_prob": round(p_m, 5), "obs_rate": round(y_m, 5)})
    return round(float(ece), 6), rel_rows


def compute_full_window_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    preds: np.ndarray,
    issued: np.ndarray,
) -> dict:
    """Compute complete classification, confusion, calibration & coverage metrics."""
    known = (y_true == 0) | (y_true == 1)
    yk = y_true[known]
    sk = np.asarray(scores[known], dtype=np.float64)
    pk = np.asarray(preds[known], dtype=bool)
    ik = np.asarray(issued[known], dtype=bool) & np.isfinite(sk)

    n_known = int(len(yk))
    if n_known == 0:
        return {"known_windows": 0, "issued_windows": 0, "abstained_windows": 0}

    yv = yk[ik]
    sv = sk[ik]
    pv = pk[ik]
    tp = int(np.sum((yv == 1) & pv))
    tn = int(np.sum((yv == 0) & (~pv)))
    fp = int(np.sum((yv == 0) & pv))
    fn = int(np.sum((yv == 1) & (~pv)))
    issued_n = tp + tn + fp + fn
    abstained_n = n_known - issued_n
    pos_all = int(np.sum(yk == 1))
    neg_all = n_known - pos_all

    issued_acc = (tp + tn) / issued_n if issued_n > 0 else None
    cov_adj_acc = (tp + tn) / n_known
    rec = tp / (tp + fn) if (tp + fn) > 0 else None
    spec = tn / (tn + fp) if (tn + fp) > 0 else None
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else None
    fpr = fp / (fp + tn) if (fp + tn) > 0 else None
    fnr = fn / (fn + tp) if (fn + tp) > 0 else None
    fdr = fp / (fp + tp) if (fp + tp) > 0 else None
    f1 = (2.0 * tp) / max(1, 2 * tp + fp + fn)
    bal_acc = 0.5 * (rec + spec) if (rec is not None and spec is not None) else None
    mcc_denom = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = ((tp * tn) - (fp * fn)) / mcc_denom if mcc_denom > 0.0 else 0.0

    sv_clip = np.clip(sv, 1e-7, 1.0 - 1e-7) if len(sv) > 0 else sv
    has_both = len(np.unique(yv)) >= 2
    ece, _ = compute_ece(yv, sv_clip) if len(yv) > 0 else (None, [])

    return {
        "known_windows": n_known,
        "issued_windows": issued_n,
        "abstained_windows": abstained_n,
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
        "recall": round(rec, 5) if rec is not None else None,
        "f1": round(f1, 5),
        "specificity": round(spec, 5) if spec is not None else None,
        "fpr": round(fpr, 5) if fpr is not None else None,
        "fnr": round(fnr, 5) if fnr is not None else None,
        "npv": round(npv, 5) if npv is not None else None,
        "fdr": round(fdr, 5) if fdr is not None else None,
        "mcc": round(mcc, 5),
        "roc_auc": round(float(roc_auc_score(yv, sv)), 5) if has_both else None,
        "pr_auc": round(float(average_precision_score(yv, sv)), 5) if int(np.sum(yv == 1)) > 0 else None,
        "brier_score": round(float(brier_score_loss(yv, sv_clip)), 6) if len(yv) > 0 else None,
        "log_loss": round(float(log_loss(yv, sv_clip, labels=[0, 1])), 6) if len(yv) > 0 else None,
        "ece": ece,
        "passes_accuracy_gt_90": bool((issued_acc is not None and issued_acc > 0.90) and (cov_adj_acc > 0.90)),
    }


def evaluate_policy_on_bundles_v4(
    bundles: list[dict],
    scores_by_pid: dict[str, np.ndarray],
    policy: dict,
    scope: str = "all",
    unit_hours: float = 24.0,
    grid_scores_by_pid: dict[str, np.ndarray] | None = None,
    grid_low_by_pid: dict[str, np.ndarray] | None = None,
    grid_fresh_by_pid: dict[str, np.ndarray] | None = None,
    keep_warning_ledger: bool = False,
) -> dict:
    """Evaluate one frozen policy cleanly across participants.

    Reports THREE distinct window tables:
      1. `grid_primary_metrics`: raw classifier risk decision recomputed directly as of each
         15-min grid time using only received data (NOT suppressed `fired` flags!)
      2. `native_metrics`: native receipt-level classifier risk decision at receipt timestamps
      3. `grid_v3_compat_metrics`: V3-compatible lookup using policy `fired` flags (expiry 900s)
    Plus exact firmware-matched native episode replay with duplicate-inclusive first-hit precision.
    """
    from ml.cgm_v3.labels import is_overnight_epoch

    per_part = []
    # Accumulators for the three window metric tables
    g_y, g_s, g_p, g_i = [], [], [], []
    n_y, n_s, n_p, n_i = [], [], [], []
    v3_tp = v3_tn = v3_fp = v3_fn = v3_abs = v3_pos = 0
    v3_yv_auc, v3_sc_auc = [], []
    warning_ledger: list[dict] = []

    for b in bundles:
        pid = b["pid"]
        dts = b["decision_ts"]
        sc = scores_by_pid[pid]
        mts = b["latest_meas_ts"]
        fr = b["is_fresh"]
        clow = b["current_low_mask"]

        if scope == "overnight":
            ov_d = is_overnight_epoch(dts)
            sc_eff = np.where(ov_d, sc, np.nan)
        else:
            sc_eff = sc

        res = apply_policy_v4(
            dts, sc_eff, mts, fr, clow, policy, return_reasons=keep_warning_ledger
        )
        fired = res["fired"]
        issued = res["issued"]
        risk_pred = res["risk_pred"]
        eff_sc = res["effective_scores"]

        # Native receipt-level metrics (raw classifier risk decision!)
        n_y.append(b["y30"] if scope == "all" else np.where(is_overnight_epoch(dts), b["y30"], -1))
        n_s.append(eff_sc)
        n_p.append(risk_pred)
        n_i.append(issued)

        # Primary 15-min grid metrics (raw classifier risk decision recomputed at grid time!)
        if grid_scores_by_pid is not None and pid in grid_scores_by_pid:
            g_ts = b["grid15_ts"]
            g_y_arr = b["grid15_y"]
            gs = grid_scores_by_pid[pid]
            gfr = grid_fresh_by_pid[pid] if grid_fresh_by_pid is not None else np.isfinite(gs)
            gcl = grid_low_by_pid[pid] if grid_low_by_pid is not None else np.zeros(len(gs), dtype=bool)
            if scope == "overnight":
                ov_g = is_overnight_epoch(g_ts)
                g_y_arr = np.where(ov_g, g_y_arr, -1)
            gs_eff = np.where(gcl, np.float32(0.0), gs) if policy.get("ongoing_low_mode") == "zero_score" else gs
            g_iss = np.isfinite(gs_eff) & gfr
            rth = np.float32(round(float(policy.get("risk_threshold", policy.get("threshold", 1.01))), 6))
            g_pred = g_iss & (gs_eff >= rth)
            g_y.append(g_y_arr)
            g_s.append(gs_eff)
            g_p.append(g_pred)
            g_i.append(g_iss)

        # V3-compatible lookup using policy `fired` flags on common 15-min grid (expiry 900s)
        g_ts = b["grid15_ts"]
        g_y_v3 = b["grid15_y"]
        if scope == "overnight":
            ov_g = is_overnight_epoch(g_ts)
            g_ts = g_ts[ov_g]
            g_y_v3 = g_y_v3[ov_g]
        known = (g_y_v3 == 0) | (g_y_v3 == 1)
        if np.any(known) and len(dts) > 0:
            gk_ts = g_ts[known]
            gk_y = g_y_v3[known]
            idx = np.searchsorted(dts, gk_ts, side="right") - 1
            has = idx >= 0
            si = np.maximum(idx, 0)
            age = np.where(has, gk_ts - dts[si], 901)
            ok = has & (age <= 900) & issued[si] & np.isfinite(eff_sc[si])
            yv = gk_y[ok]
            pv = fired[si[ok]]
            v3_tp += int(np.sum((yv == 1) & pv))
            v3_tn += int(np.sum((yv == 0) & (~pv)))
            v3_fp += int(np.sum((yv == 0) & pv))
            v3_fn += int(np.sum((yv == 1) & (~pv)))
            v3_abs += int(len(gk_y) - int(np.sum(ok)))
            v3_pos += int(np.sum(gk_y == 1))
            if np.any(ok):
                v3_yv_auc.append(yv)
                v3_sc_auc.append(eff_sc[si[ok]])
        else:
            v3_abs += int(np.sum(known))
            v3_pos += int(np.sum(g_y_v3[known] == 1))

        # Native firmware-matched FSM replay & strict 1-to-1 onset matching
        fired_idx = np.flatnonzero(fired)
        triggers = [
            (int(dts[i]), COND_HYPO, int(np.clip(float(eff_sc[i]), 0.0, 1.0) * 32767.0), True)
            for i in fired_idx
        ]
        incidents, _ = simulate_incident_controller(
            triggers=triggers,
            relay_delay_sec=ASSUMED_RELAY_DELAY_SEC,
            cancel_window_sec=CANCEL_WINDOW_SEC,
            rearm_cooldown_sec=REARM_COOLDOWN_SEC,
        )

        all_eps = sorted(b["episodes"], key=lambda e: int(e["onset_ts"]))
        in_scope_eps = [e for e in all_eps if (scope == "all" or e.get("scope") == scope)]
        in_scope_ids = {int(e["event_id"]) for e in in_scope_eps}
        cov = b["cov_ov"] if scope == "overnight" else b["cov_all"]
        merged_ref = merge_intervals(b["cov_all"]["intervals"])
        mon_h = float(cov["monitored_hours"])

        matched_ids: set[int] = set()
        matched_cg: set[int] = set()
        late_cg: set[int] = set()
        first_warn_by_ep: dict[int, int] = {}
        first_cg_by_ep: dict[int, int] = {}
        unc_ids: set[int] = set()
        lt_loc: list[float] = []
        lt_cg: list[float] = []
        false_loc = dups = unadj = false_cg = daytime_hits = 0
        tiw = 0

        for inc in incidents:
            wt = int(inc.onset_ts)
            tiw += CANCEL_WINDOW_SEC
            lo, hi = wt + 1, wt + 1800
            earliest = None
            has_matched = False
            for ep in all_eps:
                ot = int(ep["onset_ts"])
                if ot < lo:
                    continue
                if ot > hi:
                    break
                eid = int(ep["event_id"])
                if eid in matched_ids:
                    has_matched = True
                elif earliest is None:
                    earliest = ep

            outcome = ""
            matched_eid = ""
            lead_val = ""
            if earliest is not None:
                eid = int(earliest["event_id"])
                ot = int(earliest["onset_ts"])
                matched_ids.add(eid)
                first_warn_by_ep[eid] = wt
                matched_eid = str(eid)
                lead = float(ot - wt)
                lead_val = str(int(lead))
                if eid in in_scope_ids:
                    outcome = "FIRST_HIT"
                    lt_loc.append(lead)
                    if wt >= int(earliest["preceding_non_low_ts"]):
                        unc_ids.add(eid)
                else:
                    outcome = "OUT_OF_SCOPE_HIT"
                    daytime_hits += 1
                if inc.caregiver_receipt_ts is not None and inc.caregiver_receipt_ts < ot:
                    matched_cg.add(eid)
                    first_cg_by_ep[eid] = int(inc.caregiver_receipt_ts)
                    if eid in in_scope_ids:
                        lt_cg.append(float(ot - inc.caregiver_receipt_ts))
                else:
                    late_cg.add(eid)
            elif has_matched:
                outcome = "DUPLICATE"
                dups += 1
            elif _interval_covers(merged_ref, wt, hi):
                outcome = "FALSE_FORECAST"
                false_loc += 1
                false_cg += 1
            else:
                outcome = "UNADJUDICATED"
                unadj += 1

            if keep_warning_ledger:
                warning_ledger.append(
                    {
                        "participant_id": pid,
                        "scope": scope,
                        "incident_seq": inc.incident_seq,
                        "warn_ts": wt,
                        "outcome": outcome,
                        "matched_event_id": matched_eid,
                        "lead_sec": lead_val,
                        "caregiver_receipt_ts": inc.caregiver_receipt_ts,
                    }
                )

        in_warned = matched_ids & in_scope_ids
        in_cg = matched_cg & in_scope_ids
        in_late = late_cg & in_scope_ids
        denom = max(1e-9, mon_h / unit_hours) if mon_h > 0 else 0.0
        hits_n = len(in_warned)
        classif_w = hits_n + false_loc + dups
        total_w = classif_w + unadj

        per_part.append(
            {
                "participant_id": pid,
                "source": b["source"],
                "monitored_hours": round(mon_h, 3),
                "all_in_scope_episodes": len(in_scope_eps),
                "episodes_warned_local": hits_n,
                "episodes_missed_local": len(in_scope_eps) - hits_n,
                "episodes_warned_caregiver_before_onset": len(in_cg),
                "episodes_late_caregiver": len(in_late),
                "out_of_scope_hits": daytime_hits,
                "warnings_in_uncertain_interval": len(unc_ids),
                "false_local_incidents": false_loc,
                "duplicate_interruptions": dups,
                "false_plus_duplicate": false_loc + dups,
                "unadjudicated_warnings": unadj,
                "false_caregiver_alerts": false_cg,
                "first_hit_precision": round(hits_n / classif_w, 5) if classif_w > 0 else None,
                "first_hit_precision_excl_dup": round(hits_n / (hits_n + false_loc), 5) if (hits_n + false_loc) > 0 else None,
                "first_hit_precision_incl_unadj": round(hits_n / total_w, 5) if total_w > 0 else None,
                "false_per_unit": round(false_loc / denom, 4) if denom > 0 else None,
                "false_per_unit_worst_case": round((false_loc + unadj) / denom, 4) if denom > 0 else None,
                "false_plus_dup_per_unit": round((false_loc + dups) / denom, 4) if denom > 0 else None,
                "time_in_warning_sec": tiw,
                "suppressed_counts": res["suppressed_counts"],
                "override_count": res["override_count"],
                "lead_time_local_sec": lt_loc,
                "lead_time_caregiver_sec": lt_cg,
                "first_warn_by_ep": first_warn_by_ep,
                "first_cg_by_ep": first_cg_by_ep,
            }
        )

    # Aggregate replay
    tot_h = sum(r["monitored_hours"] for r in per_part)
    denom_all = max(1e-9, tot_h / unit_hours) if tot_h > 0 else 0.0
    all_ep = sum(r["all_in_scope_episodes"] for r in per_part)
    hits_all = sum(r["episodes_warned_local"] for r in per_part)
    cg_all = sum(r["episodes_warned_caregiver_before_onset"] for r in per_part)
    cg_late_all = sum(r["episodes_late_caregiver"] for r in per_part)
    oos_all = sum(r["out_of_scope_hits"] for r in per_part)
    unc_all = sum(r["warnings_in_uncertain_interval"] for r in per_part)
    fp_all = sum(r["false_local_incidents"] for r in per_part)
    dup_all = sum(r["duplicate_interruptions"] for r in per_part)
    unadj_all = sum(r["unadjudicated_warnings"] for r in per_part)
    tiw_all = sum(r["time_in_warning_sec"] for r in per_part)
    ovr_all = sum(r["override_count"] for r in per_part)
    sup_agg: dict[str, int] = {}
    for r in per_part:
        for k, v in r["suppressed_counts"].items():
            sup_agg[k] = sup_agg.get(k, 0) + v

    lt_loc_all = [x for r in per_part for x in r["lead_time_local_sec"]]
    lt_cg_all = [x for r in per_part for x in r["lead_time_caregiver_sec"]]
    fpu_rates = [r["false_per_unit"] for r in per_part if r["false_per_unit"] is not None]
    fpd_rates = [r["false_plus_dup_per_unit"] for r in per_part if r["false_plus_dup_per_unit"] is not None]

    def _lt_summary(vals: list[float], denom_all_ep: int) -> dict | None:
        if not vals:
            return None
        a = np.asarray(vals, dtype=np.float64)
        ge5 = int(np.sum(a >= 300.0))
        return {
            "count": int(len(a)),
            "min_sec": round(float(np.min(a)), 1),
            "p10_sec": round(float(np.percentile(a, 10)), 1),
            "median_sec": round(float(np.median(a)), 1),
            "max_sec": round(float(np.max(a)), 1),
            "ge_5min_early_count": ge5,
            "frac_warned_ge_5min_early": round(ge5 / len(a), 5),
            "frac_all_episodes_ge_5min_early": round(ge5 / max(1, denom_all_ep), 5),
        }

    classif_tot = hits_all + fp_all + dup_all
    total_w_tot = classif_tot + unadj_all
    replay_agg = {
        "unit_hours": unit_hours,
        "monitored_hours": round(tot_h, 2),
        "participants": len(per_part),
        "all_in_scope_episodes": all_ep,
        "episodes_warned_local": hits_all,
        "episodes_missed_local": all_ep - hits_all,
        "all_episode_recall": round(hits_all / all_ep, 5) if all_ep > 0 else None,
        "episodes_warned_caregiver_before_onset": cg_all,
        "caregiver_before_onset_rate": round(cg_all / all_ep, 5) if all_ep > 0 else None,
        "episodes_late_caregiver": cg_late_all,
        "out_of_scope_hits": oos_all,
        "warnings_in_uncertain_interval": unc_all,
        "false_local_incidents": fp_all,
        "duplicate_interruptions": dup_all,
        "false_plus_duplicate": fp_all + dup_all,
        "unadjudicated_warnings": unadj_all,
        "first_hit_precision": round(hits_all / classif_tot, 5) if classif_tot > 0 else None,
        "first_hit_precision_excl_dup": round(hits_all / (hits_all + fp_all), 5) if (hits_all + fp_all) > 0 else None,
        "first_hit_precision_incl_unadj": round(hits_all / total_w_tot, 5) if total_w_tot > 0 else None,
        "false_per_unit": round(fp_all / denom_all, 4) if denom_all > 0 else None,
        "false_per_unit_worst_case": round((fp_all + unadj_all) / denom_all, 4) if denom_all > 0 else None,
        "false_plus_dup_per_unit": round((fp_all + dup_all) / denom_all, 4) if denom_all > 0 else None,
        "worst_decile_false_per_unit": round(float(np.percentile(fpu_rates, 90)), 4) if fpu_rates else None,
        "worst_decile_false_plus_dup_per_unit": round(float(np.percentile(fpd_rates, 90)), 4) if fpd_rates else None,
        "median_false_per_unit": round(float(np.median(fpu_rates)), 4) if fpu_rates else None,
        "time_in_warning_sec": int(tiw_all),
        "time_in_warning_pct": round(tiw_all / max(1.0, tot_h * 3600.0) * 100.0, 4),
        "suppressed_counts": sup_agg,
        "override_count": int(ovr_all),
        "lead_time_local": _lt_summary(lt_loc_all, all_ep),
        "lead_time_caregiver": _lt_summary(lt_cg_all, all_ep),
    }

    # Aggregate V3-compatible fired grid table
    v3_issued = v3_tp + v3_tn + v3_fp + v3_fn
    v3_known = v3_issued + v3_abs
    v3_iacc = (v3_tp + v3_tn) / v3_issued if v3_issued > 0 else None
    v3_cacc = (v3_tp + v3_tn) / v3_known if v3_known > 0 else None
    v3_rec = v3_tp / max(1, v3_tp + v3_fn) if (v3_tp + v3_fn) > 0 else None
    v3_spec = v3_tn / max(1, v3_tn + v3_fp) if (v3_tn + v3_fp) > 0 else None
    v3_prec = v3_tp / max(1, v3_tp + v3_fp) if (v3_tp + v3_fp) > 0 else 0.0
    v3_f1 = (2.0 * v3_tp) / max(1, 2 * v3_tp + v3_fp + v3_fn)
    v3_mcc_d = math.sqrt(float(v3_tp + v3_fp) * float(v3_tp + v3_fn) * float(v3_tn + v3_fp) * float(v3_tn + v3_fn))
    v3_roc = v3_pr = None
    if v3_yv_auc:
        ya = np.concatenate(v3_yv_auc)
        sa = np.concatenate(v3_sc_auc)
        v3_roc = round(float(roc_auc_score(ya, sa)), 5) if len(np.unique(ya)) >= 2 else None
        v3_pr = round(float(average_precision_score(ya, sa)), 5) if int(np.sum(ya == 1)) > 0 else None
    v3_compat = {
        "known_windows": v3_known,
        "issued_windows": v3_issued,
        "abstained_windows": v3_abs,
        "decision_coverage": round(v3_issued / max(1, v3_known), 5),
        "positives_known": v3_pos,
        "tp": v3_tp,
        "tn": v3_tn,
        "fp": v3_fp,
        "fn": v3_fn,
        "issued_accuracy": round(v3_iacc, 5) if v3_iacc is not None else None,
        "coverage_adjusted_accuracy": round(v3_cacc, 5) if v3_cacc is not None else None,
        "always_negative_accuracy": round((v3_known - v3_pos) / max(1, v3_known), 5),
        "balanced_accuracy": round(0.5 * (v3_rec + v3_spec), 5) if (v3_rec is not None and v3_spec is not None) else None,
        "precision": round(v3_prec, 5),
        "recall": round(v3_rec, 5) if v3_rec is not None else None,
        "f1": round(v3_f1, 5),
        "specificity": round(v3_spec, 5) if v3_spec is not None else None,
        "fpr": round(v3_fp / max(1, v3_fp + v3_tn), 5),
        "fnr": round(v3_fn / max(1, v3_fn + v3_tp), 5),
        "npv": round(v3_tn / max(1, v3_tn + v3_fn), 5),
        "fdr": round(v3_fp / max(1, v3_fp + v3_tp), 5),
        "mcc": round(((v3_tp * v3_tn) - (v3_fp * v3_fn)) / v3_mcc_d, 5) if v3_mcc_d > 0 else 0.0,
        "roc_auc": v3_roc,
        "pr_auc": v3_pr,
        "passes_accuracy_gt_90": bool((v3_iacc is not None and v3_iacc > 0.90) and (v3_cacc is not None and v3_cacc > 0.90)),
    }

    native_m = compute_full_window_metrics(
        np.concatenate(n_y), np.concatenate(n_s), np.concatenate(n_p), np.concatenate(n_i)
    ) if n_y else {}
    grid_primary = compute_full_window_metrics(
        np.concatenate(g_y), np.concatenate(g_s), np.concatenate(g_p), np.concatenate(g_i)
    ) if g_y else {}

    out = {
        "policy": policy,
        "grid_primary_metrics": grid_primary,
        "native_metrics": native_m,
        "grid_v3_compat_metrics": v3_compat,
        "replay": replay_agg,
        "per_participant_raw": per_part,
    }
    if keep_warning_ledger:
        out["warning_ledger"] = warning_ledger
    return out


def check_milestones_v4(
    all_day_eval: dict,
    overnight_eval: dict | None,
    v3_ref_grid_metrics: dict,
) -> dict:
    """Evaluate unrounded pass/fail against First Milestone and Final Milestone in CGM_PRECISION_PLAN_V4.md."""
    gm = all_day_eval["grid_v3_compat_metrics"]
    rp = all_day_eval["replay"]
    lt = rp.get("lead_time_local") or {}
    v3_cov = v3_ref_grid_metrics["issued_windows"] / max(1, v3_ref_grid_metrics["known_windows"])
    v3_rec = v3_ref_grid_metrics["tp"] / max(1, v3_ref_grid_metrics["tp"] + v3_ref_grid_metrics["fn"])
    v3_f1 = (2 * v3_ref_grid_metrics["tp"]) / max(1, 2 * v3_ref_grid_metrics["tp"] + v3_ref_grid_metrics["fp"] + v3_ref_grid_metrics["fn"])

    tp, tn, fp, fn = gm["tp"], gm["tn"], gm["fp"], gm["fn"]
    issued_n = tp + tn + fp + fn
    known_n = issued_n + gm["abstained_windows"]
    w_prec = tp / max(1, tp + fp) if (tp + fp) > 0 else 0.0
    w_rec = tp / max(1, tp + fn) if (tp + fn) > 0 else 0.0
    w_f1 = (2 * tp) / max(1, 2 * tp + fp + fn)
    i_acc = (tp + tn) / max(1, issued_n)
    c_acc = (tp + tn) / max(1, known_n)
    cov = issued_n / max(1, known_n)

    hits = rp["episodes_warned_local"]
    tot_ep = rp["all_in_scope_episodes"]
    fp_i = rp["false_local_incidents"]
    dup_i = rp["duplicate_interruptions"]
    mon_days = rp["monitored_hours"] / 24.0
    fh_prec = hits / max(1, hits + fp_i + dup_i)
    ep_rec = hits / max(1, tot_ep)
    fpd_rate = (fp_i + dup_i) / max(1e-9, mon_days)
    med_lead = float(lt.get("median_sec", 0.0))
    p10_lead = float(lt.get("p10_sec", 0.0))
    ge5_all = float(lt.get("ge_5min_early_count", 0)) / max(1, tot_ep)

    m1_checks = {
        "window_precision_ge_50pct": w_prec >= 0.50,
        "first_hit_precision_ge_30pct": fh_prec >= 0.30,
        "all_episode_recall_ge_80pct": ep_rec >= 0.80,
        "false_plus_dup_per_day_le_2": fpd_rate <= 2.0,
        "median_lead_ge_600s": med_lead >= 600.0,
        "p10_lead_ge_240s": p10_lead >= 240.0,
        "coverage_ge_v3": cov >= v3_cov,
        "issued_acc_gt_90pct": i_acc > 0.90,
        "cov_adj_acc_gt_90pct": c_acc > 0.90,
        "window_recall_ge_v3": w_rec >= v3_rec,
        "window_f1_ge_v3": w_f1 >= v3_f1,
    }
    ov_rec = (overnight_eval["replay"]["episodes_warned_local"] / max(1, overnight_eval["replay"]["all_in_scope_episodes"])) if overnight_eval else 0.0
    m2_checks = {
        "window_precision_ge_60pct": w_prec >= 0.60,
        "first_hit_precision_ge_50pct": fh_prec >= 0.50,
        "all_episode_recall_ge_80pct": ep_rec >= 0.80,
        "overnight_episode_recall_ge_80pct": ov_rec >= 0.80,
        "false_plus_dup_per_day_le_1": fpd_rate <= 1.0,
        "median_lead_ge_600s": med_lead >= 600.0,
        "p10_lead_ge_240s": p10_lead >= 240.0,
        "all_ep_ge_5min_early_ge_v3": ge5_all >= (3559.0 / 4982.0),
        "issued_acc_gt_90pct": i_acc > 0.90,
        "cov_adj_acc_gt_90pct": c_acc > 0.90,
    }
    return {
        "first_milestone_status": "MET" if all(m1_checks.values()) else "UNMET",
        "first_milestone_checks": m1_checks,
        "final_milestone_status": "MET" if all(m2_checks.values()) else "UNMET",
        "final_milestone_checks": m2_checks,
    }


def paired_clustered_diff_ci(
    v4_per_part: list[dict],
    v3_per_part: list[dict],
    unit_hours: float = 24.0,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """Paired participant-clustered 95% bootstrap CIs for (V4 - V3) differences."""
    v3_map = {r["participant_id"]: r for r in v3_per_part}
    paired = [(r, v3_map[r["participant_id"]]) for r in v4_per_part if r["participant_id"] in v3_map]
    k = len(paired)
    if k == 0:
        return {}
    rng = np.random.default_rng(seed)

    def _arrays(items):
        ep = np.array([x["all_in_scope_episodes"] for x in items], dtype=np.float64)
        hi = np.array([x["episodes_warned_local"] for x in items], dtype=np.float64)
        fp = np.array([x["false_local_incidents"] for x in items], dtype=np.float64)
        du = np.array([x["duplicate_interruptions"] for x in items], dtype=np.float64)
        hr = np.array([x["monitored_hours"] for x in items], dtype=np.float64)
        return ep, hi, fp, du, hr

    v4_a = _arrays([p[0] for p in paired])
    v3_a = _arrays([p[1] for p in paired])
    d_rec, d_fpu, d_fpd, d_fhp = [], [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, k, size=k)
        ep4, h4, fp4, du4, hr4 = (a[idx].sum() for a in v4_a)
        ep3, h3, fp3, du3, hr3 = (a[idx].sum() for a in v3_a)
        if ep4 > 0 and ep3 > 0:
            d_rec.append(h4 / ep4 - h3 / ep3)
        if hr4 > 0 and hr3 > 0:
            d_fpu.append(fp4 / (hr4 / unit_hours) - fp3 / (hr3 / unit_hours))
            d_fpd.append((fp4 + du4) / (hr4 / unit_hours) - (fp3 + du3) / (hr3 / unit_hours))
        c4, c3 = h4 + fp4 + du4, h3 + fp3 + du3
        if c4 > 0 and c3 > 0:
            d_fhp.append(h4 / c4 - h3 / c3)

    def _ci(arr):
        return [round(float(np.percentile(arr, 2.5)), 5), round(float(np.percentile(arr, 97.5)), 5)] if arr else None

    return {
        "delta_all_episode_recall_95ci": _ci(d_rec),
        "delta_false_per_unit_95ci": _ci(d_fpu),
        "delta_false_plus_dup_per_unit_95ci": _ci(d_fpd),
        "delta_first_hit_precision_95ci": _ci(d_fhp),
    }


def diff_episode_outcomes(cand_per_part: list[dict], base_per_part: list[dict]) -> dict:
    """ID-level diff between candidate and baseline replays (hits gained/lost, delayed warnings)."""
    base_map = {r["participant_id"]: r for r in base_per_part}
    gained = lost = delayed = earlier = 0
    delay_deltas = []
    for c in cand_per_part:
        pid = c["participant_id"]
        b = base_map.get(pid)
        if b is None:
            continue
        cfw = c["first_warn_by_ep"]
        bfw = b["first_warn_by_ep"]
        c_keys, b_keys = set(cfw.keys()), set(bfw.keys())
        gained += len(c_keys - b_keys)
        lost += len(b_keys - c_keys)
        for eid in c_keys & b_keys:
            dt = int(cfw[eid]) - int(bfw[eid])  # >0 means candidate fired later (delayed)
            if dt > 0:
                delayed += 1
                delay_deltas.append(dt)
            elif dt < 0:
                earlier += 1
    return {
        "hits_gained": gained,
        "hits_lost": lost,
        "net_hits": gained - lost,
        "warnings_delayed": delayed,
        "warnings_earlier": earlier,
        "median_delay_sec_when_delayed": round(float(np.median(delay_deltas)), 1) if delay_deltas else 0.0,
    }
