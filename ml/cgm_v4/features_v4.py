"""Strictly causal V4 trajectory recovery features extending V3 (Experiment C).

All features use ONLY observations with receipt_ts <= decision_ts AND meas_ts <= decision_ts.
Explicitly outputs `current_low_mask` (fresh received bg < 3.9 mmol/L) separate from
missing/stale data (`~is_fresh`).
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from ml.cgm_v3.features import (
    FEATURE_COLS_V3,
    HYPO_THRESHOLD_MMOL_L,
    MAX_AGE_SEC,
    SESSION_RESET_GAP_SEC,
    build_causal_features_vectorized,
)
from ml.cgm_v3.sources import CgmStream

RECOVERY_EXTRA_COLS = [
    "slope_rev_5_15",
    "slope_rev_15_30",
    "slope_disagree_5_30",
    "slope_disagree_15_60",
    "rebound_from_min_30m",
    "rebound_from_min_60m",
    "rebound_from_min_120m",
    "drop_from_max_60m",
    "elapsed_since_min_60m_min",
    "elapsed_since_low_min",
    "actual_gap_prev_min",
    "actual_gap_mean_30m",
    "actual_gap_max_60m",
    "nadir_dist_to_39",
    "std_30m",
    "range_30m",
    "ewma_fast_10",
    "ewma_slow_45",
    "ewma_fast_minus_slow",
    "slope_sign_flips_60m",
    "frac_pos_steps_15m",
    "last_step_vs_ols30",
    "max_abs_step_30m",
    "bg_is_sensor_floor",
]

FEATURE_COLS_V4 = FEATURE_COLS_V3 + RECOVERY_EXTRA_COLS

_IDX_BG = FEATURE_COLS_V3.index("bg")
_IDX_D5 = FEATURE_COLS_V3.index("d5")
_IDX_SLOPE15 = FEATURE_COLS_V3.index("slope_15")
_IDX_SLOPE30 = FEATURE_COLS_V3.index("slope_30")
_IDX_SLOPE60 = FEATURE_COLS_V3.index("slope_60")
_IDX_LAST_SLOPE = FEATURE_COLS_V3.index("last_step_slope")
_IDX_OLS30 = FEATURE_COLS_V3.index("ols_slope_30m")
_IDX_MIN60 = FEATURE_COLS_V3.index("min_60m")
_IDX_MAX60 = FEATURE_COLS_V3.index("max_60m")


def _compute_recovery_extras(
    stream: CgmStream,
    decision_ts: np.ndarray,
    X_v3: np.ndarray,
) -> np.ndarray:
    """Compute strictly causal recovery, rebound, gap, and oscillation features."""
    n_dec = len(decision_ts)
    n_ext = len(RECOVERY_EXTRA_COLS)
    out = np.full((n_dec, n_ext), np.nan, dtype=np.float32)
    if n_dec == 0 or len(stream.meas_ts_sec) == 0:
        return out

    m_ts = stream.meas_ts_sec
    r_ts = stream.receipt_ts_sec
    bg = stream.bg_mmol_l
    avail = np.maximum(m_ts, r_ts)

    # Sort safely if out-of-order burst arrivals exist
    is_ordered = bool(np.all(np.diff(r_ts) >= 0) and np.all(np.diff(m_ts) >= 0))
    if not is_ordered:
        # Compute strictly from visible samples <= t using exact receipt filtering
        order = np.argsort(avail, kind="mergesort")
        av_s = avail[order]
        mt_s = m_ts[order]
        bg_s = bg[order]
        p = 0
        vis_t: list[int] = []
        vis_v: list[float] = []
        n_obs = len(order)
        for i, dt in enumerate(decision_ts.tolist()):
            added = False
            while p < n_obs and int(av_s[p]) <= dt:
                mt_p = int(mt_s[p])
                if mt_p <= dt:
                    vis_t.append(mt_p)
                    vis_v.append(float(bg_s[p]))
                    added = True
                p += 1
            if added:
                # Re-sort tiny tail if needed
                pair = sorted(zip(vis_t, vis_v), key=lambda x: x[0])
                cutoff = dt - 93600
                pair = [x for x in pair if x[0] >= cutoff]
                vis_t = [x[0] for x in pair]
                vis_v = [x[1] for x in pair]
            if not vis_t:
                continue
            ta = np.asarray(vis_t, dtype=np.int64)
            va = np.asarray(vis_v, dtype=np.float64)
            bg0 = float(va[-1])
            # Elapsed-time fast/slow EWMAs
            ef = es = float(va[0])
            last_t = int(ta[0])
            last_low_t = last_t if va[0] < HYPO_THRESHOLD_MMOL_L else -1
            for k in range(1, len(ta)):
                tk = int(ta[k])
                vk = float(va[k])
                gap = tk - last_t
                if gap > SESSION_RESET_GAP_SEC:
                    ef = es = vk
                else:
                    af = 1.0 - math.pow(2.0, -gap / 600.0)
                    asl = 1.0 - math.pow(2.0, -gap / 2700.0)
                    ef = af * vk + (1.0 - af) * ef
                    es = asl * vk + (1.0 - asl) * es
                if vk < HYPO_THRESHOLD_MMOL_L:
                    last_low_t = tk
                last_t = tk
            i15 = int(np.searchsorted(ta, dt - 900, side="right"))
            i30 = int(np.searchsorted(ta, dt - 1800, side="right"))
            i60 = int(np.searchsorted(ta, dt - 3600, side="right"))
            i120 = int(np.searchsorted(ta, dt - 7200, side="right"))
            v15, v30, v60, v120 = va[i15:], va[i30:], va[i60:], va[i120:]
            t30, t60 = ta[i30:], ta[i60:]
            min30 = float(np.min(v30)) if len(v30) else math.nan
            max30 = float(np.max(v30)) if len(v30) else math.nan
            std30 = float(np.std(v30, ddof=1)) if len(v30) >= 2 else math.nan
            min60 = float(np.min(v60)) if len(v60) else math.nan
            max60 = float(np.max(v60)) if len(v60) else math.nan
            min120 = float(np.min(v120)) if len(v120) else math.nan
            el_min60 = (dt - int(t60[int(np.argmin(v60))])) / 60.0 if len(v60) else math.nan
            el_low = min(360.0, (dt - last_low_t) / 60.0) if last_low_t >= 0 else 360.0
            gap_prev = (int(ta[-1]) - int(ta[-2])) / 60.0 if len(ta) >= 2 else math.nan
            gap_m30 = float(np.mean(np.diff(t30))) / 60.0 if len(t30) >= 2 else math.nan
            gap_x60 = float(np.max(np.diff(t60))) / 60.0 if len(t60) >= 2 else math.nan
            if len(v60) >= 3:
                d60_s = np.sign(np.diff(v60))
                d60_nz = d60_s[d60_s != 0]
                flips = float(np.sum(d60_nz[1:] != d60_nz[:-1])) if len(d60_nz) >= 2 else 0.0
            else:
                flips = math.nan
            f_pos15 = float(np.mean(np.diff(v15) > 0.0)) if len(v15) >= 2 else math.nan
            if len(t30) >= 2:
                dt30 = np.maximum(1.0, np.diff(t30) / 60.0)
                max_abs = float(np.max(np.abs(np.diff(v30)) / dt30))
            else:
                max_abs = math.nan
            s5 = float(X_v3[i, _IDX_D5]) / 5.0 if math.isfinite(X_v3[i, _IDX_D5]) else math.nan
            s15 = float(X_v3[i, _IDX_SLOPE15])
            s30 = float(X_v3[i, _IDX_SLOPE30])
            s60 = float(X_v3[i, _IDX_SLOPE60])
            ls = float(X_v3[i, _IDX_LAST_SLOPE])
            ols30 = float(X_v3[i, _IDX_OLS30])
            out[i] = [
                s5 - s15,
                s15 - s30,
                1.0 if (math.isfinite(s5) and math.isfinite(s30) and s5 * s30 < 0.0) else 0.0,
                1.0 if (math.isfinite(s15) and math.isfinite(s60) and s15 * s60 < 0.0) else 0.0,
                bg0 - min30,
                bg0 - min60,
                bg0 - min120,
                max60 - bg0,
                el_min60,
                el_low,
                gap_prev,
                gap_m30,
                gap_x60,
                min60 - HYPO_THRESHOLD_MMOL_L,
                std30,
                max30 - min30,
                ef,
                es,
                ef - es,
                flips,
                f_pos15,
                ls - ols30,
                max_abs,
                1.0 if bg0 <= 2.3 else 0.0,
            ]
        return out

    # Fast strictly causal vectorized path (monotonic measurement & receipt order)
    n_obs = len(m_ts)
    ewma_f = np.empty(n_obs, dtype=np.float64)
    ewma_s = np.empty(n_obs, dtype=np.float64)
    last_low_obs = np.full(n_obs, -1, dtype=np.int64)
    ewma_f[0] = ewma_s[0] = bg[0]
    last_low_obs[0] = m_ts[0] if bg[0] < HYPO_THRESHOLD_MMOL_L else -1
    for j in range(1, n_obs):
        gap = int(m_ts[j] - m_ts[j - 1])
        if gap > SESSION_RESET_GAP_SEC:
            ewma_f[j] = ewma_s[j] = bg[j]
        else:
            af = 1.0 - math.pow(2.0, -gap / 600.0)
            asl = 1.0 - math.pow(2.0, -gap / 2700.0)
            ewma_f[j] = af * bg[j] + (1.0 - af) * ewma_f[j - 1]
            ewma_s[j] = asl * bg[j] + (1.0 - asl) * ewma_s[j - 1]
        last_low_obs[j] = m_ts[j] if bg[j] < HYPO_THRESHOLD_MMOL_L else last_low_obs[j - 1]

    # Step diffs between consecutive observations (strictly backward: j-1 -> j)
    if n_obs >= 2:
        dt_steps_min = np.r_[np.nan, np.maximum(1.0, np.diff(m_ts) / 60.0)]
        dv_steps = np.r_[0.0, np.diff(bg)]
        abs_slope_steps = np.r_[0.0, np.abs(np.diff(bg)) / dt_steps_min[1:]]
        pos_step = np.r_[0.0, (dv_steps[1:] > 0.0).astype(np.float64)]
        sign_nz = np.sign(dv_steps)
        # Count sign flip at j when previous non-zero sign differs from sign_nz[j]
        flip_obs = np.zeros(n_obs, dtype=np.float64)
        prev_s = 0.0
        for j in range(1, n_obs):
            if sign_nz[j] != 0.0:
                if prev_s != 0.0 and sign_nz[j] != prev_s:
                    flip_obs[j] = 1.0
                prev_s = sign_nz[j]
    else:
        dt_steps_min = np.array([np.nan])
        abs_slope_steps = np.array([0.0])
        pos_step = np.array([0.0])
        flip_obs = np.array([0.0])

    pref_sum = np.r_[0.0, np.cumsum(bg, dtype=np.float64)]
    pref_sq = np.r_[0.0, np.cumsum(bg * bg, dtype=np.float64)]
    pref_pos_step = np.r_[0.0, np.cumsum(pos_step, dtype=np.float64)]
    pref_flip = np.r_[0.0, np.cumsum(flip_obs, dtype=np.float64)]

    r_idx = np.searchsorted(avail, decision_ts, side="right") - 1
    has_obs = r_idx >= 0
    safe_r = np.maximum(r_idx, 0)
    r_exc_all = safe_r + 1

    # Window index bounds (l, r] strictly inside (t - W, t] & avail <= t
    l15 = np.searchsorted(m_ts, decision_ts - 900, side="right")
    l30 = np.searchsorted(m_ts, decision_ts - 1800, side="right")
    l60 = np.searchsorted(m_ts, decision_ts - 3600, side="right")
    l120 = np.searchsorted(m_ts, decision_ts - 7200, side="right")
    r15_e = np.maximum(l15, r_exc_all)
    r30_e = np.maximum(l30, r_exc_all)
    r60_e = np.maximum(l60, r_exc_all)
    r120_e = np.maximum(l120, r_exc_all)

    # Rolling 30m mean/std
    c30 = np.where(has_obs, r30_e - l30, 0)
    s1_30 = pref_sum[r30_e] - pref_sum[l30]
    s2_30 = pref_sq[r30_e] - pref_sq[l30]
    m30 = np.where(c30 >= 1, s1_30 / np.maximum(c30, 1), np.nan)
    var30 = np.where(c30 >= 2, np.maximum(0.0, (s2_30 - c30 * m30 * m30) / np.maximum(c30 - 1, 1)), np.nan)
    std30 = np.sqrt(var30)

    # Monotonic deques for min30, max30, min60 (with argmin ts!), min120, max_abs_step_30, max_gap_60
    def _deque_min_max(l_arr: np.ndarray, r_arr: np.ndarray, arr: np.ndarray, mode: str, need_ts: bool = False):
        res = np.full(n_dec, np.nan, dtype=np.float64)
        res_ts = np.full(n_dec, -1, dtype=np.int64) if need_ts else None
        dq: deque[int] = deque()
        ptr = 0
        for i in range(n_dec):
            re = int(r_arr[i])
            li = int(l_arr[i])
            if re <= li or not has_obs[i]:
                continue
            while ptr < re:
                val = float(arr[ptr])
                if mode == "min":
                    while dq and arr[dq[-1]] >= val:
                        dq.pop()
                else:
                    while dq and arr[dq[-1]] <= val:
                        dq.pop()
                dq.append(ptr)
                ptr += 1
            while dq and dq[0] < li:
                dq.popleft()
            if dq:
                idx0 = dq[0]
                res[i] = arr[idx0]
                if need_ts and res_ts is not None:
                    res_ts[i] = m_ts[idx0]
        return (res, res_ts) if need_ts else res

    min30 = _deque_min_max(l30, r30_e, bg, "min")
    max30 = _deque_min_max(l30, r30_e, bg, "max")
    min60, min60_ts = _deque_min_max(l60, r60_e, bg, "min", need_ts=True)
    min120 = _deque_min_max(l120, r120_e, bg, "min")

    # Step-indexed windows (skip first element l because step at l compares l-1 -> l!)
    l30_step = np.minimum(r30_e, l30 + 1)
    l60_step = np.minimum(r60_e, l60 + 1)
    l15_step = np.minimum(r15_e, l15 + 1)
    max_abs_30 = _deque_min_max(l30_step, r30_e, abs_slope_steps, "max")
    gap_safe = np.where(np.isfinite(dt_steps_min), dt_steps_min, 0.0)
    max_gap_60 = _deque_min_max(l60_step, r60_e, gap_safe, "max")

    # Mean gap in 30m: (m_ts[r-1] - m_ts[l]) / (c30 - 1)
    safe_r_last = np.maximum(0, r30_e - 1)
    safe_l30 = np.minimum(l30, n_obs - 1)
    gap_mean_30 = np.where(c30 >= 2, (m_ts[safe_r_last] - m_ts[safe_l30]) / (60.0 * np.maximum(c30 - 1, 1)), np.nan)
    gap_prev = np.where(has_obs & (r_idx >= 1), dt_steps_min[safe_r], np.nan)

    n_steps_15 = np.maximum(0, r15_e - l15_step)
    frac_pos_15 = np.where(n_steps_15 >= 1, (pref_pos_step[r15_e] - pref_pos_step[l15_step]) / np.maximum(n_steps_15, 1), np.nan)
    flips_60 = np.where((r60_e - l60) >= 3, pref_flip[r60_e] - pref_flip[l60_step], np.nan)

    el_min60 = np.where(min60_ts >= 0, (decision_ts - min60_ts) / 60.0, np.nan)
    last_low_t = np.where(has_obs, last_low_obs[safe_r], -1)
    el_low = np.where(last_low_t >= 0, np.clip((decision_ts - last_low_t) / 60.0, 0.0, 360.0), 360.0)

    ef_out = np.where(has_obs, ewma_f[safe_r], np.nan)
    es_out = np.where(has_obs, ewma_s[safe_r], np.nan)

    bg0 = X_v3[:, _IDX_BG].astype(np.float64)
    s5 = X_v3[:, _IDX_D5].astype(np.float64) / 5.0
    s15 = X_v3[:, _IDX_SLOPE15].astype(np.float64)
    s30 = X_v3[:, _IDX_SLOPE30].astype(np.float64)
    s60 = X_v3[:, _IDX_SLOPE60].astype(np.float64)
    ls = X_v3[:, _IDX_LAST_SLOPE].astype(np.float64)
    ols30 = X_v3[:, _IDX_OLS30].astype(np.float64)
    max60 = X_v3[:, _IDX_MAX60].astype(np.float64)

    out = np.column_stack(
        [
            s5 - s15,
            s15 - s30,
            np.where(np.isfinite(s5) & np.isfinite(s30) & (s5 * s30 < 0.0), 1.0, 0.0),
            np.where(np.isfinite(s15) & np.isfinite(s60) & (s15 * s60 < 0.0), 1.0, 0.0),
            bg0 - min30,
            bg0 - min60,
            bg0 - min120,
            max60 - bg0,
            el_min60,
            el_low,
            gap_prev,
            gap_mean_30,
            max_gap_60,
            min60 - HYPO_THRESHOLD_MMOL_L,
            std30,
            max30 - min30,
            ef_out,
            es_out,
            ef_out - es_out,
            flips_60,
            frac_pos_15,
            ls - ols30,
            max_abs_30,
            np.where(np.isfinite(bg0) & (bg0 <= 2.3), 1.0, 0.0),
        ]
    ).astype(np.float32)
    return out


def build_features_v4(
    stream: CgmStream,
    decision_ts: np.ndarray,
    include_recovery: bool = True,
) -> dict:
    """Build strictly causal V4 feature matrix and separate `current_low_mask`."""
    base = build_causal_features_vectorized(stream, decision_ts, include_hr=False)
    X_v3 = base["X"]
    is_fresh = base["is_fresh"]
    bg0 = X_v3[:, _IDX_BG]
    current_low_mask = is_fresh & np.isfinite(bg0) & (bg0 < HYPO_THRESHOLD_MMOL_L)

    if include_recovery:
        extras = _compute_recovery_extras(stream, decision_ts, X_v3)
        X_out = np.hstack([X_v3, extras])
        names = list(FEATURE_COLS_V4)
    else:
        X_out = X_v3
        names = list(FEATURE_COLS_V3)

    return {
        "X": X_out,
        "feature_names": names,
        "latest_meas_ts": base["latest_meas_ts"],
        "is_fresh": is_fresh,
        "bg0": bg0.astype(np.float32),
        "current_low_mask": current_low_mask,
    }
