"""Strictly causal online & receipt-aware CGM feature extraction for v3.

Guarantees:
1. Only observations with receipt_ts_sec <= decision_ts AND meas_ts_sec <= decision_ts
   can ever affect any feature, rolling statistic, baseline, or score at decision_ts.
2. Mutating, appending, delaying, or deleting any sample with receipt_ts_sec > t or
   meas_ts_sec > t leaves all features at or before t bit-for-bit identical.
3. Trailing bins are right-closed, right-labeled (t - 15m, t], never left-labeled.
4. Rolling statistics (EWMA, 24h Z-score, 6h/24h low fractions, 60m/120m stats) are
   computed strictly by elapsed time over distinct received observations.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ml.cgm_v3.sources import CgmStream

HYPO_THRESHOLD_MMOL_L = 3.9
MAX_AGE_SEC = 900  # 15 min freshness limit
SESSION_RESET_GAP_SEC = 3600  # 60 min gap resets EWMA state

BASELINE_3_COLS = ["bg", "d15", "age_min"]
FEATURE_COLS_V3 = [
    "bg",
    "age_min",
    "d5",
    "d10",
    "d15",
    "d30",
    "d45",
    "d60",
    "d90",
    "d120",
    "rel_d15",
    "rel_d30",
    "last_step_slope",
    "slope_15",
    "slope_30",
    "slope_60",
    "slope_bdf2",
    "ols_slope_30m",
    "ols_slope_60m",
    "ols_resid_std_60m",
    "accel_15",
    "accel_30",
    "ewma_30",
    "ewma_diff",
    "min_60m",
    "max_60m",
    "mean_60m",
    "std_60m",
    "range_60m",
    "mean_120m",
    "std_120m",
    "bg_z24h",
    "bg_mean_24h",
    "bg_std_24h",
    "low_frac_24h",
    "low_frac_6h",
    "low_count_24h",
    "frac_neg_steps_30m",
    "consec_drops",
    "dist_39",
    "proj_5m",
    "proj_15m",
    "proj_30m_s15",
    "proj_30m_s30",
    "proj_30m_ols30",
    "proj_30m_acc",
    "ttt_15",
    "ttt_30",
    "ttt_ols30",
    "sin_hour",
    "cos_hour",
    "is_overnight",
    "n_obs_30m",
    "n_obs_60m",
    "n_obs_24h",
]

HR_FEATURE_COLS = ["hr_15m", "hr_60m", "hr_delta_15_60", "hr_z24h"]
FEATURE_COLS_V3_WITH_HR = FEATURE_COLS_V3 + HR_FEATURE_COLS

_LAGS_SEC = (300, 600, 900, 1800, 2700, 3600, 5400, 7200)
_EWMA_HALFLIFE_SEC = 1800.0  # 30 minutes elapsed-time halflife


def generate_decision_times(
    stream: CgmStream,
    schedule: str = "grid_15m",
) -> np.ndarray:
    """Generate decision timestamps independently of future reference coverage or labels.

    Supported schedules:
      - "grid_15m": clock-aligned 15-minute grid over receipt span
      - "grid_5m": clock-aligned 5-minute grid over receipt span
      - "on_receipt": one decision at each unique sample receipt time
      - "hybrid_receipt_5m": union of on-receipt times and clock-aligned 5-minute grid
      - "hybrid_receipt_15m": union of on-receipt times and clock-aligned 15-minute grid
    """
    r_ts = stream.receipt_ts_sec
    if len(r_ts) == 0:
        return np.zeros(0, dtype=np.int64)
    r_min = int(r_ts.min())
    r_max = int(r_ts.max())

    def _aligned_grid(step_sec: int) -> np.ndarray:
        start = ((r_min + step_sec - 1) // step_sec) * step_sec
        end = (r_max // step_sec) * step_sec
        if end < start:
            return np.zeros(0, dtype=np.int64)
        return np.arange(start, end + step_sec, step_sec, dtype=np.int64)

    if schedule == "grid_15m":
        return _aligned_grid(900)
    if schedule == "grid_5m":
        return _aligned_grid(300)
    if schedule == "on_receipt":
        return np.unique(r_ts)
    if schedule == "hybrid_receipt_5m":
        return np.unique(np.concatenate([np.unique(r_ts), _aligned_grid(300)]))
    if schedule == "hybrid_receipt_15m":
        return np.unique(np.concatenate([np.unique(r_ts), _aligned_grid(900)]))
    raise ValueError(f"Unknown schedule: {schedule}")


def _compute_features_from_sorted_history(
    t: int,
    h_ts: list[int] | np.ndarray,
    h_bg: list[float] | np.ndarray,
    ewma_val: float,
    hr_info: tuple[float, float, float, float] | None = None,
) -> tuple[np.ndarray, int, bool]:
    """Compute one causal feature vector from strictly past-received (meas_ts <= t) samples.

    Returns (features_array, latest_meas_ts, is_valid_fresh_reading).
    """
    n = len(h_ts)
    feat = np.full(len(FEATURE_COLS_V3), np.nan, dtype=np.float64)
    if n == 0:
        return feat, -1, False

    last_ts = int(h_ts[-1])
    bg0 = float(h_bg[-1])
    age_sec = t - last_ts
    age_min = age_sec / 60.0
    is_fresh = age_sec <= MAX_AGE_SEC

    # Latest exact lag helper: find latest sample with meas_ts <= t - lag_sec and age <= tol_sec
    def _lag(lag_sec: int, tol_sec: int) -> float:
        target = t - lag_sec
        # Backward scan over small sorted window (typically <= 288 elements for 24h)
        lo = 0
        hi = n
        while lo < hi:
            mid = (lo + hi) // 2
            if int(h_ts[mid]) <= target:
                lo = mid + 1
            else:
                hi = mid
        idx = lo - 1
        if idx >= 0 and (target - int(h_ts[idx])) <= tol_sec:
            return float(h_bg[idx])
        return math.nan

    bg5 = _lag(300, 600)
    bg10 = _lag(600, 600)
    bg15 = _lag(900, 900)
    bg30 = _lag(1800, 900)
    bg45 = _lag(2700, 900)
    bg60 = _lag(3600, 900)
    bg90 = _lag(5400, 1200)
    bg120 = _lag(7200, 1200)

    d5 = bg0 - bg5 if math.isfinite(bg5) else math.nan
    d10 = bg0 - bg10 if math.isfinite(bg10) else math.nan
    d15 = bg0 - bg15 if math.isfinite(bg15) else math.nan
    d30 = bg0 - bg30 if math.isfinite(bg30) else math.nan
    d45 = bg0 - bg45 if math.isfinite(bg45) else math.nan
    d60 = bg0 - bg60 if math.isfinite(bg60) else math.nan
    d90 = bg0 - bg90 if math.isfinite(bg90) else math.nan
    d120 = bg0 - bg120 if math.isfinite(bg120) else math.nan

    rel_d15 = d15 / max(1.0, bg15) if math.isfinite(d15) else math.nan
    rel_d30 = d30 / max(1.0, bg30) if math.isfinite(d30) else math.nan

    last_step_slope = math.nan
    if n >= 2:
        dt_prev_min = (last_ts - int(h_ts[-2])) / 60.0
        if dt_prev_min > 0.0:
            last_step_slope = (bg0 - float(h_bg[-2])) / dt_prev_min

    slope_15 = d15 / 15.0 if math.isfinite(d15) else math.nan
    slope_30 = d30 / 30.0 if math.isfinite(d30) else math.nan
    slope_60 = d60 / 60.0 if math.isfinite(d60) else math.nan
    slope_bdf2 = (3.0 * bg0 - 4.0 * bg15 + bg30) / 30.0 if (math.isfinite(bg15) and math.isfinite(bg30)) else math.nan
    accel_15 = (bg0 - bg15) - (bg15 - bg30) if (math.isfinite(bg15) and math.isfinite(bg30)) else math.nan
    accel_30 = (bg0 - bg30) - (bg30 - bg60) if (math.isfinite(bg30) and math.isfinite(bg60)) else math.nan

    # Elapsed-time slices in (t - W, t]
    t_arr = np.asarray(h_ts, dtype=np.int64)
    v_arr = np.asarray(h_bg, dtype=np.float64)

    def _window_slice(win_sec: int) -> tuple[np.ndarray, np.ndarray]:
        idx = int(np.searchsorted(t_arr, t - win_sec, side="right"))
        return t_arr[idx:], v_arr[idx:]

    t30, v30 = _window_slice(1800)
    t60, v60 = _window_slice(3600)
    _, v120 = _window_slice(7200)
    _, v6h = _window_slice(21600)
    _, v24 = _window_slice(86400)

    def _ols(wt: np.ndarray, wv: np.ndarray) -> tuple[float, float]:
        if len(wt) < 2:
            return math.nan, math.nan
        xm = (wt - t) / 60.0
        xc = xm - xm.mean()
        yc = wv - wv.mean()
        denom = float(np.dot(xc, xc))
        if denom <= 1e-6:
            return math.nan, math.nan
        slope = float(np.dot(xc, yc) / denom)
        resid = yc - slope * xc
        return slope, float(math.sqrt(float(np.mean(resid * resid))))

    ols30, _ = _ols(t30, v30)
    ols60, rstd60 = _ols(t60, v60)

    ewma_diff = bg0 - ewma_val if math.isfinite(ewma_val) else math.nan

    min60 = float(np.min(v60)) if len(v60) else math.nan
    max60 = float(np.max(v60)) if len(v60) else math.nan
    mean60 = float(np.mean(v60)) if len(v60) else math.nan
    std60 = float(np.std(v60, ddof=1)) if len(v60) >= 2 else math.nan
    range60 = (max60 - min60) if (math.isfinite(max60) and math.isfinite(min60)) else math.nan
    mean120 = float(np.mean(v120)) if len(v120) else math.nan
    std120 = float(np.std(v120, ddof=1)) if len(v120) >= 2 else math.nan

    mean24 = float(np.mean(v24)) if len(v24) >= 12 else math.nan
    std24 = float(np.std(v24, ddof=1)) if len(v24) >= 12 else math.nan
    bg_z24 = (bg0 - mean24) / max(0.2, std24) if math.isfinite(mean24) else math.nan
    low_cnt24 = float(np.sum(v24 < HYPO_THRESHOLD_MMOL_L)) if len(v24) else 0.0
    low_frac24 = low_cnt24 / len(v24) if len(v24) >= 12 else math.nan
    low_frac6 = float(np.mean(v6h < HYPO_THRESHOLD_MMOL_L)) if len(v6h) >= 4 else math.nan

    frac_neg_30 = float(np.mean(np.diff(v30) < 0.0)) if len(v30) >= 2 else math.nan
    consec_drops = 0.0
    if len(v_arr) >= 2:
        for k in range(len(v_arr) - 1, 0, -1):
            if v_arr[k] < v_arr[k - 1]:
                consec_drops += 1.0
            else:
                break
            if consec_drops >= 10.0:
                break

    dist_39 = bg0 - HYPO_THRESHOLD_MMOL_L
    eff_5 = 5.0 + min(max(age_min, 0.0), 15.0)
    eff_15 = 15.0 + min(max(age_min, 0.0), 15.0)
    eff_30 = 30.0 + min(max(age_min, 0.0), 15.0)
    proj_5m = bg0 + slope_15 * eff_5 if math.isfinite(slope_15) else math.nan
    proj_15m = bg0 + slope_15 * eff_15 if math.isfinite(slope_15) else math.nan
    proj_30m_s15 = bg0 + slope_15 * eff_30 if math.isfinite(slope_15) else math.nan
    proj_30m_s30 = bg0 + slope_30 * eff_30 if math.isfinite(slope_30) else math.nan
    proj_30m_ols30 = bg0 + ols30 * eff_30 if math.isfinite(ols30) else math.nan
    proj_30m_acc = (
        bg0 + slope_15 * eff_30 + 0.5 * (accel_15 / 225.0) * (eff_30 * eff_30)
        if (math.isfinite(slope_15) and math.isfinite(accel_15))
        else math.nan
    )

    def _ttt(slope: float) -> float:
        if not math.isfinite(slope):
            return math.nan
        if slope < -0.005:
            return float(np.clip((bg0 - HYPO_THRESHOLD_MMOL_L) / (-slope) - age_min, 0.0, 180.0))
        return 180.0

    sec_of_day = t % 86400
    phase = (sec_of_day / 3600.0) * math.pi / 12.0
    hour = sec_of_day // 3600
    is_ov = 1.0 if (hour >= 22 or hour < 7) else 0.0

    feat[:] = [
        bg0,
        age_min,
        d5,
        d10,
        d15,
        d30,
        d45,
        d60,
        d90,
        d120,
        rel_d15,
        rel_d30,
        last_step_slope,
        slope_15,
        slope_30,
        slope_60,
        slope_bdf2,
        ols30,
        ols60,
        rstd60,
        accel_15,
        accel_30,
        ewma_val,
        ewma_diff,
        min60,
        max60,
        mean60,
        std60,
        range60,
        mean120,
        std120,
        bg_z24,
        mean24,
        std24,
        low_frac24,
        low_frac6,
        low_cnt24,
        frac_neg_30,
        consec_drops,
        dist_39,
        proj_5m,
        proj_15m,
        proj_30m_s15,
        proj_30m_s30,
        proj_30m_ols30,
        proj_30m_acc,
        _ttt(slope_15),
        _ttt(slope_30),
        _ttt(ols30),
        math.sin(phase),
        math.cos(phase),
        is_ov,
        float(len(v30)),
        float(len(v60)),
        float(len(v24)),
    ]
    return feat, last_ts, is_fresh


class OnlineCgmFeatureState:
    """Strictly causal sample-by-sample feature updater (reference implementation for tests & parity)."""

    def __init__(self) -> None:
        self._samples_ts: list[int] = []
        self._samples_bg: list[float] = []
        self._seen_meas_ts: set[int] = set()
        self._ewma_val: float = math.nan
        self._ewma_last_ts: int = -1

    def ingest(self, meas_ts_sec: int, bg_mmol_l: float) -> None:
        if not math.isfinite(bg_mmol_l) or meas_ts_sec in self._seen_meas_ts:
            return
        self._seen_meas_ts.add(int(meas_ts_sec))
        # Maintain sorted order by measurement time (handles out-of-order delayed bursts safely)
        if not self._samples_ts or meas_ts_sec >= self._samples_ts[-1]:
            self._samples_ts.append(int(meas_ts_sec))
            self._samples_bg.append(float(bg_mmol_l))
            self._update_ewma_append(int(meas_ts_sec), float(bg_mmol_l))
        else:
            # Insert out-of-order late sample and recompute EWMA only over already-received samples <= current
            idx = int(np.searchsorted(np.asarray(self._samples_ts, dtype=np.int64), meas_ts_sec))
            self._samples_ts.insert(idx, int(meas_ts_sec))
            self._samples_bg.insert(idx, float(bg_mmol_l))
            self._recompute_ewma()
        # Trim strictly older than 24h + 2h relative to newest received sample
        cutoff = self._samples_ts[-1] - 93600
        while self._samples_ts and self._samples_ts[0] < cutoff:
            old_ts = self._samples_ts.pop(0)
            self._samples_bg.pop(0)
            self._seen_meas_ts.discard(old_ts)

    def _update_ewma_append(self, ts_sec: int, bg: float) -> None:
        if self._ewma_last_ts < 0 or (ts_sec - self._ewma_last_ts) > SESSION_RESET_GAP_SEC:
            self._ewma_val = bg
        else:
            dt = float(ts_sec - self._ewma_last_ts)
            alpha = 1.0 - math.pow(2.0, -dt / _EWMA_HALFLIFE_SEC)
            self._ewma_val = alpha * bg + (1.0 - alpha) * self._ewma_val
        self._ewma_last_ts = ts_sec

    def _recompute_ewma(self) -> None:
        ew = math.nan
        last = -1
        for ts_s, bg in zip(self._samples_ts, self._samples_bg):
            if last < 0 or (ts_s - last) > SESSION_RESET_GAP_SEC:
                ew = bg
            else:
                alpha = 1.0 - math.pow(2.0, -(ts_s - last) / _EWMA_HALFLIFE_SEC)
                ew = alpha * bg + (1.0 - alpha) * ew
            last = ts_s
        self._ewma_val = ew
        self._ewma_last_ts = last

    def featurize(self, decision_ts: int) -> tuple[np.ndarray, int, bool]:
        # Strictly exclude any sample with meas_ts > decision_ts
        if not self._samples_ts:
            return np.full(len(FEATURE_COLS_V3), np.nan, dtype=np.float64), -1, False
        if self._samples_ts[-1] <= decision_ts:
            return _compute_features_from_sorted_history(
                decision_ts, self._samples_ts, self._samples_bg, self._ewma_val
            )
        end = 0
        for i, ts_s in enumerate(self._samples_ts):
            if ts_s <= decision_ts:
                end = i + 1
            else:
                break
        sub_t = self._samples_ts[:end]
        sub_v = self._samples_bg[:end]
        ew = math.nan
        last = -1
        for ts_s, bg in zip(sub_t, sub_v):
            if last < 0 or (ts_s - last) > SESSION_RESET_GAP_SEC:
                ew = bg
            else:
                alpha = 1.0 - math.pow(2.0, -(ts_s - last) / _EWMA_HALFLIFE_SEC)
                ew = alpha * bg + (1.0 - alpha) * ew
            last = ts_s
        return _compute_features_from_sorted_history(decision_ts, sub_t, sub_v, ew)


def build_causal_features_vectorized(
    stream: CgmStream,
    decision_ts: np.ndarray,
    include_hr: bool = False,
) -> dict:
    """Fast vectorized strictly causal receipt-aware feature builder for a decision timeline.

    Guarantees exact equivalence to OnlineCgmFeatureState (no reading with receipt_ts > t or
    meas_ts > t can ever influence row t). Falls back to exact OnlineCgmFeatureState replay
    if receipt order differs from measurement order (e.g. out-of-order burst outages).
    """
    n_dec = len(decision_ts)
    col_names = FEATURE_COLS_V3_WITH_HR if include_hr else FEATURE_COLS_V3
    n_cols = len(col_names)
    if n_dec == 0 or len(stream.meas_ts_sec) == 0:
        return {
            "X": np.full((n_dec, n_cols), np.nan, dtype=np.float32),
            "feature_names": list(col_names),
            "latest_meas_ts": np.full(n_dec, -1, dtype=np.int64),
            "is_fresh": np.zeros(n_dec, dtype=bool),
        }

    m_ts = stream.meas_ts_sec
    r_ts = stream.receipt_ts_sec
    bg = stream.bg_mmol_l

    # Check if receipt order is strictly non-decreasing with measurement order
    is_ordered = bool(np.all(np.diff(r_ts) >= 0) and np.all(np.diff(m_ts) >= 0))
    if not is_ordered:
        # Exact online replay handling out-of-order delayed bursts safely
        order = np.argsort(r_ts, kind="mergesort")
        state = OnlineCgmFeatureState()
        X_out = np.full((n_dec, n_cols), np.nan, dtype=np.float32)
        latest_meas = np.full(n_dec, -1, dtype=np.int64)
        fresh = np.zeros(n_dec, dtype=bool)
        p = 0
        n_obs = len(order)
        for i, dt in enumerate(decision_ts.tolist()):
            while p < n_obs and int(r_ts[order[p]]) <= dt:
                oi = int(order[p])
                if int(m_ts[oi]) <= dt:
                    state.ingest(int(m_ts[oi]), float(bg[oi]))
                p += 1
            vec, lm, fr = state.featurize(dt)
            X_out[i, : len(FEATURE_COLS_V3)] = vec
            latest_meas[i] = lm
            fresh[i] = fr
        if include_hr:
            X_out[:, len(FEATURE_COLS_V3) :] = _compute_hr_features(stream, decision_ts)
        return {
            "X": X_out,
            "feature_names": list(col_names),
            "latest_meas_ts": latest_meas,
            "is_fresh": fresh,
        }

    # Fast strictly causal vectorized path (monotonic measurement & receipt order)
    # Availability time for observation j is max(receipt_ts[j], meas_ts[j])
    avail_ts = np.maximum(r_ts, m_ts)
    n_obs = len(m_ts)

    # Compute causal elapsed-time EWMA once over ordered observations (depends ONLY on 0..j)
    ewma_obs = np.empty(n_obs, dtype=np.float64)
    ewma_obs[0] = bg[0]
    for j in range(1, n_obs):
        gap = int(m_ts[j] - m_ts[j - 1])
        if gap > SESSION_RESET_GAP_SEC:
            ewma_obs[j] = bg[j]
        else:
            alpha = 1.0 - math.pow(2.0, -gap / _EWMA_HALFLIFE_SEC)
            ewma_obs[j] = alpha * bg[j] + (1.0 - alpha) * ewma_obs[j - 1]

    # Prefix sums over observations for O(1) exact elapsed-time rolling mean/std/count/low_frac
    pref_cnt = np.r_[0, np.arange(1, n_obs + 1, dtype=np.int64)]
    pref_sum = np.r_[0.0, np.cumsum(bg, dtype=np.float64)]
    pref_sq = np.r_[0.0, np.cumsum(bg * bg, dtype=np.float64)]
    is_low = (bg < HYPO_THRESHOLD_MMOL_L).astype(np.float64)
    pref_low = np.r_[0.0, np.cumsum(is_low, dtype=np.float64)]
    # Prefix sums for OLS slopes over exact elapsed time (centered at m_ts[0] to keep precision)
    t_rel = (m_ts - m_ts[0]).astype(np.float64) / 60.0
    pref_t = np.r_[0.0, np.cumsum(t_rel, dtype=np.float64)]
    pref_tt = np.r_[0.0, np.cumsum(t_rel * t_rel, dtype=np.float64)]
    pref_ty = np.r_[0.0, np.cumsum(t_rel * bg, dtype=np.float64)]
    neg_step = np.r_[0.0, (np.diff(bg) < 0.0).astype(np.float64)]
    pref_neg_step = np.r_[0.0, np.cumsum(neg_step, dtype=np.float64)]
    # Precompute consecutive drops strictly backward over observations
    consec_obs = np.zeros(n_obs, dtype=np.float64)
    for j in range(1, n_obs):
        if bg[j] < bg[j - 1]:
            consec_obs[j] = min(10.0, consec_obs[j - 1] + 1.0)

    # Index of latest available observation for each decision time t: avail_ts <= t
    r_idx = np.searchsorted(avail_ts, decision_ts, side="right") - 1
    has_obs = r_idx >= 0
    safe_r = np.maximum(r_idx, 0)

    latest_meas = np.where(has_obs, m_ts[safe_r], -1)
    bg0 = np.where(has_obs, bg[safe_r], np.nan)
    age_sec = np.where(has_obs, decision_ts - latest_meas, MAX_AGE_SEC + 1)
    age_min = np.where(has_obs, age_sec / 60.0, np.nan)
    is_fresh = has_obs & (age_sec <= MAX_AGE_SEC)

    # Helper: latest observation j <= r_idx[i] with m_ts[j] <= t - lag_sec and (t - lag_sec - m_ts[j]) <= tol_sec
    def _lag_vec(lag_sec: int, tol_sec: int) -> np.ndarray:
        target = decision_ts - lag_sec
        idx = np.minimum(np.searchsorted(m_ts, target, side="right") - 1, r_idx)
        ok = (idx >= 0) & has_obs
        out = np.full(n_dec, np.nan, dtype=np.float64)
        si = np.flatnonzero(ok)
        dt = target[si] - m_ts[idx[si]]
        ok2 = dt <= tol_sec
        out[si[ok2]] = bg[idx[si[ok2]]]
        return out

    bg5 = _lag_vec(300, 600)
    bg10 = _lag_vec(600, 600)
    bg15 = _lag_vec(900, 900)
    bg30 = _lag_vec(1800, 900)
    bg45 = _lag_vec(2700, 900)
    bg60 = _lag_vec(3600, 900)
    bg90 = _lag_vec(5400, 1200)
    bg120 = _lag_vec(7200, 1200)

    d5 = bg0 - bg5
    d10 = bg0 - bg10
    d15 = bg0 - bg15
    d30 = bg0 - bg30
    d45 = bg0 - bg45
    d60 = bg0 - bg60
    d90 = bg0 - bg90
    d120 = bg0 - bg120
    rel_d15 = d15 / np.clip(bg15, 1.0, None)
    rel_d30 = d30 / np.clip(bg30, 1.0, None)

    has_prev = has_obs & (r_idx >= 1)
    safe_rp = np.maximum(r_idx - 1, 0)
    dt_prev_min = np.where(has_prev, (m_ts[safe_r] - m_ts[safe_rp]) / 60.0, np.nan)
    last_step_slope = np.where(has_prev & (dt_prev_min > 0), (bg[safe_r] - bg[safe_rp]) / np.where(dt_prev_min > 0, dt_prev_min, 1.0), np.nan)

    slope_15 = d15 / 15.0
    slope_30 = d30 / 30.0
    slope_60 = d60 / 60.0
    slope_bdf2 = (3.0 * bg0 - 4.0 * bg15 + bg30) / 30.0
    accel_15 = (bg0 - bg15) - (bg15 - bg30)
    accel_30 = (bg0 - bg30) - (bg30 - bg60)

    # Exact elapsed-time window index bounds (l, r] covering m_ts in (t - win_sec, t] AND avail_ts <= t
    def _win_stats(win_sec: int, need_ols: bool = False, need_minmax: bool = False):
        l_idx = np.searchsorted(m_ts, decision_ts - win_sec, side="right")
        r_exc = np.maximum(l_idx, r_idx + 1)
        cnt = np.where(has_obs, r_exc - l_idx, 0)
        s1 = pref_sum[r_exc] - pref_sum[l_idx]
        s2 = pref_sq[r_exc] - pref_sq[l_idx]
        mean = np.where(cnt >= 1, s1 / np.maximum(cnt, 1), np.nan)
        var = np.where(cnt >= 2, np.maximum(0.0, (s2 - cnt * mean * mean) / np.maximum(cnt - 1, 1)), np.nan)
        std = np.sqrt(var)
        res = [cnt, mean, std, l_idx, r_exc]
        if need_ols:
            st = pref_t[r_exc] - pref_t[l_idx]
            stt = pref_tt[r_exc] - pref_tt[l_idx]
            sty = pref_ty[r_exc] - pref_ty[l_idx]
            tm = st / np.maximum(cnt, 1)
            sxx = stt - cnt * tm * tm
            sxy = sty - cnt * tm * mean
            syy = np.maximum(0.0, s2 - cnt * mean * mean)
            ok_ols = (cnt >= 2) & (sxx > 1e-6)
            slope = np.where(ok_ols, sxy / np.where(ok_ols, sxx, 1.0), np.nan)
            rss = np.maximum(0.0, syy - slope * sxy)
            rstd = np.where(ok_ols, np.sqrt(rss / np.maximum(cnt, 1)), np.nan)
            res.extend([slope, rstd])
        if need_minmax:
            # Fast rolling min/max via pandas rolling over obs would ignore t-win_sec when irregular;
            # compute directly with a monotonic deque in O(N_obs + N_dec) -> strictly exact!
            w_min = np.full(n_dec, np.nan, dtype=np.float64)
            w_max = np.full(n_dec, np.nan, dtype=np.float64)
            d_min: deque[int] = deque()
            d_max: deque[int] = deque()
            ptr_r = 0
            for i in range(n_dec):
                re = int(r_exc[i])
                li = int(l_idx[i])
                while ptr_r < re:
                    val = float(bg[ptr_r])
                    while d_min and bg[d_min[-1]] >= val:
                        d_min.pop()
                    d_min.append(ptr_r)
                    while d_max and bg[d_max[-1]] <= val:
                        d_max.pop()
                    d_max.append(ptr_r)
                    ptr_r += 1
                while d_min and d_min[0] < li:
                    d_min.popleft()
                while d_max and d_max[0] < li:
                    d_max.popleft()
                if cnt[i] >= 1:
                    w_min[i] = bg[d_min[0]]
                    w_max[i] = bg[d_max[0]]
            res.extend([w_min, w_max])
        return res

    cnt30, _, _, l30, r30_e, ols30, _ = _win_stats(1800, need_ols=True)
    cnt60, mean60, std60, _, _, ols60, rstd60, min60, max60 = _win_stats(3600, need_ols=True, need_minmax=True)
    _, mean120, std120, _, _ = _win_stats(7200)
    cnt6h, _, _, l6h, r6h_e = _win_stats(21600)
    cnt24, mean24, std24, l24, r24_e = _win_stats(86400)

    range60 = max60 - min60
    mean24_g = np.where(cnt24 >= 12, mean24, np.nan)
    std24_g = np.where(cnt24 >= 12, std24, np.nan)
    bg_z24 = (bg0 - mean24_g) / np.clip(std24_g, 0.2, None)
    low_cnt24 = np.where(has_obs, pref_low[r24_e] - pref_low[l24], 0.0)
    low_frac24 = np.where(cnt24 >= 12, low_cnt24 / np.maximum(cnt24, 1), np.nan)
    low_cnt6h = np.where(has_obs, pref_low[r6h_e] - pref_low[l6h], 0.0)
    low_frac6h = np.where(cnt6h >= 4, low_cnt6h / np.maximum(cnt6h, 1), np.nan)

    # Fraction of negative steps strictly inside (t - 30m, t]
    step_l = np.minimum(r30_e, l30 + 1)
    n_steps_30 = np.maximum(0, r30_e - step_l)
    neg_cnt_30 = pref_neg_step[r30_e] - pref_neg_step[step_l]
    frac_neg_30 = np.where(n_steps_30 >= 1, neg_cnt_30 / np.maximum(n_steps_30, 1), np.nan)
    consec_drops = np.where(has_obs, consec_obs[safe_r], 0.0)

    ewma_val = np.where(has_obs, ewma_obs[safe_r], np.nan)
    ewma_diff = bg0 - ewma_val

    dist_39 = bg0 - HYPO_THRESHOLD_MMOL_L
    eff_5 = 5.0 + np.clip(age_min, 0.0, 15.0)
    eff_15 = 15.0 + np.clip(age_min, 0.0, 15.0)
    eff_30 = 30.0 + np.clip(age_min, 0.0, 15.0)
    proj_5m = bg0 + slope_15 * eff_5
    proj_15m = bg0 + slope_15 * eff_15
    proj_30m_s15 = bg0 + slope_15 * eff_30
    proj_30m_s30 = bg0 + slope_30 * eff_30
    proj_30m_ols30 = bg0 + ols30 * eff_30
    proj_30m_acc = bg0 + slope_15 * eff_30 + 0.5 * (accel_15 / 225.0) * (eff_30 * eff_30)

    def _ttt_vec(slope: np.ndarray) -> np.ndarray:
        safe = np.where(slope < -0.005, -slope, 1.0)
        raw = np.clip((bg0 - HYPO_THRESHOLD_MMOL_L) / safe - age_min, 0.0, 180.0)
        return np.where(np.isfinite(slope), np.where(slope < -0.005, raw, 180.0), np.nan)

    sec_of_day = np.mod(decision_ts, 86400)
    phase = (sec_of_day / 3600.0) * (math.pi / 12.0)
    hour = sec_of_day // 3600
    is_ov = ((hour >= 22) | (hour < 7)).astype(np.float64)

    X_cgm = np.column_stack(
        [
            bg0,
            age_min,
            d5,
            d10,
            d15,
            d30,
            d45,
            d60,
            d90,
            d120,
            rel_d15,
            rel_d30,
            last_step_slope,
            slope_15,
            slope_30,
            slope_60,
            slope_bdf2,
            ols30,
            ols60,
            rstd60,
            accel_15,
            accel_30,
            ewma_val,
            ewma_diff,
            min60,
            max60,
            mean60,
            std60,
            range60,
            mean120,
            std120,
            bg_z24,
            mean24_g,
            std24_g,
            low_frac24,
            low_frac6h,
            low_cnt24,
            frac_neg_30,
            consec_drops,
            dist_39,
            proj_5m,
            proj_15m,
            proj_30m_s15,
            proj_30m_s30,
            proj_30m_ols30,
            proj_30m_acc,
            _ttt_vec(slope_15),
            _ttt_vec(slope_30),
            _ttt_vec(ols30),
            np.sin(phase),
            np.cos(phase),
            is_ov,
            cnt30.astype(np.float64),
            cnt60.astype(np.float64),
            cnt24.astype(np.float64),
        ]
    ).astype(np.float32)

    if include_hr:
        X_hr = _compute_hr_features(stream, decision_ts)
        X_out = np.hstack([X_cgm, X_hr])
    else:
        X_out = X_cgm

    return {
        "X": X_out,
        "feature_names": list(col_names),
        "latest_meas_ts": latest_meas,
        "is_fresh": is_fresh,
    }


def _compute_hr_features(stream: CgmStream, decision_ts: np.ndarray) -> np.ndarray:
    """Strictly causal wrist HR features using only receipt_ts <= decision_ts."""
    n_dec = len(decision_ts)
    out = np.full((n_dec, len(HR_FEATURE_COLS)), np.nan, dtype=np.float32)
    if stream.hr_meas_ts_sec is None or stream.hr_bpm is None or len(stream.hr_meas_ts_sec) == 0:
        return out
    ht = stream.hr_meas_ts_sec
    hrx = stream.hr_receipt_ts_sec if stream.hr_receipt_ts_sec is not None else ht
    hv = stream.hr_bpm
    avail = np.maximum(ht, hrx)
    order = np.argsort(avail, kind="mergesort")
    ht = ht[order]
    hv = hv[order]
    avail = avail[order]
    pref_sum = np.r_[0.0, np.cumsum(hv, dtype=np.float64)]
    pref_sq = np.r_[0.0, np.cumsum(hv * hv, dtype=np.float64)]
    r_idx = np.searchsorted(avail, decision_ts, side="right") - 1

    def _wmean(win_sec: int, min_cnt: int = 1) -> tuple[np.ndarray, np.ndarray]:
        l_idx = np.searchsorted(ht, decision_ts - win_sec, side="right")
        r_exc = np.maximum(l_idx, r_idx + 1)
        cnt = np.where(r_idx >= 0, r_exc - l_idx, 0)
        s1 = pref_sum[r_exc] - pref_sum[l_idx]
        s2 = pref_sq[r_exc] - pref_sq[l_idx]
        mean = np.where(cnt >= min_cnt, s1 / np.maximum(cnt, 1), np.nan)
        var = np.where(cnt >= max(2, min_cnt), np.maximum(0.0, (s2 - cnt * mean * mean) / np.maximum(cnt - 1, 1)), np.nan)
        return mean, np.sqrt(var)

    hr15, _ = _wmean(900, 1)
    hr60, _ = _wmean(3600, 2)
    hr24, sd24 = _wmean(86400, 12)
    out[:, 0] = hr15
    out[:, 1] = hr60
    out[:, 2] = hr15 - hr60
    out[:, 3] = (hr15 - hr24) / np.clip(sd24, 1.0, None)
    return out
