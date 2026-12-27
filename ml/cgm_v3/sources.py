"""Source parsing, timestamp auditing, and receipt-time simulation for CGM v3."""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass, field
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_UOM_DIR = (
    ROOT
    / "ManchesterCSCoordinatedDiabetesStudy-V1.0.4"
    / "sharpic-ManchesterCSCoordinatedDiabetesStudy-ea52718"
)
DEFAULT_BRISTOL_ZIP = ROOT / "33z5jc8fa6tob21ptrugzqog08.zip"

# UK DST transition dates covering the 2023-2024 collection spans (naive local wall time)
_UK_DST_WINDOWS = (
    (pd.Timestamp("2023-03-26 01:00:00"), pd.Timestamp("2023-03-26 02:00:00")),
    (pd.Timestamp("2023-10-29 01:00:00"), pd.Timestamp("2023-10-29 02:00:00")),
    (pd.Timestamp("2024-03-31 01:00:00"), pd.Timestamp("2024-03-31 02:00:00")),
    (pd.Timestamp("2024-10-27 01:00:00"), pd.Timestamp("2024-10-27 02:00:00")),
)


def to_naive_epoch_sec(dt_index: pd.DatetimeIndex | pd.Series) -> np.ndarray:
    """Convert naive local wall-clock datetimes to epoch seconds immune to pandas resolution & host TZ."""
    ts = pd.DatetimeIndex(dt_index)
    if ts.tz is not None:
        ts = ts.tz_localize(None)
    return ((ts - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")).to_numpy(dtype=np.int64)


def _count_dst_window_rows(ts: pd.Series) -> int:
    count = 0
    for start, end in _UK_DST_WINDOWS:
        count += int(((ts >= start) & (ts < end)).sum())
    return count


def _assign_sessions(meas_ts_sec: np.ndarray, session_gap_sec: int = 3600) -> np.ndarray:
    if len(meas_ts_sec) == 0:
        return np.zeros(0, dtype=np.int32)
    gaps = np.r_[False, np.diff(meas_ts_sec) > session_gap_sec]
    return np.cumsum(gaps, dtype=np.int32)


def _apply_delay_and_outages(
    meas_ts_sec: np.ndarray,
    delay_sec: int,
    burst_outage_seed: int | None = None,
    outage_prob_per_session: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute simulated receipt times and optional synthetic burst outage drop/delay mask.

    Returns (receipt_ts_sec, keep_mask, quality_flags).
    """
    n = len(meas_ts_sec)
    receipt = meas_ts_sec + int(delay_sec)
    keep = np.ones(n, dtype=bool)
    qflags = np.zeros(n, dtype=np.int32)
    if burst_outage_seed is not None and outage_prob_per_session > 0.0 and n > 0:
        rng = np.random.default_rng(burst_outage_seed)
        # Inject realistic 15-45 min burst delays (~1 outage per ~3 days on average)
        step = max(1, 288 * 3)  # ~3 days of 5-min samples
        for start_i in range(0, n, step):
            if rng.random() < outage_prob_per_session:
                burst_len = int(rng.integers(3, 10))
                end_i = min(n, start_i + burst_len)
                # Delay entire burst until after the last sample in burst arrives + 120s
                release_ts = int(meas_ts_sec[end_i - 1]) + int(delay_sec) + 120
                receipt[start_i:end_i] = np.maximum(receipt[start_i:end_i], release_ts)
                qflags[start_i:end_i] |= 1  # bit 0: burst_delayed
    # Sort invariant preserved by callers via argsort when receipt order differs from meas order
    return receipt, keep, qflags


@dataclass
class CgmStream:
    """Standardized participant CGM stream separating measurement and receipt times."""

    pid: str
    source: str
    unit: str
    timezone_note: str
    device_info: str
    delay_assumption_sec: int
    burst_outage_applied: bool
    meas_ts_sec: np.ndarray
    receipt_ts_sec: np.ndarray
    bg_mmol_l: np.ndarray
    session_id: np.ndarray
    quality_flags: np.ndarray
    quality_summary: dict = field(default_factory=dict)
    # Optional paired wrist HR (for paired CGM+HR comparison on the 35 paired participants)
    hr_meas_ts_sec: np.ndarray | None = None
    hr_receipt_ts_sec: np.ndarray | None = None
    hr_bpm: np.ndarray | None = None

    def with_delay(
        self,
        delay_sec: int,
        burst_outage_seed: int | None = None,
        outage_prob_per_session: float = 0.0,
    ) -> "CgmStream":
        receipt, _, qf = _apply_delay_and_outages(
            self.meas_ts_sec,
            delay_sec=delay_sec,
            burst_outage_seed=burst_outage_seed,
            outage_prob_per_session=outage_prob_per_session,
        )
        hr_rx = (self.hr_meas_ts_sec + int(delay_sec)) if self.hr_meas_ts_sec is not None else None
        return CgmStream(
            pid=self.pid,
            source=self.source,
            unit=self.unit,
            timezone_note=self.timezone_note,
            device_info=self.device_info,
            delay_assumption_sec=int(delay_sec),
            burst_outage_applied=burst_outage_seed is not None and outage_prob_per_session > 0.0,
            meas_ts_sec=self.meas_ts_sec,
            receipt_ts_sec=receipt,
            bg_mmol_l=self.bg_mmol_l,
            session_id=self.session_id,
            quality_flags=qf,
            quality_summary=dict(self.quality_summary),
            hr_meas_ts_sec=self.hr_meas_ts_sec,
            hr_receipt_ts_sec=hr_rx,
            hr_bpm=self.hr_bpm,
        )


def _deduplicate_by_timestamp(
    df: pd.DataFrame, ts_col: str, val_col: str
) -> tuple[pd.Series, dict]:
    raw_rows = int(len(df))
    bad_ts = int(df[ts_col].isna().sum())
    bad_val = int(df[val_col].isna().sum())
    dst_rows = _count_dst_window_rows(df[ts_col].dropna())
    clean = df.dropna(subset=[ts_col, val_col])
    dup_mask = clean.duplicated(subset=[ts_col], keep=False)
    dup_rows = int(dup_mask.sum())
    conflicting_ts = int((clean.loc[dup_mask].groupby(ts_col)[val_col].nunique() > 1).sum()) if dup_rows else 0
    series = clean.groupby(ts_col)[val_col].median().sort_index()
    summary = {
        "raw_rows": raw_rows,
        "bad_ts_rows": bad_ts,
        "bad_val_rows": bad_val,
        "dst_window_rows": dst_rows,
        "duplicate_rows": dup_rows,
        "conflicting_duplicate_timestamps": conflicting_ts,
        "unique_valid_timestamps": int(len(series)),
    }
    return series, summary


def load_uom_streams(
    uom_dir: Path = DEFAULT_UOM_DIR,
    delay_sec: int = 60,
    include_hr: bool = False,
) -> list[CgmStream]:
    """Load Manchester T1D-UOM glucose (mmol/L) and optional 5-min Garmin HR."""
    glucose_dir = uom_dir / "Glucose Data"
    if not glucose_dir.is_dir():
        return []
    sleep_dir = uom_dir / "Sleep Data"
    streams: list[CgmStream] = []

    for gf in sorted(glucose_dir.glob("UoMGlucose*.csv")):
        raw_id = gf.stem.replace("UoMGlucose", "")
        pid = f"UOM_{raw_id}"
        df = pd.read_csv(gf)
        df["ts"] = pd.to_datetime(df["bg_ts"], dayfirst=True, errors="coerce")
        df["val"] = pd.to_numeric(df["value"], errors="coerce")
        series, summary = _deduplicate_by_timestamp(df, "ts", "val")
        if series.empty:
            continue
        meas_sec = to_naive_epoch_sec(series.index)
        vals = series.to_numpy(dtype=np.float64)
        dt_med = float(np.median(np.diff(meas_sec))) if len(meas_sec) > 1 else 0.0
        summary["median_interval_sec"] = dt_med
        summary["min_bg"] = round(float(vals.min()), 2)
        summary["max_bg"] = round(float(vals.max()), 2)
        receipt, _, qf = _apply_delay_and_outages(meas_sec, delay_sec=delay_sec)

        hr_ts_sec = hr_rx_sec = hr_vals = None
        if include_hr:
            sf = sleep_dir / f"UoMsleep{raw_id}.csv"
            if sf.is_file():
                sdf = pd.read_csv(sf, usecols=["sleep_ts", "heart_rate"])
                sdf["ts"] = pd.to_datetime(sdf["sleep_ts"], dayfirst=True, errors="coerce")
                sdf["hr"] = pd.to_numeric(sdf["heart_rate"], errors="coerce")
                sdf = sdf.dropna(subset=["ts", "hr"])
                sdf = sdf[(sdf["hr"] >= 30.0) & (sdf["hr"] <= 220.0)]
                if not sdf.empty:
                    hs = sdf.groupby("ts")["hr"].median().sort_index()
                    hr_ts_sec = to_naive_epoch_sec(hs.index)
                    hr_rx_sec = hr_ts_sec + int(delay_sec)
                    hr_vals = hs.to_numpy(dtype=np.float64)

        streams.append(
            CgmStream(
                pid=pid,
                source="manchester_t1d_uom",
                unit="mmol/L",
                timezone_note="Europe/London naive local wall time (UK study; DST windows flagged)",
                device_info="T1D-UOM CGM (5-15 min)",
                delay_assumption_sec=int(delay_sec),
                burst_outage_applied=False,
                meas_ts_sec=meas_sec,
                receipt_ts_sec=receipt,
                bg_mmol_l=vals,
                session_id=_assign_sessions(meas_sec),
                quality_flags=qf,
                quality_summary=summary,
                hr_meas_ts_sec=hr_ts_sec,
                hr_receipt_ts_sec=hr_rx_sec,
                hr_bpm=hr_vals,
            )
        )
    return streams


def load_bristol_streams(
    bristol_zip: Path = DEFAULT_BRISTOL_ZIP,
    delay_sec: int = 60,
    include_hr: bool = False,
) -> list[CgmStream]:
    """Load BrisT1D-Open processed glucose (mmol/L) and optional 5-min smartwatch HR."""
    if not bristol_zip.is_file():
        return []
    streams: list[CgmStream] = []

    with ZipFile(bristol_zip) as archive:
        for name in sorted(archive.namelist()):
            if "/processed_state/P" not in name or not name.endswith(".csv"):
                continue
            pid = f"BRIS_{Path(name).stem}"
            with archive.open(name) as stream:
                reader = csv.DictReader(io.TextIOWrapper(stream, encoding="utf-8"))
                bg_rows: list[tuple[str, str, str]] = []
                hr_rows: list[tuple[str, str]] = []
                for r in reader:
                    if r.get("bg"):
                        bg_rows.append((r["timestamp"], r["bg"], (r.get("device") or "").strip()))
                    if include_hr and r.get("hr"):
                        hr_rows.append((r["timestamp"], r["hr"]))
            if not bg_rows:
                continue
            df = pd.DataFrame(bg_rows, columns=["ts_raw", "val_raw", "device"])
            df["ts"] = pd.to_datetime(df["ts_raw"], format="mixed", errors="coerce")
            df["val"] = pd.to_numeric(df["val_raw"], errors="coerce")
            devs = sorted({d for d in df["device"].tolist() if d})
            series, summary = _deduplicate_by_timestamp(df, "ts", "val")
            if series.empty:
                continue
            meas_sec = to_naive_epoch_sec(series.index)
            vals = series.to_numpy(dtype=np.float64)
            summary["median_interval_sec"] = float(np.median(np.diff(meas_sec))) if len(meas_sec) > 1 else 0.0
            summary["min_bg"] = round(float(vals.min()), 2)
            summary["max_bg"] = round(float(vals.max()), 2)
            summary["devices"] = devs
            receipt, _, qf = _apply_delay_and_outages(meas_sec, delay_sec=delay_sec)

            hr_ts_sec = hr_rx_sec = hr_vals = None
            if include_hr and hr_rows:
                hdf = pd.DataFrame(hr_rows, columns=["ts_raw", "hr_raw"])
                hdf["ts"] = pd.to_datetime(hdf["ts_raw"], format="mixed", errors="coerce")
                hdf["hr"] = pd.to_numeric(hdf["hr_raw"], errors="coerce")
                hdf = hdf.dropna(subset=["ts", "hr"])
                hdf = hdf[(hdf["hr"] >= 30.0) & (hdf["hr"] <= 220.0)]
                if not hdf.empty:
                    hs = hdf.groupby("ts")["hr"].median().sort_index()
                    hr_ts_sec = to_naive_epoch_sec(hs.index)
                    hr_rx_sec = hr_ts_sec + int(delay_sec)
                    hr_vals = hs.to_numpy(dtype=np.float64)

            streams.append(
                CgmStream(
                    pid=pid,
                    source="brist1d_open",
                    unit="mmol/L",
                    timezone_note="Europe/London naive local wall time (UK study; DST windows flagged)",
                    device_info=", ".join(devs) if devs else "BrisT1D CGM",
                    delay_assumption_sec=int(delay_sec),
                    burst_outage_applied=False,
                    meas_ts_sec=meas_sec,
                    receipt_ts_sec=receipt,
                    bg_mmol_l=vals,
                    session_id=_assign_sessions(meas_sec),
                    quality_flags=qf,
                    quality_summary=summary,
                    hr_meas_ts_sec=hr_ts_sec,
                    hr_receipt_ts_sec=hr_rx_sec,
                    hr_bpm=hr_vals,
                )
            )
    return streams


def load_all_cgm_streams(
    uom_dir: Path = DEFAULT_UOM_DIR,
    bristol_zip: Path = DEFAULT_BRISTOL_ZIP,
    delay_sec: int = 60,
    include_hr: bool = False,
) -> list[CgmStream]:
    """Load all locally available CGM cohorts."""
    return load_uom_streams(uom_dir=uom_dir, delay_sec=delay_sec, include_hr=include_hr) + load_bristol_streams(
        bristol_zip=bristol_zip, delay_sec=delay_sec, include_hr=include_hr
    )
