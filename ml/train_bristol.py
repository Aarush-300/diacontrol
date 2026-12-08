"""Train Bristol overnight 30-minute forecasts. Usage: python -m ml.train_bristol ARCHIVE.zip"""
import csv
import io
import json
import sys
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score

OUT = Path(__file__).resolve().parent / "artifacts" / "bristol"
WRIST = ["hr", "hr_mean", "hr_delta", "sin", "cos"]
CGM = ["bg", "bg_change", "age"]


def participant(stream, pid):
    reader = csv.DictReader(io.TextIOWrapper(stream))
    rows = [(r["timestamp"], r["bg"], r["hr"]) for r in reader if r["bg"] or r["hr"]]
    raw = pd.DataFrame(rows, columns=["timestamp","bg","hr"])
    raw["timestamp"] = pd.to_datetime(raw.timestamp, format="mixed")
    for col in ("bg","hr"):
        raw[col] = pd.to_numeric(raw[col], errors="coerce")
    raw = raw.groupby("timestamp")[["bg", "hr"]].median().sort_index()
    glucose = raw.bg.dropna()
    if glucose.empty:
        return pd.DataFrame(), 0
    # An observed normal-to-low transition with at most 20 minutes between readings.
    times = glucose.index
    onset = (glucose < 3.9) & (glucose.shift() >= 3.9) & (times.to_series().diff() <= pd.Timedelta(minutes=20))
    events = times[onset & ((times.hour >= 22) | (times.hour < 7))]
    grid = pd.date_range(times.min().ceil("15min"), times.max().floor("15min"), freq="15min")
    grid = grid[(grid.hour >= 22) | (grid.hour < 7)]
    frame = pd.DataFrame(index=grid)
    hr = raw.hr.where(raw.hr.between(30, 220)).resample("15min", closed="right", label="right").mean()
    frame["hr"] = hr
    frame["hr_mean"] = hr.rolling(4, min_periods=2).mean()
    frame["hr_delta"] = frame.hr - frame.hr_mean
    phase = (grid.hour + grid.minute / 60) * np.pi / 12
    frame["sin"], frame["cos"] = np.sin(phase), np.cos(phase)
    frame["bg"] = glucose.reindex(grid, method="ffill", tolerance=pd.Timedelta("15min"))
    earlier = glucose.reindex(grid - pd.Timedelta("15min"), method="ffill", tolerance=pd.Timedelta("15min"))
    frame["bg_change"] = frame.bg - earlier.to_numpy()
    latest = times.to_series().reindex(grid, method="ffill")
    frame["age"] = (grid.to_series() - latest).dt.total_seconds() / 60
    # Require current reference and follow-up in each successive 15-minute interval.

    def future_covered(offset):
        edge = grid + pd.Timedelta(minutes=offset)
        last = times.to_series().reindex(edge, method="ffill")
        return (edge - last).to_numpy() < np.timedelta64(15, "m")
    valid = frame.hr.notna() & frame.bg.notna() & future_covered(15) & future_covered(30)
    next_idx = events.searchsorted(grid, side="right")
    next_event = events.append(pd.DatetimeIndex([pd.Timestamp("2099-01-01")])).take(next_idx)
    frame["event"] = np.where(next_event <= grid + pd.Timedelta("30min"), next_event.strftime("%Y%m%d%H%M"), "")
    frame["pid"] = pid
    return frame.loc[valid], len(events)


def metrics(frame, scores, cutoff, total):
    y = frame.event.ne("").to_numpy()
    pred = scores >= cutoff
    fp = int((pred & ~y).sum())
    tp = int((pred & y).sum())
    hits = len(frame.loc[pred & y, ["pid", "event"]].drop_duplicates())
    return dict(windows=len(y), positives=int(y.sum()), tp=tp, fp=fp, accuracy=float((pred == y).mean()),
                window_recall=tp/int(y.sum()), eligible=len(frame.loc[y, ["pid","event"]].drop_duplicates()),
                hits=hits, all_episodes=total, false_per_9h=fp*36/len(y), ap=float(average_precision_score(y,scores)))


def main():
    frames, counts = [], {}
    with ZipFile(sys.argv[1]) as archive:
        for name in sorted(archive.namelist()):
            if "/processed_state/P" in name and name.endswith(".csv"):
                pid = Path(name).stem
                with archive.open(name) as stream:
                    frame, counts[pid] = participant(stream, pid)
                frames.append(frame)
    data = pd.concat(frames)
    ids = np.random.default_rng(42).permutation(sorted(counts))
    groups = dict(test=list(ids[:6]), calibration=list(ids[6:10]), train=list(ids[10:]))
    train, cal, test = (data[data.pid.isin(groups[k])] for k in ("train","calibration","test"))
    OUT.mkdir(exist_ok=True)
    report = dict(groups=groups, episode_inventory=counts, results={})
    for name, cols in dict(wrist=WRIST, cgm=CGM, combined=CGM+WRIST).items():
        model = HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,early_stopping=False,random_state=42)
        model.fit(train[cols], train.event.ne(""))
        scores = model.predict_proba(cal[cols])[:,1]
        negatives = np.sort(scores[cal.event.eq("")])[::-1]
        cutoff = float(np.nextafter(negatives[len(cal)//36],np.inf))
        report["results"][name] = metrics(test, model.predict_proba(test[cols])[:,1], cutoff,
                                          sum(counts[p] for p in groups["test"]))
        joblib.dump(dict(model=model, columns=cols, threshold=cutoff),OUT / (name+".joblib"))
    (OUT/"evaluation.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report["results"],indent=2))


if __name__ == "__main__":
    main()


