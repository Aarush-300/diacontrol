"""Train an offline HR-only 15-second-cadence seizure forecaster for enrolled wearers."""
import json
from pathlib import Path
from zipfile import ZipFile

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.datasets.my_seizure_gauge import MAYO_PARTICIPANTS, RAW_BASE, _parse_1hz_hr_from_zip
from ml.train_seizure_short import ROOT, DAY, PURGE, BUDGET, metrics

OUT = ROOT / "ml/artifacts/seizure_30_60s_hr15"
NAMES = ["hr_15s", "hr_30s", "hr_60s", "hr_5m", "hr_15m", "sd_15s", "sd_60s",
         "sd_5m", "delta_previous_15s", "delta_previous_30s", "delta_15s_5m",
         "coverage_15m", "utc_day_sin", "utc_day_cos"]


def features(start, values):
    edges = np.arange(900 + (-(start + 900) % 15), len(values) + 1, 15)
    valid = np.isfinite(values) & (values >= 30) & (values <= 220)
    clean = np.where(valid, values, 0).astype(float)
    counts, sums, squares = (np.r_[0., np.cumsum(a)] for a in (valid, clean, clean**2))
    means, stds, counts_by_window = {}, {}, {}
    for size in (15, 30, 60, 300, 900):
        def diff(arr):
            return arr[edges] - arr[edges - size]
        n = diff(counts)
        divisor = np.maximum(n, 1)
        mean = diff(sums) / divisor
        means[size] = mean
        stds[size] = np.sqrt(np.maximum(0, diff(squares) / divisor - mean**2))
        counts_by_window[size] = n
    usable = (counts_by_window[900] >= 630) & (counts_by_window[15] >= 10)
    deltas = []
    for width in (15, 30):
        n = counts[edges-width] - counts[edges-2*width]
        earlier = (sums[edges-width] - sums[edges-2*width]) / np.maximum(n, 1)
        usable &= n >= width * .6
        deltas.append(means[width] - earlier)
    ts = start + edges
    phase = 2*np.pi*(ts % DAY)/DAY
    x = np.column_stack([*means.values(), stds[15], stds[60], stds[300], *deltas,
                         means[15]-means[300], counts_by_window[900]/900, np.sin(phase), np.cos(phase)])
    return ts[usable], x[usable].astype("float32")


def participant(pid):
    with np.load(ROOT / f"ml/cache/v2/mayo_v2_{pid}.npz") as cache:
        ref = np.unique(cache["ts"])
        a, b = ref[[int(.6*len(ref)), int(.8*len(ref))]]
        events = np.unique(cache["all_seizures"])
    times, rows = [], []
    for archive in sorted((RAW_BASE / f"Mayo_{pid}").rglob("*.zip")):
        with ZipFile(archive) as z:
            hr = _parse_1hz_hr_from_zip(z)
        if hr is not None:
            t, x = features(*hr)
            times.append(t)
            rows.append(x)
    ts, ix = np.unique(np.concatenate(times), return_index=True)
    x = np.concatenate(rows)[ix]
    next_onset = np.r_[events, np.iinfo(np.int64).max][np.searchsorted(events, ts+30)]
    last = np.r_[0, events][np.searchsorted(events, ts, side="right")]
    # Limit scoring to periods where the session covers the prediction horizon.
    # Each row uses prior data only; session-end censoring uses availability metadata.
    with np.load(ROOT / f"ml/cache/v2/mayo_v2_{pid}.npz") as cache:
        intervals = sorted(cache["session_intervals"].tolist())
    starts, ends = np.array(intervals).T
    idx = np.searchsorted(starts, ts, side="right")-1
    usable = (ts-last > 1800) & (idx >= 0) & (np.maximum.accumulate(ends)[idx] >= ts+60)
    split = np.select([ts<a, (ts>=a+PURGE)&(ts<b), ts>=b+PURGE], [0,1,2], -1)
    return x[usable], np.where(next_onset<=ts+60,next_onset,0)[usable], split[usable]


def main():
    rng = np.random.default_rng(42)
    buckets = [[], [], []]
    for pid in MAYO_PARTICIPANTS:
        x, onset, split = participant(pid)
        for i, bucket in enumerate(buckets):
            mask = split == i
            if i == 0:
                mask &= (onset > 0) | (rng.random(len(x)) < .05)
            bucket.append((x[mask], onset[mask]))
        print("Extracted", pid, flush=True)
    train, cal, test = [tuple(np.concatenate(col) for col in zip(*bucket)) for bucket in buckets]
    models = {"logistic": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=400)),
              "boost": HistGradientBoostingClassifier(max_depth=3, max_iter=120, class_weight="balanced",
                                                       early_stopping=False, random_state=42)}
    def evaluate(scores, labels, cut):
        report = metrics(scores, labels, cut)
        report["false_windows_per_24_scored_hours"] *= 4
        return report
    reports, cuts = {}, {}
    for name, model in models.items():
        model.fit(train[0], train[1]>0)
        scores = model.predict_proba(cal[0])[:,1]
        allowed = int(len(scores)*15/DAY*BUDGET)
        cuts[name] = float(np.nextafter(np.sort(scores[cal[1]==0])[::-1][allowed], np.inf))
        reports[name] = evaluate(scores, cal[1], cuts[name])
    name = max(models, key=lambda k:(reports[k]["warned"],reports[k]["average_precision"]))
    OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(model=models[name], features=NAMES, threshold=cuts[name], cadence_sec=15,
                     release_status="DISABLED_UNVALIDATED_OFFLINE_ONLY"), OUT/"model.joblib")
    saved = joblib.load(OUT/"model.joblib")
    scores = saved["model"].predict_proba(test[0])[:,1]
    results = dict(selected=name, calibration=reports, threshold=cuts[name], train_windows=len(train[1]),
                   positive_train_windows=int((train[1]>0).sum()), test=evaluate(scores, test[1], cuts[name]))
    (OUT/"evaluation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(results["test"])


if __name__ == "__main__":
    main()
