"""Offline 30-60 second seizure forecast for returning, monitored participants.

Run from the repository root with python -m ml.train_seizure_short.
The v2 cache supplies causal sensor summaries at the existing device cadence.
"""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.train_seizure import FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ml/artifacts/seizure_30_60s"
DAY = 86400
PURGE = 960
BUDGET = 2.0


def load_windows():
    parts = []
    for path in sorted((ROOT / "ml/cache/v2").glob("mayo_v2_*.npz")):
        with np.load(path) as d:
            ts, ix = np.unique(d["ts"], return_index=True)
            events = np.unique(d["all_seizures"])
            next_event = np.searchsorted(events, ts + 30)
            onset = np.append(events, np.iinfo(np.int64).max)[next_event]
            matched = np.where(onset <= ts + 60, onset, 0)
            phase = 2 * np.pi * (ts % DAY) / DAY
            x = np.column_stack((d["X"][ix], np.sin(phase), np.cos(phase))).astype("float32")
            # Chronological 60/20/20 per wearer. Purge feature and label overlap.
            a, b = ts[[int(.6 * len(ts)), int(.8 * len(ts))]]
            split = np.select([ts < a, (ts >= a + PURGE) & (ts < b), ts >= b + PURGE],
                              [0, 1, 2], default=-1)
            parts.append((x, matched, split, np.full(len(ts), path.stem.split("_")[-1]), ts))
    if len(parts) != 8:
        raise ValueError("Expected all eight Mayo v2 wearable caches")
    return tuple(np.concatenate(col) for col in zip(*parts))


def metrics(scores, onset, threshold):
    positive = onset > 0
    pred = scores >= threshold
    eligible = np.unique(onset[positive]).size
    hits = np.unique(onset[pred & positive]).size
    false = int(np.sum(pred & ~positive))
    return dict(windows=len(scores), eligible_episodes=eligible, warned=hits,
                episode_recall=hits / eligible if eligible else None,
                false_windows=false, false_windows_per_24_scored_hours=false * 1440 / len(scores),
                precision=int((positive & pred).sum()) / max(1, int(pred.sum())),
                accuracy=float(np.mean(pred == positive)),
                always_negative_accuracy=float(np.mean(~positive)),
                average_precision=float(average_precision_score(positive, scores)) if positive.any() else None,
                roc_auc=float(roc_auc_score(positive, scores)) if np.unique(positive).size == 2 else None)


def main():
    x, onset, split, pid, ts = load_windows()
    tr, cal, test = (split == i for i in range(3))
    rng = np.random.default_rng(42)
    neg = np.flatnonzero(tr & (onset == 0))
    sample = np.sort(np.r_[np.flatnonzero(tr & (onset > 0)), rng.choice(neg, min(len(neg), 300000), replace=False)])
    candidates = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=500)),
        "boost_depth2": HistGradientBoostingClassifier(max_depth=2, max_iter=100, min_samples_leaf=80,
                                                       class_weight="balanced", early_stopping=False, random_state=42),
        "boost_depth4": HistGradientBoostingClassifier(max_depth=4, max_iter=100, min_samples_leaf=80,
                                                       class_weight="balanced", early_stopping=False, random_state=42),
    }
    report = {}
    cuts = {}
    for name, model in candidates.items():
        model.fit(x[sample], onset[sample] > 0)
        scores = model.predict_proba(x[cal])[:, 1]
        neg_scores = np.sort(scores[onset[cal] == 0])[::-1]
        allowed = int(BUDGET * cal.sum() / 1440)
        cuts[name] = float(np.nextafter(neg_scores[allowed], np.inf))
        report[name] = metrics(scores, onset[cal], cuts[name])
    best = max(report, key=lambda n: (report[n]["warned"], report[n]["average_precision"]))
    scores = candidates[best].predict_proba(x[test])[:, 1]
    summary = dict(selected=best, release_status="DISABLED_UNVALIDATED_OFFLINE_ONLY", threshold=cuts[best],
                   cadence_sec=60, lead_seconds_inclusive=[30, 60], training_rows=len(sample),
                   training_positive_windows=int((onset[sample] > 0).sum()), calibration=report,
                   test=metrics(scores, onset[test], cuts[best]), per_patient={})
    for p in np.unique(pid):
        mask = pid[test] == p
        summary["per_patient"][str(p)] = metrics(scores[mask], onset[test][mask], cuts[best])
    OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(model=candidates[best], threshold=cuts[best],
                     features=FEATURE_NAMES + ["utc_day_sin", "utc_day_cos"],
                     release_status=summary["release_status"]), OUT / "model.joblib")
    (OUT / "evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(best, summary["test"])


if __name__ == "__main__":
    main()

