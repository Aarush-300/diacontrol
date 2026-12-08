# Model Card: `cgm_hypoglycemia_trajectory_v1`

- **Cohorts:** Manchester T1D-UOM (`17` participants) + BrisT1D-Open (`20` participants) = **`37` participants**
- **Windows:** `474,878` all-day 15-min windows (`9,274` positive 30-min onset windows; base rate `1.9530%`)
- **Target:** Glucose `< 3.9 mmol/L` (`70 mg/dL`) within next `30 min` given current `bg >= 3.9 mmol/L`
- **Calibrated Thresholds (Ensemble `0.85 * HistGBM + 0.15 * LogReg`):** `balanced = 0.272103`, `high_precision = 0.520876`, `high_recall = 0.184633`

## 5-Fold Out-of-Fold Evaluation (All 37 Participants)

| Model & Operating Point | Accuracy | ROC-AUC | PR-AUC | TP | FP | FN | Precision | Recall | F1 | FP / 24h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline 3-feat (`balanced`) | 0.9736 | 0.9407 | 0.3444 | 4359 | 7626 | 4915 | 0.364 | 0.470 | 0.410 | 1.54 |
| Ensemble 42-feat (`high_precision`) | 0.9856 | 0.9752 | 0.6060 | 3382 | 944 | 5892 | 0.782 | 0.365 | 0.497 | 0.19 |
| Ensemble 42-feat (`balanced`) | 0.9829 | 0.9752 | 0.6060 | 5237 | 4098 | 4037 | 0.561 | 0.565 | 0.563 | 0.83 |
| Ensemble 42-feat (`high_recall`) | 0.9769 | 0.9752 | 0.6060 | 6350 | 8052 | 2924 | 0.441 | 0.685 | 0.536 | 1.63 |
| Overnight Ensemble (`balanced`) | 0.9866 | 0.9803 | 0.6335 | 1646 | 1141 | 1215 | 0.591 | 0.575 | 0.583 | 0.62 |

## Chronological 24h Episode Replay (`cgm_trajectory_ensemble`, `balanced`)
- **Eligible Episodes:** `4810`
- **Episodes Warned Before Onset (Local):** `4141` (`86.1%`)
- **False Local Warnings / 24h:** `0.828`
- **Median Lead Time:** `600.0 s`

## Note
- Requires live CGM input; **not** compatible with the CGM-free ESP32-S3 wristband standalone mode (`nocturnal_low_glucose_wrist_hr_time_v2`).
