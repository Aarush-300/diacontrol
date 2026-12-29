# Model Card: `seizure_forecast_wrist_v2`

- **Dataset:** My Seizure Gauge (Zenodo record 17380899, 8 Mayo wearable archives + 3 seizure-times-only)
- **Parser / Feature Schema:** `my_seizure_gauge_v2` / v2
- **Variant:** `wrist_sensors_only`
- **Release Status:** `DISABLED_UNVALIDATED_OFFLINE_ONLY`
- **Cadence:** 60 s
- **Nested-Calibrated Threshold (firmware precision):** `0.751803994178772`

## Dataset & Exposure Summary
```json
{
  "wearable_participants": 8,
  "seizure_times_only_participants": 3,
  "total_eligible_minutes": 2986262,
  "total_monitored_hours": 49590.86,
  "total_positive_horizon_bins": 950,
  "base_positive_rate": 0.000318
}
```

## Nested Cross-Participant CV (Window & Episode Replay)
| Model | Win ROC-AUC | Win PR-AUC | Eligible Ep | Ep Warned (Local) | Ep Warned (Caregiver) | False Warn / Unit | Monitored Hrs |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_constant_rate` | 0.30369 | 0.000248 | 476 | 0 (0.0) | 0 (0.0) | 0.0 | 49590.85 |
| `logreg_activity_only` | 0.48295 | 0.000316 | 476 | 1 (0.0021) | 1 (0.0021) | 0.342 | 49590.85 |
| `logreg_hr_only` | 0.53131 | 0.000335 | 476 | 0 (0.0) | 0 (0.0) | 0.47 | 49590.85 |
| `logreg_hr_plus_activity` | 0.50333 | 0.000314 | 476 | 0 (0.0) | 0 (0.0) | 0.307 | 49590.85 |
| `tree_depth3_hr_plus_activity` | 0.47412 | 0.000332 | 476 | 0 (0.0) | 0 (0.0) | 0.0 | 49590.85 |

## Limitations & Release Gate
- Trained on Empatica E4 BVP-derived 1 Hz HR and 32 Hz ACC; transfer to ESP32 MAX30102 + MPU6050 is unverified.
- Short 1-3 minute forecast minus 30s cancel window and ~15s relay means caregiver arrival is after onset for <=45s lead times.
- Autonomous medical escalation remains disabled until release-owner targets and clinical validation are met.
