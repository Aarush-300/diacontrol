# Model Card: `seizure_forecast_wrist_v1`

- **Dataset:** My Seizure Gauge (Zenodo record 17380899, 8 Mayo wearable archives + 3 seizure-times-only)
- **Variant:** `wrist_sensors_only`
- **Release Status:** `DISABLED_UNVALIDATED_OFFLINE_ONLY`
- **Cadence:** 60 s
- **Probability Threshold (OOF-calibrated):** 0.751634

## Dataset Summary
```json
{
  "wearable_participants": 8,
  "seizure_times_only_participants": 3,
  "total_eligible_minutes": 2986262,
  "total_positive_horizon_bins": 950,
  "base_positive_rate": 0.000318
}
```

## Cross-Participant Validation Comparison
| Model | ROC-AUC | PR-AUC | Sensitivity | False Alerts / Unit |
|---|---:|---:|---:|---:|
| `baseline_constant_rate` | 0.3036949346103788 | 0.0002477007120730028 | 0.0432 | 362.13 |
| `logreg_activity_only` | 0.48294982233012823 | 0.0003158041247731089 | 0.0032 | 2.0 |
| `logreg_hr_only` | 0.5313076466238352 | 0.0003349533722008112 | 0.0 | 2.0 |
| `logreg_hr_plus_activity` | 0.5033320837063878 | 0.00031364357894080616 | 0.0011 | 2.0 |
| `tree_depth3_hr_plus_activity` | 0.4741177155987293 | 0.0003321671787966369 | 0.0042 | 33.277 |

## Limitations & Release Gate
- Trained on Empatica E4 BVP-derived 1 Hz HR and 32 Hz ACC; transfer to ESP32 MAX30102 + MPU6050 is unverified.
- Short 1-3 minute forecast minus 30s cancel window and ~15s BLE/HTTPS relay leaves ~15-135s usable caregiver warning.
- Autonomous medical escalation is disabled until clinical and hardware validation completes.
