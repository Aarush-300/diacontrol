# Model Card: `nocturnal_low_glucose_wrist_v1`

- **Dataset:** HUPA-UCM Diabetes Dataset v1 (DOI: 10.17632/3hbcscwz44.1, CC BY 4.0)
- **Variant:** `wrist_sensors_only`
- **Release Status:** `DISABLED_UNVALIDATED_OFFLINE_ONLY`
- **Cadence:** 900 s
- **Probability Threshold (OOF-calibrated):** 0.631699

## Dataset Summary
```json
{
  "participants_total": 25,
  "participants_with_eligible_bins": 24,
  "total_eligible_overnight_bins": 27409,
  "total_new_low_onset_bins": 761,
  "base_event_rate": 0.02776
}
```

## Cross-Participant Validation Comparison
| Model | ROC-AUC | PR-AUC | Sensitivity | False Alerts / Unit |
|---|---:|---:|---:|---:|
| `baseline_constant_rate` | 0.4681956492409338 | 0.026078285487028993 | 0.5046 | 19.15 |
| `logreg_activity_time_only` | 0.5665242608064804 | 0.034848229423093305 | 0.0368 | 1.0 |
| `logreg_hr_only` | 0.5434345352522061 | 0.03144730104148654 | 0.0263 | 1.0 |
| `logreg_hr_plus_activity` | 0.5628768899727838 | 0.03369083778234061 | 0.0355 | 1.0 |
| `tree_depth3_hr_plus_activity` | 0.5357007214511393 | 0.030891523520024174 | 0.0315 | 1.157 |

## Limitations & Release Gate
- Trained on Fitbit Ionic 1-min HR/steps and FreeStyle Libre 2 15-min CGM; transfer to ESP32 MAX30102 + MPU6050 is unverified.
- Does not measure blood glucose or replace CGM.
- Autonomous medical escalation is disabled until clinical and hardware validation completes.
