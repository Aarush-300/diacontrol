# Model Card: `nocturnal_low_glucose_wrist_hr_time_v2`

- **Dataset:** HUPA-UCM Diabetes Dataset v1 (DOI: 10.17632/3hbcscwz44.1, CC BY 4.0)
- **Parser / Feature Schema:** `hupa_ucm_v2` / v2
- **Variant:** `wrist_hr_and_schedule_only`
- **Release Status:** `DISABLED_UNVALIDATED_OFFLINE_ONLY`
- **Cadence:** 900 s
- **Nested-Calibrated Threshold (firmware precision):** `0.607653021812439`

## Dataset & Exposure Summary
```json
{
  "participants_total": 25,
  "participants_with_eligible_bins": 24,
  "total_eligible_overnight_bins": 20203,
  "total_new_low_onset_bins": 712,
  "total_monitored_hours": 8508.0,
  "base_event_rate": 0.03524,
  "preceding_non_low_to_first_low_median_sec": 900.0
}
```

## Nested Cross-Participant CV (Window & Episode Replay)
| Model | Win ROC-AUC | Win PR-AUC | Eligible Ep | Ep Warned (Local) | Ep Warned (Caregiver) | False Warn / Unit | Monitored Hrs |
|---|---:|---:|---:|---:|---:|---:|---:|
| `baseline_constant_rate` | 0.47127 | 0.033261 | 376 | 0 (0.0) | 0 (0.0) | 0.0 | 8508.0 |
| `logreg_time_only` | 0.57053 | 0.042184 | 376 | 15 (0.0399) | 15 (0.0399) | 0.643 | 8508.0 |
| `logreg_hr_only` | 0.54443 | 0.040606 | 376 | 26 (0.0691) | 25 (0.0665) | 0.864 | 8508.0 |
| `logreg_hr_plus_time_deployable` | 0.56964 | 0.042985 | 376 | 34 (0.0904) | 34 (0.0904) | 0.798 | 8508.0 |
| `tree_depth3_hr_plus_time` | 0.54949 | 0.042458 | 376 | 36 (0.0957) | 36 (0.0957) | 0.641 | 8508.0 |
| `offline_comparator_steps_time` | 0.57045 | 0.044822 | 376 | 30 (0.0798) | 30 (0.0798) | 0.854 | 8508.0 |
| `offline_comparator_hr_steps_time` | 0.56978 | 0.044267 | 376 | 27 (0.0718) | 27 (0.0718) | 0.774 | 8508.0 |

## Limitations & Release Gate
- Deployable model uses HR and configured overnight schedule only; Fitbit steps kept as offline comparator.
- Trained on Fitbit Ionic HR and FreeStyle Libre 2 CGM; hardware transfer to ESP32 MAX30102 is unverified.
- Does not measure blood glucose or replace CGM.
- Autonomous medical escalation remains disabled until release-owner sensitivity/burden targets and clinical verification are met.
