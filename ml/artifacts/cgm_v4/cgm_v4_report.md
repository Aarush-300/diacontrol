# DiaControl CGM V4 Evaluation Report (`cgm_v4_v4f_uniform_uncal+isotonic`)

- **Release Status:** `DISABLED_UNVALIDATED_OFFLINE_ONLY`
- **Config SHA-256:** `1b23b23b1cb82f48...`
- **V3 Exact Baseline Reproduced:** `True`
- **First Milestone:** `UNMET` · **Final Milestone:** `UNMET`
- **Exported Reference Policy:** `{'name': 'hyst@0.255/r0.2/w900', 'kind': 'hysteresis', 'threshold': 0.255, 'reset_th': 0.2, 'min_wait_sec': 900, 'ongoing_low_mode': 'inhibit_reset_state'}`

## V3 vs V4 Headline Metrics (All-Day, 37 Participants)

| Model / Setup | Grid Pri TP/FP/FN/TN | Grid Prec | Grid Rec | Grid F1 | Issued Acc | Cov-Adj Acc | ROC-AUC | PR-AUC | Ep Hits / All (Rec) | False / d | False+Dup / d | First-Hit Prec | Med / p10 Lead |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V3 `grid_15m` | 3043/3808/6236/460986 | 44.42% | 32.79% | 37.73% | 97.88% | 97.71% | 0.95067 | 0.36174 | 2870/4982 (57.61%) | 2.06 | 2.14 | 20.93% | 540.0s / 120.0s |
| V3 `on_receipt` | 3043/3808/6236/460986 | 44.42% | 32.79% | 37.73% | 97.88% | 97.71% | 0.95067 | 0.36174 | 4265/4982 (85.61%) | 5.29 | 6.24 | 11.88% | 840.0s / 240.0s |
| V4 strict nested `on_receipt` | 3596/5475/5683/459319 | 39.64% | 38.75% | 39.19% | 97.65% | 97.48% | 0.94898 | 0.35079 | 3978/4982 (79.85%) | 1.39 | 1.45 | 35.12% | 840.0s / 240.0s |

## Section 2 Policy Ablations on Existing V3 Model (`on_receipt`)

| Experiment | Hits | Ep Recall | False/d | False+Dup/d | First-Hit Prec | Hits Lost vs V3 |
|---|---:|---:|---:|---:|---:|---:|
| `v3_baseline` | 4265 | 85.61% | 5.29 | 6.24 | 11.88% | 0 |
| `excl_low_zero_score` | 4077 | 81.84% | 2.16 | 3.01 | 21.07% | 188 |
| `excl_low_inhibit_keep_state` | 4077 | 81.84% | 2.16 | 3.01 | 21.07% | 188 |
| `excl_low_inhibit_reset_state` | 4077 | 81.84% | 2.16 | 3.01 | 21.07% | 188 |
| `plan_th0255_r020_w5m` | 4060 | 81.49% | 1.88 | 1.95 | 29.10% | 402 |
| `plan_th0255_r015_w10m` | 3987 | 80.03% | 1.61 | 1.65 | 32.26% | 473 |
| `confirm_hi045_lo022_r015_w5m` | 3514 | 70.53% | 1.03 | 1.06 | 39.51% | 783 |
| `confirm_hi045_lo022_r015_w5m_ovr065` | 3606 | 72.38% | 1.13 | 1.38 | 33.98% | 691 |

## Section 3 Discrimination Experiments A–D (Comparator: `hyst@0.255/r0.20/w300`)

| Experiment | G_PR-AUC | G_ROC-AUC | Brier | G_Prec | G_Rec | G_F1 | Ep Rec | False+Dup/d | FHP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A1_receipt_uniform_v3f` | 0.35544 | 0.94957 | 0.015003 | 38.40% | 43.26% | 40.68% | 82.30% | 1.91 | 29.74% |
| `A2_receipt_episode_w_v3f` | 0.34717 | 0.94922 | 0.015149 | 37.00% | 42.89% | 39.73% | 84.93% | 2.06 | 28.84% |
| `A3_receipt_person_w_v3f` | 0.34941 | 0.94956 | 0.015074 | 38.02% | 42.80% | 40.27% | 82.38% | 1.96 | 29.26% |
| `B1_receipt_hard_neg_v3f` | 0.35562 | 0.94944 | 0.015027 | 42.15% | 34.91% | 38.19% | 79.65% | 1.47 | 34.69% |
| `C1_receipt_recovery_v4f` | 0.35247 | 0.94922 | 0.015089 | 37.14% | 43.48% | 40.07% | 83.10% | 2.02 | 28.75% |
| `C2_receipt_v4f_stage2` | 0.35378 | 0.94923 | 0.015081 | 37.58% | 43.08% | 40.14% | 83.00% | 1.98 | 29.13% |
| `D1_receipt_v4f_platt` | 0.35183 | 0.94921 | 0.015044 | 38.01% | 41.64% | 39.74% | 82.40% | 1.93 | 29.59% |
| `D2_receipt_v4f_isotonic` | 0.34996 | 0.94884 | 0.015044 | 38.12% | 41.34% | 39.66% | 82.30% | 1.91 | 29.75% |

## Milestone Checks (Unrounded)
```json
{
  "first_milestone_status": "UNMET",
  "first_milestone_checks": {
    "window_precision_ge_50pct": false,
    "first_hit_precision_ge_30pct": true,
    "all_episode_recall_ge_80pct": false,
    "false_plus_dup_per_day_le_2": true,
    "median_lead_ge_600s": true,
    "p10_lead_ge_240s": true,
    "coverage_ge_v3": true,
    "issued_acc_gt_90pct": true,
    "cov_adj_acc_gt_90pct": true,
    "window_recall_ge_v3": false,
    "window_f1_ge_v3": false
  },
  "final_milestone_status": "UNMET",
  "final_milestone_checks": {
    "window_precision_ge_60pct": false,
    "first_hit_precision_ge_50pct": false,
    "all_episode_recall_ge_80pct": false,
    "overnight_episode_recall_ge_80pct": false,
    "false_plus_dup_per_day_le_1": false,
    "median_lead_ge_600s": true,
    "p10_lead_ge_240s": true,
    "all_ep_ge_5min_early_ge_v3": false,
    "issued_acc_gt_90pct": true,
    "cov_adj_acc_gt_90pct": true
  }
}
```
