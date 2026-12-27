# DiaControl CGM v3 Evaluation Report (`cgm_v3_cgm_hgb`)

- **Release Status:** `DISABLED_UNVALIDATED_OFFLINE_ONLY`
- **Config SHA-256:** `b49602b74c489944...`
- **Assumed Reading Delay:** `60 s`
- **Test-Label Mutation Invariance:** `True`
- **Cohorts:** `17` Manchester T1D-UOM + `20` BrisT1D-Open = **`37` participants**
- **Observed Episodes:** `4982` all-day (`1584` overnight)
- **Monitored Hours:** `121736.95` all-day (`10881.87` gap h) · `45203.34` overnight

## Model Comparison (`grid_15m`, 5-Fold Outer Participant-Grouped CV, `<= 2.0` FP/24h Budget)

| Model | ROC-AUC | PR-AUC | Issued Acc | Cov-Adj Acc | All-Ep Recall | Ep Hit / All | False / 24h | Dup | p10 Lead (s) | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `persistence` | 0.90832 | 0.2109 | 0.97428 | 0.97259 | 24.127% | 1202/4982 | 2.0783 | 9 | 120.0 | `TARGET UNMET` |
| `linear_extrapolation` | 0.9175 | 0.2167 | 0.97098 | 0.9693 | 47.330% | 2358/4982 | 2.2447 | 601 | 180.0 | `TARGET UNMET` |
| `baseline_3feat_hgb` | 0.93671 | 0.31706 | 0.97757 | 0.97588 | 58.972% | 2938/4982 | 2.3472 | 342 | 120.0 | `TARGET UNMET` |
| `cgm_logreg` | 0.94049 | 0.29258 | 0.97772 | 0.97603 | 54.316% | 2706/4982 | 2.2853 | 377 | 120.0 | `TARGET UNMET` |
| `cgm_hgb` | 0.95067 | 0.36174 | 0.97881 | 0.97712 | 57.607% | 2870/4982 | 2.0568 | 407 | 120.0 | `TARGET UNMET` |
| `cgm_ensemble` | 0.95045 | 0.35804 | 0.97873 | 0.97703 | 57.306% | 2855/4982 | 2.1339 | 382 | 120.0 | `TARGET UNMET` |
| `cgm_multihorizon_epw` | 0.95041 | 0.35311 | 0.97902 | 0.97733 | 54.958% | 2738/4982 | 2.2232 | 363 | 120.0 | `TARGET UNMET` |

## Strict Scorecard (`cgm_hgb`)

| Scope & Target | Status | Issued Acc | Cov-Adj Acc | All-Ep Recall | False / Unit | Unadj | Lead Med / p10 (s) |
|---|---|---:|---:|---:|---:|---:|---|
| All-Day strict (<=0.25/24h) | `TARGET UNMET` | 0.98091 | 0.97921 | 8.711% (434/4982) | 0.1285 | 13 | 240.0 / 60.0 |
| All-Day ref (<=2.0/24h) | `TARGET UNMET` | 0.97881 | 0.97712 | 57.607% (2870/4982) | 2.0568 | 188 | 540.0 / 120.0 |
| Overnight strict (<=0.10/9h) | `TARGET UNMET` | 0.9842 | 0.98263 | 8.902% (141/1584) | 0.0464 | 7 | 240.0 / 60.0 |
| Overnight ref (<=1.0/9h) | `TARGET UNMET` | 0.97982 | 0.97826 | 72.475% (1148/1584) | 1.1243 | 119 | 697.5 / 180.0 |

## Schedule Comparison (`cgm_hgb`, Common 15-min Grid Accuracy + Native Replay)

| Schedule | Issued Acc | Cov-Adj Acc | All-Ep Recall | False / 24h | False+Dup / 24h | p10 Lead (s) | >=5m Early |
|---|---:|---:|---:|---:|---:|---:|---:|
| `grid_15m` | 0.97881 | 0.97712 | 57.607% | 2.0568 | 2.1371 | 120.0 | 0.74111 |
| `grid_5m` | 0.97881 | 0.97712 | 81.554% | 6.1861 | 7.3206 | 240.0 | 0.85085 |
| `on_receipt` | 0.9785 | 0.97815 | 85.608% | 5.2881 | 6.2379 | 240.0 | 0.83447 |
| `hybrid_receipt_5m` | 0.97881 | 0.97712 | 88.579% | 10.129 | 12.4894 | 240.0 | 0.84432 |

## Delay & Outage Sensitivity (`on_receipt`)

| Condition | Cov-Adj Acc | All-Ep Recall | False / 24h | Unadjudicated | p10 Lead (s) |
|---|---:|---:|---:|---:|---:|
| `delay_0m` | 0.97946 | 85.106% | 4.973 | 291 | 300.0 |
| `delay_1m` | 0.97815 | 85.608% | 5.2881 | 341 | 240.0 |
| `delay_5m` | 0.97615 | 65.034% | 4.1271 | 303 | 300.0 |
| `delay_1m_burst_outages` | 0.9761 | 57.467% | 2.0553 | 188 | 120.0 |

## Note
- Autonomous patient-facing alerts remain disabled (`DISABLED_UNVALIDATED_OFFLINE_ONLY`).
