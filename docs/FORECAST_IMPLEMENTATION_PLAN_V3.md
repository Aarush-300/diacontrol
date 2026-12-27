# DiaControl v3 implementation plan

27 December 2026 · Research plan for seizure and low-glucose forecasting · Baseline commit `101efcb`

**Fix the glucose evaluation first.** A future glucose reading can change an earlier feature in the current pipeline. Retrain from scratch after the fix. Then test whether scoring on receipt of each continuous glucose monitor (CGM) reading gives earlier warnings with fewer false alarms. Keep seizure forecasting on a separate research track. The current wrist model warned of zero out of 476 eligible seizures.

The target for each condition is **greater than 90% window accuracy, a timely warning for every in-scope episode, and the fewest false alarms compatible with both**. All three must come from one frozen configuration on the same independent cohort. A single missed episode fails the full target. Even a perfect cohort result cannot guarantee every future episode.

## 1. What needs fixing

| Existing evaluation | What the result means | Decision for v3 |
|---|---|---|
| [Manchester + Bristol CGM](../ml/artifacts/cgm/evaluation.json) | The saved all-day result reports 98.29% accuracy. Always predicting no low gives 98.05%. The model warned of 4,141 of 4,810 eligible episodes, or **4,141 of 4,982 observed episodes (83.12%)**. There were 4,098 false local warnings, 0.828 per 24 scored hours. | Treat the results as historical. Audit the 669 eligible misses and 172 other observed events separately. Rebuild all thresholds and performance estimates. |
| [Overnight Bristol comparison](../ml/artifacts/bristol/evaluation.json) | On the same six held-out participants, CGM warned of 102/201 observed lows, wrist heart rate and time warned of 10/201, and combining them warned of 96/201. Only 135 events were eligible. | Start with CGM alone. Add wrist data only if a paired comparison shows a benefit. |
| [Wrist low glucose](../ml/artifacts/v2/nocturnal_low_glucose_wrist_hr_time_v2.md) | 34/376 eligible events warned, with 0.798 false warnings per nine monitored hours. The [earlier inventory](EPISODE_FORECAST_PLAN.md) counted 438 overnight onsets and 407 replay events. | Reconcile onset IDs before reporting all-event recall. The wristband senses pulse and motion. Live glucose forecasting requires a separate glucose feed. |
| [Wrist seizure](../ml/artifacts/v2/seizure_forecast_wrist_v2.md) | 0/476 eligible, with 0.307 false warnings per 24 monitored hours. Only 476 of 637 wearable-cohort annotations were eligible. The [15-second experiment](../ml/artifacts/seizure_30_60s_hr15/evaluation.json) achieved 99.95% accuracy and warned of 0/61 eligible events at a different horizon. | Test whether wrist signals improve on time-based predictions at the same alarm burden. Lowering a threshold alone cannot restore absent recordings. |

### Confirmed leakage in CGM features

In [`build_causal_cgm_features`](../ml/train_cgm.py), the mean for the 15-minute bin labeled 00:15 can include readings at 00:20 and 00:25. This affects `ewma_diff`, `bg_z24h`, `low_frac_24h` and `low_frac_6h`. In the local Manchester and Bristol files, **465,160 of 474,878** retained rows had at least one reading strictly after the decision and before the next bin. This includes **9,103 of 9,274** positive rows. These are counts of exposed rows. The effect on model performance requires a clean rerun.

**Regression fixture.** Start at midnight with eight readings five minutes apart, from 6.0 down to 5.3 mmol/L in steps of 0.1. Change only the 00:20 value from 5.6 to 4.2. The current 00:15 `ewma_diff` changes from about −0.0243 to +0.2491 while current glucose stays 5.7. After the fix, all features, scores and alarm states through 00:15 must remain identical. Run the same check when later samples are appended, delayed or deleted.

### How many episodes offered a chance to warn?

The following **input availability audit** used the local files and the current onset definition. It neither trained nor scored a classifier. For each onset, it checked whether at least one decision could use a non-low glucose reading no more than 15 minutes old. Each column uses all 4,982 observed transitions. The five-minute minimum lead is a proposed engineering sensitivity analysis.

| Decision schedule | Assumed delay per reading | At least 1 second and at most 30 minutes early | At least 5 and at most 30 minutes early |
|---|---:|---:|---:|
| Every 15 minutes | 1 minute | 4,901 | 4,826 |
| Every 5 minutes | 1 minute | 4,964 | 4,919 |
| On receipt | 1 minute | 4,976 | 4,917 |
| On receipt | None | 4,982 | 4,968 |
| On receipt | 5 minutes | 4,928 | 4,912 |

At one minute of delay, receipt-based scoring offers 75 more opportunities than the 15-minute grid, yet **six events still lack any opportunity**. A five-minute grid offers two more opportunities than receipt-based scoring at the longer minimum lead. Test both, plus a hybrid. Zero-delay coverage is partly built into the definition because each counted low follows a recent non-low reading. It says nothing about whether that low was predictable.

To reproduce, use the per-source parsing and median-by-timestamp logic in `load_datasets`. For each person, find each transition from ≥3.9 to <3.9 mmol/L within 20 minutes. Generate clock-aligned grids or add the specified delay to every sample time. At each decision t, take the latest sample with measurement time + delay ≤ t. Require age ≤15 minutes and value ≥3.9. Count each onset independently if a valid t falls inside the indicated interval. Ignore future label coverage, model history, collisions and suppression in this optimistic calculation. The historical 4,810 eligible events used different filters.

## 2. Freeze the scorecard before model development

Use the [existing forecast definitions](EPISODE_FORECAST_PLAN.md) for continuity. Record each change in a versioned experiment configuration. The proposed alarm targets below are engineering goals for model selection. They require clinical and wearer review before any product use.

| Measure | Rule for one model and warning policy |
|---|---|
| All-episode recall | Divide unique episodes warned in time by **all** in-scope reference episodes. Require a nonzero denominator and zero misses. Keep signal loss, warm-up, abstention, suppression, offline time and late delivery visible. Report eligible-only recall alongside it. |
| Window accuracy | Require (TP + TN) / (TP + TN + FP + FN) > 0.90 on the fixed comparison grid with known outcomes and issued decisions. Also report correct decisions / all known-outcome grid points, counting abstentions as failures. Require this coverage-adjusted figure to exceed 90% too. Show the four counts, decision coverage, always-negative accuracy, balanced accuracy, precision and area under the precision–recall curve. |
| False local incidents | Proposed targets of **≤0.25 per 24 monitored hours** for all-day CGM, **≤0.10 per nine monitored overnight hours** for nocturnal glucose and **≤0.10 per 24 monitored hours** for seizure. Minimize further among policies meeting the other goals. Report raw counts, exposure, rates per person, worst decile, duplicates and time in warning. |
| Timing and delivery | Report the median and 10th percentile of first warning lead, the fraction ≥5 minutes early for glucose, and the fraction of caregiver receipts before onset. Report cancellations, failed deliveries, late receipts and false caregiver alerts separately. A simulated receipt cannot establish real delivery. |

**Lock the scope.** Score all-day CGM and nocturnal glucose separately. Use 22:00 inclusive to 07:00 exclusive in verified local time for overnight onsets. Score overnight-only alarms within that schedule, including missed early-night events. Preserve the 30-minute glucose horizon with strictly positive lead to the first observed low. Retain the last non-low timestamp and flag warnings inside the uncertain crossing interval. Keep source-native thresholds explicit, including the HUPA <70 mg/dL definition. Report sustained lows as a secondary analysis without excluding brief lows from the primary count.

For seizures, use **more than 60 through 180 seconds** before onset as primary and **30 through 60 seconds inclusive** as a separate experiment. Report results on new wearers and later periods of known wearers separately. A post-onset detection earns no forecast credit. Keep the 131 timing-only seizure annotations visible as a separate population with no wrist inputs.

**Compare schedules fairly.** Retain a common 15-minute glucose and 60-second seizure grid for accuracy. At each grid time evaluate the policy's latest still-valid risk prediction using only information already received. Expired predictions count as abstentions. Replay actual warning times at native cadence for episode metrics. Report native-cadence accuracy separately. Reconcile monitored hours from the union of actual usable sensor intervals, independently of positive labels and score availability. Show scheduled hours, coverage gaps and reference-unknown time beside each rate. The old overnight 0.234 figure counts false positive windows per nine scored hours. Compute overnight incident rates directly from replay.

## 3. Implementation order and acceptance tests

### Change 1 — Rebuild the timelines and remove future inputs

1. Split [`ml/train_cgm.py`](../ml/train_cgm.py) into source parsing, online feature updates and independent reference labeling. Record measurement, receipt and decision times, units, source, quality and session. Where receipt times are missing, label the delay assumption and rerun at 0, 1 and 5 minutes with burst outages. Verify source time zones, daylight-saving transitions and person identities before splitting files.
2. Aggregate only samples available by t. Use right-closed, right-labeled trailing bins (t−15 min, t] for on-time streams and a receipt-aware replay for late data. Calculate rolling statistics by elapsed time, preserve missing bins as unknown and count distinct observations. Never allow a backfill to change a past decision.
3. Move `future_covered` out of decision generation. Unknown follow-up can censor a training label or leave an alarm unadjudicated. It must never erase an issued prediction or change the alert state. Report unadjudicated alarms separately with best- and worst-case burden. Rebuild derived data, scalers, weights, calibration and thresholds in a new versioned directory.
4. Extend [`ml/episode_coverage.py`](../ml/episode_coverage.py) to start from reference records before joining candidate windows. Replace the fixed clock offset with source-specific time handling. Fix window-dependent episode filtering in [`ml/train_hypoglycemia.py`](../ml/train_hypoglycemia.py). Preserve participants with no usable windows. Verify the Mayo and HUPA archives against [the manifests](../data/manifests/) before rebuilding the missing wrist caches. The current checkout has the two CGM inputs but lacks `data/raw` and `ml/cache/v2`.

**Exit test.** Reproduce the legacy counts separately, explain every change by episode ID and pass the future-mutation fixture above. Emit a ledger keyed by condition, person and source event ID with onset bounds, scope, split, available opportunities, first warning, first receipt and miss reason. Preserve all observed onsets even when there is no matching score. Document missing reference periods where the true number of episodes is unknowable.

### Change 2 — Make alarm counting match the device

Update [`ml/replay.py`](../ml/replay.py) and [`ml/eval_utils.py`](../ml/eval_utils.py). Generate incidents without reading event IDs, then match them to reference onsets. For each person and condition, assign each warning chronologically to the earliest unmatched onset in its legal interval. A repeated warning covering only an already matched episode is a duplicate. Count every other adjudicable unmatched warning as false. Publish false plus duplicate interruptions as well as distinct false incidents. Prevent a single warning from receiving credit for two same-condition episodes.

Replay the [firmware controller](../firmware/src/incident_fsm.cpp) with its 30-second cancel window, 60-second rearm after cancellation, merged condition offsets, reset and queue behavior. Credit a second condition only from its own trigger time. Test overlapping conditions on synthetic traces until paired data exist. Use observed cancellation times or a no-cancellation baseline. Never assume wearers recognize every false alert. Separate local onset, relay, caregiver receipt and acknowledgement.

**Exit test.** Add hand-scored fixtures to [`ml/tests`](../ml/tests/) and [firmware tests](../firmware/test/) for ties, boundary times, gaps, simultaneous risks, repeated highs, cancellation, reboot, retry and two nearby events. For example, a 00:10 low with warnings at 23:45 and 00:00 and no other nearby lows gives one hit, one duplicate and 25 minutes of first lead. With no prior warning, a 00:10 alert misses that onset. Require matching incident sequences in Python and the device simulation.

### Change 3 — Train and compare two independent forecasting tracks

| Track | First comparison | Next experiment and stop rule |
|---|---|---|
| CGM on Android | Retrain persistence, linear extrapolation, the existing three-feature baseline and the corrected boosted-tree/logistic ensemble on identical participants. Compare the 15-minute grid, five-minute grid, receipt-driven updates and receipt plus scheduled reassessment. | Estimate risk within 5, 15 and 30 minutes using actual elapsed slopes, drop consistency, recent variability, reading age and past-only personal baselines. Test per-episode weighting and training-only examples of falls that recover. Keep additional heart rate, activity or insulin inputs only if reliably available at inference and beneficial at matched burden. |
| Seizure on the wrist | Extend [`ml/train_seizure_hr15.py`](../ml/train_seizure_hr15.py) with aligned acceleration, heart rate, valid-sample masks and prior wearer baselines. Compare time-only, motion-only, heart-rate-only and fused logistic/boosted models at 15-second cadence. | Test personal cycles learned only from prior, available history and a small causal temporal model. Include exercise, poor contact and motion artifacts as training negatives. If wrist inputs fail to outperform time-only and matched random alarms on held-out people, pause wrist forecasting and investigate synchronized additional sensing, such as EEG, in a separate paired study. Keep seizure detection a separate endpoint. |

For context, [the wearable seizure study](https://pubmed.ncbi.nlm.nih.gov/40411751/) evaluated cycle information with wearable signals. [An event-based CGM study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10012121/) reports lead time and false positives alongside sensitivity. Their results cannot establish DiaControl performance.

Use outer participant groups, inner model selection and separate calibration participants. Hold out each CGM dataset in turn for a transfer check. For returning wearers use chronological blocks separated by maximum feature history plus forecast horizon. Fit preprocessing, model parameters, probability calibration and personal baselines using only allowed earlier data. Evaluate at natural prevalence. Save out-of-fold scores, split IDs and configuration hashes. Mutating test labels must leave every fitted parameter and threshold unchanged.

**Exit test.** Publish matched episode IDs recovered and lost, false incidents, lead times and coverage for every change. Retain a more complex model only if it improves recall at matched burden or lowers burden at equal recall without sacrificing warning time. If input coverage prevents full recall, prioritize the missed sensor intervals and data latency before another model iteration.

### Change 4 — Minimize false alarms without hiding misses

Replace the window F-score threshold search in `select_fbeta_threshold` with chronological policy selection on calibration participants. Include the current single threshold and a no-warning control. Test an immediate high-risk trigger and a moderate-risk trigger requiring confirmation on a **new** reading. Compare hysteresis, reset after observed recovery and bounded repeat suppression. Repeated evaluations of the same sample cannot confirm a trend. Test a bypass for sharply rising risk and log every suppressed opportunity.

1. Sweep thresholds at runtime precision, keeping tied scores together. Replay complete streams for each candidate. Plot unique episodes warned against false incidents per monitoring unit. Include the strict targets above and the older research budgets of two per seizure day and one per glucose night as reference points.
2. Among candidates passing both accuracy checks, zero misses and the applicable alarm limit, choose the fewest false incidents, then the fewest duplicates, then the greater 10th-percentile lead. Check caregiver burden independently. Compare each filter on and off at matched recall.
3. If none passes, report **target unmet**. Show the highest recall under the limit, the lowest burden at full recall if attainable, and the extra misses caused by each suppression rule. Flag any apparent improvement obtained by losing monitored hours. Do not retune on the test cohort.

**Exit test.** Export a single policy, model, feature contract and expiry rule per use case. The calibration replay must exactly reproduce the exported decisions, including threshold ties. A separate locked test must evaluate the actual exported configuration.

### Change 5 — Verify the complete system silently

- **Band and phone.** Add a research-only inference path in [`firmware/src/main.cpp`](../firmware/src/main.cpp). The current patient-alert flag also gates model execution. Keep research scores isolated from the motor and escalation queue. Version [feature schemas](../protocol/feature_schemas.json) and [exports](../ml/export_artifacts.py). On Android, implement a timestamped CGM replay adapter first, then a compatible authorized live feed with freshness checks. No feed means glucose forecasting is unavailable. Never replay stale alerts as current warnings.
- **Bench verification.** Compare Python, Android and firmware decisions on identical traces. Test clock drift, disconnection, delayed batches, Android background restrictions, duplicate uploads and offline recovery. Verify zero patient or caregiver messages in silent mode. Measure real relay delays using a test sink. A 30-second cancellation plus a simulated 15-second relay already consumes 45 seconds of a short seizure forecast. Measure sensor coverage and battery draw across a 48-hour run on the assembled hardware.
- **Independent confirmation.** Freeze the population, episode definitions, minimum monitored time, participant and event accrual, uncertainty method and policy before enrollment. Use paired reference annotations and the intended devices. Report participant-level results, clustered 95% intervals and a predeclared conservative bound for zero misses that accounts for repeated events per person. Incomplete reference coverage makes a full-coverage claim inconclusive. Once inspected, a cohort becomes development evidence for future revisions.

**Release decision.** Keep autonomous alerts disabled across firmware, Android and the backend. Require separate [clinical and hardware verification](CLINICAL_RELEASE_AND_LIMITATIONS.md) for each condition. Publish observed counts and uncertainty even if every measured target passes.

## First pull request

Start with the CGM regression fixture, receipt-aware feature builder, independent episode ledger and a read-only coverage report. Run `python -m pytest ml/tests -q` and record skipped data-dependent tests. Write the corrected baseline to a new artifact directory so the historical result remains reproducible. Review the before-and-after event counts and false-warning rates before adding any new model.
