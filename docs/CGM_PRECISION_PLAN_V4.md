# DiaControl V4 implementation plan for more precise glucose warnings

**Start by separating an ongoing low from a forecast of a new low. Then train and calibrate the model at the times readings actually arrive.** In the exploratory replay, the first change alone reduced false forecasts from 5.29 to 2.16 per monitored day while retaining 81.84% episode recall. The next challenge is to reject more false forecasts without delaying the first useful warning.

This plan covers the 30-minute CGM forecast. Keep seizure forecasting on its own scorecard. V4 is a proposed offline experiment. None of its settings are approved for patient use.

## What counts as an improvement

Keep **at least 80% of all observed episodes warned**, aim to retain V3's 85.61%, and reduce false forecasts to **at most one per 24 monitored hours**. Measure precision in two ways because a correct prediction and a useful interruption are different outcomes.

| Measure | V3 on receipt | Proposed V4 research goal |
|---|---:|---|
| Window precision, TP / (TP + FP) | 43.84% | Reach 50% first, then 60%. Track 80% as a stretch goal. |
| First useful warnings / all classifiable warnings, including duplicates | 11.88% | Reach 30% first, then 50%. Report the value including unresolved alerts too. |
| All-episode recall | 4,265 / 4,982 (85.61%) | ≥80% overall and separately overnight. Prefer fewer misses at equal burden. |
| False forecasts / 24 monitored hours | 5.29 | ≤2 in the first iteration, ≤1 in the next. Retain the original 0.25 target as a stretch comparison. |
| False forecasts plus duplicates / 24 monitored hours | 6.24 | ≤2 initially, ≤1 in the next iteration. Report both components. |
| Median / 10th percentile warning lead | 14 / 4 minutes | Preserve both where possible. Reject median below 10 minutes or 10th percentile below 4 minutes. |
| All episodes warned ≥5 minutes early | 3,559 / 4,982 (71.44%) | Preserve or improve this fraction in the final candidate. Also report warnings inside the uncertain onset interval. |
| Window recall / F1 / balanced accuracy | 34.89% / 38.85% / 67.00% | Improve all three at the chosen operating point. Reject precision gains that reduce window recall or F1 below the matched control. |
| Average precision / ROC-AUC | 0.36291 / 0.95103 | Raise average precision on the same windows. Report ROC-AUC and calibration changes separately. |
| Issued / coverage-adjusted accuracy | 97.85% / 97.82% | Preserve or improve both, keep each above 90%, and show the 98.04% always-negative comparison. |

These are development goals. Apply them to one frozen model and policy together. Show each failed goal. Never combine precision from a strict policy with recall from a permissive one.

**First milestone.** Require ≥50% window precision, ≥30% first-hit precision, ≥80% all-day episode recall, ≤2 false plus duplicate interruptions per day and the median and 10th-percentile lead limits. Hold decision coverage at or above the matched V3 control on the same input streams. Require both accuracy measures above 90% and no decline in window recall or F1. Score the overnight and five-minute lead targets even if they are still unmet.

**Final milestone.** Raise the precision goals to 60% and 50% respectively, reduce false plus duplicate interruptions to ≤1 per day, and require the overnight recall and five-minute lead goals too. The exploratory policies below are comparators. None has demonstrated this combined result.

### How much improvement is needed?

The [V3 evaluation](../ml/artifacts/cgm_v3/evaluation_v3.json) covers 37 participants and 121,736.95 monitored hours. The following counts use the `on_receipt` replay at `single@0.3262` with 60 seconds of assumed delay. The [V3 trainer](../ml/train_cgm_v3.py) exports `grid_15m`. Its saved episode ledger also uses that schedule. Rebuild the receipt-based ledger before attributing errors to individual episodes.

- **Window precision.** On the common 15-minute grid, V3 recorded 3,243 TP, 4,155 FP, 6,052 FN, 461,276 TN and 168 abstentions. At the same 3,243 TP, 50% precision permits 3,243 FP, and 60% permits 2,162. The first milestone requires eliminating 912 false-positive windows while keeping those true positives.
- **Warning precision.** Native replay recorded 4,265 first hits, 26,823 false forecasts, 4,818 repeats and 341 unresolved alerts. First-hit precision is 4,265 / (4,265 + 26,823 + 4,818) = 11.88%, or 11.77% with unresolved alerts included. Excluding duplicates gives 13.72%. Use the duplicate-inclusive definition for selection.
- **Joint target.** At 80% recall, this cohort requires at least 3,986 hits. One false forecast per monitored day allows 5,072 false forecasts. At exactly 3,986 hits, reaching 50% first-hit precision allows only 3,986 false forecasts **and duplicates combined**, about 0.79 per day. For 80% first-hit precision that allowance falls to 996, about 0.20 per day. Recalculate limits for each cohort and actual hit count.

## 1. Reproduce the comparison and fix evaluation first

Start with [the V3 feature builder](../ml/cgm_v3/features.py), [labels](../ml/cgm_v3/labels.py), [replay](../ml/replay.py) and [evaluation utilities](../ml/eval_utils.py). Add a separate `ml/train_cgm_v4.py` entry point and `ml/artifacts/cgm_v4/` output directory. Preserve V3 artifacts.

1. **Freeze the comparison.** Save the participant splits, source hashes, units, local time mapping, onset definition, 30-minute horizon, 900-second freshness limit and receipt-delay scenarios. Reproduce the V3 counts above before changing any rule. Report the exported 15-minute schedule separately.
2. **Keep raw predictions separate from notifications.** V3 passes the policy's `fired` flag to the common-grid evaluator. After suppression, a high-risk prediction may produce no new notification. Save the raw score, calibrated score, binary risk decision, issued status, actual alert action and suppression reason separately. Retain a V3-compatible table. For the new primary classifier comparison, recompute risk as of each grid time using only received data, with labels anchored to that same time. Also score native receipt decisions at their own timestamps. Rebaseline V3 under both definitions before testing for improvements.
3. **Keep evaluation participants independent.** V3 pools inner calibration streams across folds and uses outer results to choose the winner. In V4, reserve each outer group completely. Within the remaining people, use grouped inner folds for features, model choice, calibration and policy selection. Generate calibration predictions only for people excluded from that fit. Freeze each fold's complete pipeline before evaluating its outer people once. Never tune a global threshold on the concatenated outer predictions.
4. **Match alerts after replay.** Keep every observed onset, even during gaps or suppression. Match each warning to the earliest unmatched same-person onset 1–1,800 seconds ahead. Give each onset at most one hit. Count repeat-only matches as duplicates and unmatched alerts with adequate follow-up as false. Track incomplete follow-up separately and publish worst-case rates. Keep hours independent of model abstention. Use actual first-low and preceding non-low timestamps to flag uncertain lead.

**Exit check.** Each incident has one outcome. Hits plus misses equal the reference count. The four confusion counts plus abstentions equal known windows. A test that actually replaces outer labels and reruns selection must leave trained weights, calibration, thresholds and issued actions unchanged. Changing future readings must leave earlier features and actions unchanged.

## 2. Reduce unnecessary alerts with the existing model

The earlier in-memory experiments on the same 37 participants provide starting points. They are exploratory, and the saved V3 JSON contains only the original row. Reproduce the additional rows before ranking them. Thresholds below are model scores.

| On-receipt experiment | Hits | Episode recall | False / day | False + repeats / day | First-hit precision |
|---|---:|---:|---:|---:|---:|
| V3 threshold 0.3262 | 4,265 | 85.61% | 5.29 | 6.24 | 11.88% |
| Exclude ongoing lows from new forecasts | 4,077 | 81.84% | 2.16 | 3.01 | 21.07% |
| Same exclusion, trigger 0.255, reset 0.20, wait 5 minutes | 4,060 | 81.49% | 1.88 | 1.95 | 29.10% |
| Same exclusion, trigger 0.255, reset 0.15, wait 10 minutes | 3,987 | 80.03% | 1.61 | 1.65 | 32.25% |

**Use the five-minute setting as the first comparator.** The ten-minute setting cleared the minimum by one episode. The five-minute setting retained 73 more hits, but only about 68.8% of all episodes were warned at least five minutes early. Both settings need further work on early warnings. These comparisons change the reset level and waiting time together. Isolate their effects in the next experiment.

- **Correct the mismatch.** Training excludes ongoing lows, while V3 scores every fresh reading. For a fresh received glucose value below the project's 3.9 mmol/L threshold, mark the current low separately and inhibit only a new predictive alert. Never use future reference labels to do this. For exact historical reproduction, also test the prior implementation that set the forecast score to zero during a low. Explicitly distinguish this from missing data and test whether resetting the alert state changes results.
- **Control repeated notifications.** On fresh non-low readings, compare a single threshold with a policy that rearms only after the score falls below a reset level and the minimum interval has elapsed. Test 0, 5, 10 and 15 minutes independently of reset level. Compare immediate high-risk alerts with moderate-risk confirmation on a distinct, newer reading. Expire pending confirmations after gaps. Reprocessing one reading must never count as confirmation. Measure the first warnings delayed or blocked by each rule.
- **Protect against missed second events.** Test a new decline after observed recovery, nearby onsets, a worsening trajectory during suppression, stale data, out-of-order arrivals and reconnect batches. Compare a bounded high-risk override. Log every suppression and override. Preserve existing CGM safety alerts independently of the research forecaster, consistent with the [FDA safety communication on missed device alerts](https://www.fda.gov/medical-devices/safety-communications/fda-alerts-patients-regularly-check-diabetes-related-smartphone-device-alert-settings-especially).

**Exit check.** For every candidate publish IDs of hits gained, hits lost, alerts eliminated, duplicates, delayed first warnings and missed second episodes. Produce a table for each person and cohort. A drop in interruptions alone cannot establish improved classifier precision.

## 3. Improve discrimination at the same recall

Run the experiments in order. Change one factor at a time and compare at matched 80% and 85% episode recall wherever achievable. Use unaltered prevalence for calibration and testing.

| Experiment | Implementation | Evidence to keep it |
|---|---|---|
| A. Train on receipt | Retrain the existing histogram gradient boosting classifier at real receipt opportunities. Compare with the 15-minute-trained model on identical streams. Compare unweighted training with per-episode and per-person weighting so dense sampling does not dominate. | Higher window precision and average precision, with fewer false incidents at equal episode recall. |
| B. Learn from false forecasts | From training-only out-of-fold traces, classify errors into recovering falls, stable readings near the threshold, isolated jumps, repeated alerts, stale inputs and timing uncertainty. Review the largest categories first. Give confirmed difficult negatives modest extra weight, retaining ordinary negatives. Keep unknown outcomes out of supervised training. | Fewer errors in the targeted categories without more missed rapid falls or earlier warnings lost. |
| C. Test trajectory recovery | Add past-only features for slope reversal, disagreement between short and long trends, rebound from the recent minimum, elapsed time since recovery and actual sampling gaps. Compare with existing slope, variability and time-to-threshold features. Test a second classifier trained on out-of-fold candidate warnings only if errors persist. | Better precision at the same lead time. Reject a second stage that simply waits for the next reading and loses early hits. |
| D. Calibrate probabilities | Compare uncalibrated scores with logistic calibration and, where enough data exist, isotonic calibration. Use independent inner predictions. Check reliability plots, Brier score and log loss. Calibrate the full candidate pipeline after any weighting. | Lower calibration error with stable held-out performance. Refit thresholds after calibration. A monotone score transformation alone cannot improve ranking. |
| E. Personalize cautiously | Compare pooled and night-specific policies. For returning wearers, estimate a personal adjustment from prior observations with shrinkage toward the population setting. Use the population setting at cold start. Compare later chronological blocks with a purge covering feature history and label horizon. | Better median and worst-decile alarm burden across people, with no hidden drop in overnight or new-wearer recall. |

Defer additional sensors and larger sequence models until an error category justifies them. The [V3 report](../ml/artifacts/cgm_v3/cgm_v3_report.md) shows the existing multi-horizon model trailing the simpler boosted model on the reference grid.

## 4. Choose one configuration and verify it

**Selection rule.** On inner validation, sweep tied score groups at runtime precision and retain the no-warning and V3 controls. For each model, select its raw risk threshold using window precision subject to the recall and F1 checks. Separately replay its notification policies. Keep only candidates meeting the stage's coverage, lead, episode recall and burden constraints. Among these, discard candidates dominated on both precision measures and burden. Prefer the highest first-hit precision, then higher window precision, fewer false incidents, higher episode recall and longer 10th-percentile lead. Use unrounded counts for every pass or fail decision.

If no candidate meets all goals, mark the stage **unmet**. Report the lowest burden at ≥80% episode recall, the highest recall under one false forecast per day, and the best window precision at unchanged window recall. Publish any loss in other metrics alongside the improvement. Do not loosen the constraints after seeing the outer results.

**Validation matrix**

- Run all-day and 22:00–07:00 local overnight reports separately, also testing an overnight-only policy. Count overnight onsets by onset time and overnight interruptions by alert time. Reconcile boundary cases, including daytime hits from overnight alerts. Report overnight rates per nine monitored hours at the original 0.10 and 1.0 comparison limits.
- Compare Manchester and Bristol separately, including transfer in each direction. Replay zero-, one- and five-minute delays, burst outages and unreliable connectivity. V3 recall fell to 65.03% with five-minute delay and 57.47% with bursts. Distinguish unavailable inputs from model errors and avoid counting lost coverage as reduced burden.
- Report paired, participant-clustered 95% intervals for metric differences, per-person distributions, worst-decile burden and missed-event counts. Include specificity, FPR, FNR, NPV, MCC, false discovery rate, PR and ROC curves, prediction coverage, monitored hours, caregiver timing and delivery failures. Label simulated caregiver results. Report inconclusive comparisons when uncertainty is large.

**Deliverables in order**

1. Add `ml/tests/test_v4_evaluation.py`, a receipt-level trace and separate event and warning ledgers. Run `python -m pytest ml/tests -q`. Reconcile the V3 baseline and every denominator before policy work.
2. Save the policy comparison, confusion matrices, per-person errors, lead distributions and precision–recall versus burden tables. Keep raw health data and participant-level traces outside version control.
3. Export `evaluation_v4.json`, a model card and a manifest containing the actual training and inference schedules, feature order, calibration, thresholds, reset and expiry behavior, split hashes and release status. Replay the exported configuration against Python and the [Android adapter](../android/app/src/main/java/com/diacontrol/wearable/cgm/CgmReplayAdapter.kt) on identical traces.
4. Freeze the preferred configuration and confirm it silently on new participants. The existing 37 participants have already informed design decisions. Keep autonomous alerts disabled until independent confirmation and the project's [clinical release checks](CLINICAL_RELEASE_AND_LIMITATIONS.md) are complete.
