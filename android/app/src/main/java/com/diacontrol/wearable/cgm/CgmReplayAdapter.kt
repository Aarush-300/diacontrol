package com.diacontrol.wearable.cgm

import com.diacontrol.wearable.BuildConfig

/**
 * Timestamped CGM reading separating measurement time from receipt time.
 * Research-only adapter: never fires autonomous patient or caregiver alerts.
 */
data class CgmReading(
    val measurementUnixSec: Long,
    val receiptUnixSec: Long,
    val glucoseMmolL: Double,
    val source: String,
    val qualityFlags: Int = 0
)

enum class CgmForecastAvailability {
    AVAILABLE,
    NO_LIVE_FEED,
    STALE_READING,
    INSUFFICIENT_HISTORY
}

enum class OngoingLowMode {
    NONE,
    ZERO_SCORE,
    INHIBIT_KEEP_STATE,
    INHIBIT_RESET_STATE
}

data class CgmPolicyConfig(
    val triggerThreshold: Float,
    val confirmLoThreshold: Float? = null,
    val confirmMaxGapSec: Long = 960L,
    val resetThreshold: Float? = null,
    val minWaitSec: Long = 0L,
    val overrideThreshold: Float? = null,
    val ongoingLowMode: OngoingLowMode = OngoingLowMode.INHIBIT_RESET_STATE,
    val hypoThresholdMmolL: Double = 3.9,
    val maxAgeSec: Long = 900L,
    val expirySec: Long = 900L
)

data class CgmPolicyDecision(
    val decisionUnixSec: Long,
    val rawScore: Float?,
    val effectiveScore: Float?,
    val issued: Boolean,
    val isCurrentLow: Boolean,
    val riskPred: Boolean,
    val fired: Boolean,
    val suppressReason: String,
    val researchSilentOnly: Boolean = true,
    val patientAlertsAllowed: Boolean = false
)

data class CgmDecisionSnapshot(
    val decisionUnixSec: Long,
    val availability: CgmForecastAvailability,
    val latestMeasurementUnixSec: Long?,
    val readingAgeSec: Long?,
    val latestGlucoseMmolL: Double?,
    val isCurrentLow: Boolean,
    val trailingSamplesCount: Int,
    val ewmaMmolL: Double?,
    val ewmaDiffMmolL: Double?,
    val isResearchSilentOnly: Boolean = true,
    val patientAlertsAllowed: Boolean = false
)

/**
 * Receipt-aware causal CGM replay, freshness & V4 policy adapter.
 *
 * Guarantees:
 * - Only readings with receiptUnixSec <= decisionUnixSec and measurementUnixSec <= decisionUnixSec
 *   are visible to any feature or forecast decision.
 * - Stale readings (> maxAgeSec) return STALE_READING and never emit current warnings.
 * - Current low (< 3.9 mmol/L on fresh reading) is tracked SEPARATELY from missing/stale data.
 * - Mirrors ml/cgm_v4/policy_v4.py exactly (ongoing-low gating, confirm-on-new-reading with gap
 *   expiry, independent reset level and minWaitSec, and optional bounded high-risk override).
 * - Autonomous patient-facing alerts remain gated by BuildConfig.AUTONOMOUS_ALERTS_ENABLED (false).
 */
class CgmReplayAdapter(
    private val maxAgeSec: Long = 900L,
    private val sessionResetGapSec: Long = 3600L,
    private val ewmaHalfLifeSec: Double = 1800.0,
    private val retentionWindowSec: Long = 93600L,
    private val hypoThresholdMmolL: Double = 3.9
) {
    private val samples = ArrayList<CgmReading>()
    private val seenMeasurementTimes = HashSet<Long>()

    // Policy state (matches ml/cgm_v4/policy_v4.py)
    private var armedReset: Boolean = true
    private var lastFireTs: Long = Long.MIN_VALUE / 4
    private var inModConfirm: Boolean = false
    private var prevModTs: Long = -1L
    private var prevModMeasTs: Long = -1L

    fun clear() {
        samples.clear()
        seenMeasurementTimes.clear()
        resetPolicyState()
    }

    fun resetPolicyState() {
        armedReset = true
        lastFireTs = Long.MIN_VALUE / 4
        inModConfirm = false
        prevModTs = -1L
        prevModMeasTs = -1L
    }

    fun ingest(reading: CgmReading): Boolean {
        if (!reading.glucoseMmolL.isFinite() || reading.glucoseMmolL <= 0.0) {
            return false
        }
        if (!seenMeasurementTimes.add(reading.measurementUnixSec)) {
            return false
        }
        var insertAt = samples.size
        while (insertAt > 0 && samples[insertAt - 1].measurementUnixSec > reading.measurementUnixSec) {
            insertAt--
        }
        samples.add(insertAt, reading)
        val newest = samples.last().measurementUnixSec
        val cutoff = newest - retentionWindowSec
        while (samples.isNotEmpty() && samples.first().measurementUnixSec < cutoff) {
            val dropped = samples.removeAt(0)
            seenMeasurementTimes.remove(dropped.measurementUnixSec)
        }
        return true
    }

    /**
     * Evaluate strictly causal state at decisionUnixSec.
     * Queued historical readings that arrived late never produce retrospective current alerts.
     */
    fun snapshotAt(decisionUnixSec: Long): CgmDecisionSnapshot {
        val visible = samples.filter {
            it.receiptUnixSec <= decisionUnixSec && it.measurementUnixSec <= decisionUnixSec
        }
        if (visible.isEmpty()) {
            return CgmDecisionSnapshot(
                decisionUnixSec = decisionUnixSec,
                availability = CgmForecastAvailability.NO_LIVE_FEED,
                latestMeasurementUnixSec = null,
                readingAgeSec = null,
                latestGlucoseMmolL = null,
                isCurrentLow = false,
                trailingSamplesCount = 0,
                ewmaMmolL = null,
                ewmaDiffMmolL = null,
                isResearchSilentOnly = true,
                patientAlertsAllowed = BuildConfig.AUTONOMOUS_ALERTS_ENABLED
            )
        }

        val latest = visible.last()
        val ageSec = decisionUnixSec - latest.measurementUnixSec
        if (ageSec > maxAgeSec) {
            return CgmDecisionSnapshot(
                decisionUnixSec = decisionUnixSec,
                availability = CgmForecastAvailability.STALE_READING,
                latestMeasurementUnixSec = latest.measurementUnixSec,
                readingAgeSec = ageSec,
                latestGlucoseMmolL = latest.glucoseMmolL,
                isCurrentLow = false,
                trailingSamplesCount = visible.size,
                ewmaMmolL = null,
                ewmaDiffMmolL = null,
                isResearchSilentOnly = true,
                patientAlertsAllowed = BuildConfig.AUTONOMOUS_ALERTS_ENABLED
            )
        }

        var ewma = visible.first().glucoseMmolL
        var prevTs = visible.first().measurementUnixSec
        for (i in 1 until visible.size) {
            val s = visible[i]
            val gap = s.measurementUnixSec - prevTs
            ewma = if (gap > sessionResetGapSec) {
                s.glucoseMmolL
            } else {
                val alpha = 1.0 - Math.pow(2.0, -gap.toDouble() / ewmaHalfLifeSec)
                alpha * s.glucoseMmolL + (1.0 - alpha) * ewma
            }
            prevTs = s.measurementUnixSec
        }

        return CgmDecisionSnapshot(
            decisionUnixSec = decisionUnixSec,
            availability = CgmForecastAvailability.AVAILABLE,
            latestMeasurementUnixSec = latest.measurementUnixSec,
            readingAgeSec = ageSec,
            latestGlucoseMmolL = latest.glucoseMmolL,
            isCurrentLow = latest.glucoseMmolL < hypoThresholdMmolL,
            trailingSamplesCount = visible.size,
            ewmaMmolL = ewma,
            ewmaDiffMmolL = latest.glucoseMmolL - ewma,
            isResearchSilentOnly = true,
            patientAlertsAllowed = BuildConfig.AUTONOMOUS_ALERTS_ENABLED
        )
    }

    /**
     * Step the V4 notification policy using only already-received state & runtime float32 precision.
     * Exact parity with ml/cgm_v4/policy_v4.py::apply_policy_v4.
     */
    fun stepPolicy(
        decisionUnixSec: Long,
        rawScore: Float?,
        latestMeasurementUnixSec: Long?,
        isFresh: Boolean,
        isCurrentLow: Boolean,
        config: CgmPolicyConfig
    ): CgmPolicyDecision {
        val issued = isFresh && rawScore != null && rawScore.isFinite()
        val curLow = isFresh && isCurrentLow
        val effScore: Float? = if (issued) {
            if (config.ongoingLowMode == OngoingLowMode.ZERO_SCORE && curLow) 0.0f else rawScore
        } else {
            null
        }
        val riskPred = effScore != null && effScore >= config.triggerThreshold

        if (!issued || effScore == null) {
            inModConfirm = false
            prevModMeasTs = -1L
            return CgmPolicyDecision(
                decisionUnixSec, rawScore, effScore, false, curLow, false, false,
                "STALE_OR_MISSING", true, BuildConfig.AUTONOMOUS_ALERTS_ENABLED
            )
        }

        val inhibitLow = config.ongoingLowMode == OngoingLowMode.INHIBIT_KEEP_STATE ||
            config.ongoingLowMode == OngoingLowMode.INHIBIT_RESET_STATE
        if (inhibitLow && curLow) {
            if (config.ongoingLowMode == OngoingLowMode.INHIBIT_RESET_STATE) {
                armedReset = true
                inModConfirm = false
                prevModMeasTs = -1L
            }
            return CgmPolicyDecision(
                decisionUnixSec, rawScore, effScore, true, true, riskPred, false,
                "CURRENT_LOW", true, BuildConfig.AUTONOMOUS_ALERTS_ENABLED
            )
        }

        val rstTh = config.resetThreshold
        if (rstTh != null && !armedReset && effScore < rstTh) {
            armedReset = true
        }

        var wantFire = false
        var reason = "BELOW_THRESHOLD"
        val loTh = config.confirmLoThreshold
        val mts = latestMeasurementUnixSec ?: -1L

        if (effScore >= config.triggerThreshold) {
            wantFire = true
            inModConfirm = false
            prevModMeasTs = -1L
        } else if (loTh != null && effScore >= loTh) {
            if (inModConfirm && (decisionUnixSec - prevModTs) <= config.confirmMaxGapSec &&
                mts != prevModMeasTs && mts >= 0L
            ) {
                wantFire = true
                inModConfirm = false
                prevModMeasTs = -1L
            } else {
                reason = if (inModConfirm && (decisionUnixSec - prevModTs) > config.confirmMaxGapSec) {
                    "CONFIRM_GAP_EXPIRED"
                } else {
                    "AWAITING_CONFIRM"
                }
                inModConfirm = true
                prevModTs = decisionUnixSec
                prevModMeasTs = mts
            }
        } else {
            inModConfirm = false
            prevModMeasTs = -1L
        }

        if (!wantFire) {
            return CgmPolicyDecision(
                decisionUnixSec, rawScore, effScore, true, curLow, riskPred, false,
                reason, true, BuildConfig.AUTONOMOUS_ALERTS_ENABLED
            )
        }

        val waitBlocked = (decisionUnixSec - lastFireTs) < config.minWaitSec
        val resetBlocked = rstTh != null && !armedReset
        var finalReason = "FIRED"
        if (waitBlocked || resetBlocked) {
            val ovrTh = config.overrideThreshold
            if (ovrTh != null && effScore >= ovrTh) {
                finalReason = "BYPASS_OVERRIDE"
            } else {
                val sup = if (waitBlocked) "MIN_WAIT" else "WAITING_RESET"
                return CgmPolicyDecision(
                    decisionUnixSec, rawScore, effScore, true, curLow, riskPred, false,
                    sup, true, BuildConfig.AUTONOMOUS_ALERTS_ENABLED
                )
            }
        }

        lastFireTs = decisionUnixSec
        if (rstTh != null) {
            armedReset = false
        }
        return CgmPolicyDecision(
            decisionUnixSec, rawScore, effScore, true, curLow, riskPred, true,
            finalReason, true, BuildConfig.AUTONOMOUS_ALERTS_ENABLED
        )
    }

    /** Return true if a queued alert would be too stale to present as a current warning. */
    fun isAlertTooStale(alertDecisionUnixSec: Long, nowUnixSec: Long): Boolean {
        return (nowUnixSec - alertDecisionUnixSec) > maxAgeSec
    }
}
