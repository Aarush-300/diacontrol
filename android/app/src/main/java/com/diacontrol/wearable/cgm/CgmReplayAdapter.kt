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

data class CgmDecisionSnapshot(
    val decisionUnixSec: Long,
    val availability: CgmForecastAvailability,
    val latestMeasurementUnixSec: Long?,
    val readingAgeSec: Long?,
    val latestGlucoseMmolL: Double?,
    val trailingSamplesCount: Int,
    val ewmaMmolL: Double?,
    val ewmaDiffMmolL: Double?,
    val isResearchSilentOnly: Boolean = true,
    val patientAlertsAllowed: Boolean = false
)

/**
 * Receipt-aware causal CGM replay and live-freshness adapter (v3).
 *
 * Guarantees:
 * - Only readings with receiptUnixSec <= decisionUnixSec and measurementUnixSec <= decisionUnixSec
 *   are visible to any feature or forecast decision.
 * - Stale readings (> maxAgeSec) return STALE_READING and never emit current warnings.
 * - Absent feed returns NO_LIVE_FEED (glucose forecasting unavailable).
 * - Autonomous patient-facing alerts remain gated by BuildConfig.AUTONOMOUS_ALERTS_ENABLED (false).
 */
class CgmReplayAdapter(
    private val maxAgeSec: Long = 900L,
    private val sessionResetGapSec: Long = 3600L,
    private val ewmaHalfLifeSec: Double = 1800.0,
    private val retentionWindowSec: Long = 93600L
) {
    private val samples = ArrayList<CgmReading>()
    private val seenMeasurementTimes = HashSet<Long>()

    fun clear() {
        samples.clear()
        seenMeasurementTimes.clear()
    }

    fun ingest(reading: CgmReading): Boolean {
        if (!reading.glucoseMmolL.isFinite() || reading.glucoseMmolL <= 0.0) {
            return false
        }
        if (!seenMeasurementTimes.add(reading.measurementUnixSec)) {
            return false
        }
        // Keep sorted by measurement time to handle delayed out-of-order burst arrivals safely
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
                trailingSamplesCount = visible.size,
                ewmaMmolL = null,
                ewmaDiffMmolL = null,
                isResearchSilentOnly = true,
                patientAlertsAllowed = BuildConfig.AUTONOMOUS_ALERTS_ENABLED
            )
        }

        // Elapsed-time causal EWMA strictly over visible samples <= decisionUnixSec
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
            trailingSamplesCount = visible.size,
            ewmaMmolL = ewma,
            ewmaDiffMmolL = latest.glucoseMmolL - ewma,
            isResearchSilentOnly = true,
            patientAlertsAllowed = BuildConfig.AUTONOMOUS_ALERTS_ENABLED
        )
    }

    /** Return true if a queued alert would be too stale to present as a current warning. */
    fun isAlertTooStale(alertDecisionUnixSec: Long, nowUnixSec: Long): Boolean {
        return (nowUnixSec - alertDecisionUnixSec) > maxAgeSec
    }
}
