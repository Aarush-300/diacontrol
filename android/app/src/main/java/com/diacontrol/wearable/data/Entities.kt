package com.diacontrol.wearable.data

import androidx.room.Entity
import androidx.room.Index
import androidx.room.PrimaryKey

@Entity(
    tableName = "incidents",
    indices = [Index(value = ["enrollmentId", "incidentSeq"], unique = true)]
)
data class IncidentEntity(
    @PrimaryKey val localId: String,
    val enrollmentId: String,
    val incidentSeq: Long,
    val episodeId: Int?,
    val conditionFlags: Int,
    val clockDelayFlags: Int,
    val modelSetRevision: Int,
    val onsetUnixSec: Long,
    val phoneRxUnixSec: Long,
    val outboxState: String, // PHONE_PERSISTED | WAITING_NETWORK | SERVER_ACCEPTED | UPLOAD_REJECTED
    val serverIncidentId: String?,
    val lat: Double?,
    val lon: Double?,
    val locationAccuracyM: Float?,
    val locationSource: String?,
    val locationCapturedUnixSec: Long?,
    val locationStatus: String,
    val locationSyncPending: Boolean,
    val lastError: String?
)

@Entity(tableName = "band_status")
data class BandStatusEntity(
    @PrimaryKey val id: Int = 1,
    val bleConnected: Boolean,
    val authenticated: Boolean,
    val enrollmentStatus: String,
    val negotiatedMtuPayload: Int,
    val imuReady: Boolean,
    val ppgReady: Boolean,
    val batteryPercent: Int, // 255 = unknown
    val qualityFlags: Int,
    val pendingOnBand: Int,
    val queueDegraded: Boolean,
    val seizureEnabled: Boolean,
    val hypoEnabled: Boolean,
    val autonomousEscalationEnabled: Boolean,
    val lastSuccessfulSyncUnixSec: Long
)
