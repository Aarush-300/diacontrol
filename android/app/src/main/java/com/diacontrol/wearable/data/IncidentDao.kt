package com.diacontrol.wearable.data

import androidx.room.Dao
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.Query
import kotlinx.coroutines.flow.Flow

@Dao
interface IncidentDao {
    @Insert(onConflict = OnConflictStrategy.IGNORE)
    suspend fun insertIfAbsent(entity: IncidentEntity): Long

    @Query("SELECT * FROM incidents WHERE enrollmentId = :enrollmentId AND incidentSeq = :seq LIMIT 1")
    suspend fun findByKey(enrollmentId: String, seq: Long): IncidentEntity?

    @Query("SELECT * FROM incidents WHERE outboxState IN ('PHONE_PERSISTED', 'WAITING_NETWORK') ORDER BY phoneRxUnixSec ASC")
    suspend fun getPendingUploads(): List<IncidentEntity>

    @Query("SELECT * FROM incidents WHERE serverIncidentId IS NOT NULL AND locationSyncPending = 1")
    suspend fun getPendingLocationUpdates(): List<IncidentEntity>

    @Query("UPDATE incidents SET outboxState = :state, serverIncidentId = :serverId, lastError = :err WHERE localId = :localId")
    suspend fun updateUploadResult(localId: String, state: String, serverId: String?, err: String?)

    @Query("UPDATE incidents SET lat = :lat, lon = :lon, locationAccuracyM = :acc, locationSource = :src, locationCapturedUnixSec = :capSec, locationStatus = :status, locationSyncPending = :pending WHERE localId = :localId")
    suspend fun updateLocation(
        localId: String,
        lat: Double?,
        lon: Double?,
        acc: Float?,
        src: String?,
        capSec: Long?,
        status: String,
        pending: Boolean
    )

    @Query("SELECT * FROM incidents ORDER BY phoneRxUnixSec DESC LIMIT 50")
    fun observeRecent(): Flow<List<IncidentEntity>>

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun upsertBandStatus(status: BandStatusEntity)

    @Query("SELECT * FROM band_status WHERE id = 1")
    fun observeBandStatus(): Flow<BandStatusEntity?>
}
