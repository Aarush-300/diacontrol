package com.diacontrol.wearable.work

import android.content.Context
import androidx.work.BackoffPolicy
import androidx.work.Constraints
import androidx.work.CoroutineWorker
import androidx.work.ExistingWorkPolicy
import androidx.work.NetworkType
import androidx.work.OneTimeWorkRequestBuilder
import androidx.work.OutOfQuotaPolicy
import androidx.work.WorkManager
import androidx.work.WorkerParameters
import com.diacontrol.wearable.data.ApiClient
import com.diacontrol.wearable.data.DiaControlDatabase
import com.diacontrol.wearable.data.SecurePrefs
import java.util.concurrent.TimeUnit

class IncidentUploadWorker(
    appContext: Context,
    params: WorkerParameters
) : CoroutineWorker(appContext, params) {

    override suspend fun doWork(): Result {
        val prefs = SecurePrefs(applicationContext)
        val token = prefs.accessToken ?: return Result.retry()
        val dao = DiaControlDatabase.get(applicationContext).incidentDao()
        val api = ApiClient()

        var anyTransientFailure = false
        for (inc in dao.getPendingUploads()) {
            val res = api.uploadIncident(token, inc)
            if (res.ok && res.json != null) {
                val serverId = res.json.optString("server_incident_id")
                dao.updateUploadResult(inc.localId, "SERVER_ACCEPTED", serverId, null)
            } else if (res.statusCode in 400..499 && res.statusCode != 429) {
                dao.updateUploadResult(inc.localId, "UPLOAD_REJECTED", inc.serverIncidentId, res.error)
            } else {
                dao.updateUploadResult(inc.localId, "WAITING_NETWORK", inc.serverIncidentId, res.error)
                anyTransientFailure = true
            }
        }

        for (inc in dao.getPendingLocationUpdates()) {
            val sid = inc.serverIncidentId ?: continue
            val res = api.patchLocation(token, sid, inc)
            if (res.ok) {
                dao.updateLocation(
                    inc.localId,
                    inc.lat,
                    inc.lon,
                    inc.locationAccuracyM,
                    inc.locationSource,
                    inc.locationCapturedUnixSec,
                    inc.locationStatus,
                    pending = false
                )
            } else if (res.statusCode !in 400..499) {
                anyTransientFailure = true
            }
        }

        return if (anyTransientFailure) Result.retry() else Result.success()
    }

    companion object {
        fun enqueueImmediate(context: Context) {
            val req = OneTimeWorkRequestBuilder<IncidentUploadWorker>()
                .setExpedited(OutOfQuotaPolicy.RUN_AS_NON_EXPEDITED_WORK_REQUEST)
                .setConstraints(
                    Constraints.Builder()
                        .setRequiredNetworkType(NetworkType.CONNECTED)
                        .build()
                )
                .setBackoffCriteria(BackoffPolicy.EXPONENTIAL, 15, TimeUnit.SECONDS)
                .build()
            WorkManager.getInstance(context)
                .enqueueUniqueWork("diacontrol_incident_outbox", ExistingWorkPolicy.APPEND_OR_REPLACE, req)
        }
    }
}
