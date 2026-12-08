package com.diacontrol.wearable.data

import com.diacontrol.wearable.BuildConfig
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.util.concurrent.TimeUnit

data class ApiResult(
    val ok: Boolean,
    val statusCode: Int,
    val json: JSONObject? = null,
    val error: String? = null
)

class ApiClient(
    private val baseUrl: String = BuildConfig.API_BASE_URL.trimEnd('/')
) {
    private val client = OkHttpClient.Builder()
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(15, TimeUnit.SECONDS)
        .build()

    private val jsonMedia = "application/json; charset=utf-8".toMediaType()

    private fun post(path: String, body: JSONObject, token: String? = null, idempotencyKey: String? = null): ApiResult {
        val reqBuilder = Request.Builder()
            .url("$baseUrl$path")
            .post(body.toString().toRequestBody(jsonMedia))
        if (!token.isNullOrBlank()) reqBuilder.header("Authorization", "Bearer $token")
        if (!idempotencyKey.isNullOrBlank()) reqBuilder.header("Idempotency-Key", idempotencyKey)
        return execute(reqBuilder.build())
    }

    private fun patch(path: String, body: JSONObject, token: String): ApiResult {
        val req = Request.Builder()
            .url("$baseUrl$path")
            .patch(body.toString().toRequestBody(jsonMedia))
            .header("Authorization", "Bearer $token")
            .build()
        return execute(req)
    }

    private fun put(path: String, body: JSONObject, token: String): ApiResult {
        val req = Request.Builder()
            .url("$baseUrl$path")
            .put(body.toString().toRequestBody(jsonMedia))
            .header("Authorization", "Bearer $token")
            .build()
        return execute(req)
    }

    private fun get(path: String, token: String): ApiResult {
        val req = Request.Builder()
            .url("$baseUrl$path")
            .get()
            .header("Authorization", "Bearer $token")
            .build()
        return execute(req)
    }

    private fun delete(path: String, token: String): ApiResult {
        val req = Request.Builder()
            .url("$baseUrl$path")
            .delete()
            .header("Authorization", "Bearer $token")
            .build()
        return execute(req)
    }

    private fun execute(req: Request): ApiResult {
        return try {
            client.newCall(req).execute().use { resp ->
                val raw = resp.body?.string().orEmpty()
                val parsed = runCatching { JSONObject(raw) }.getOrNull()
                ApiResult(
                    ok = resp.isSuccessful,
                    statusCode = resp.code,
                    json = parsed,
                    error = if (resp.isSuccessful) null else (parsed?.optString("detail") ?: "HTTP ${resp.code}")
                )
            }
        } catch (e: Exception) {
            ApiResult(ok = false, statusCode = -1, error = e.message ?: "Network error")
        }
    }

    fun register(email: String, password: String, displayName: String, role: String, phoneE164: String?, fcmToken: String?): ApiResult {
        val obj = JSONObject()
            .put("email", email)
            .put("password", password)
            .put("display_name", displayName)
            .put("role", role)
        if (!phoneE164.isNullOrBlank()) obj.put("phone_e164", phoneE164)
        if (!fcmToken.isNullOrBlank()) obj.put("fcm_token", fcmToken)
        return post("/v1/auth/register", obj)
    }

    fun login(email: String, password: String): ApiResult =
        post("/v1/auth/login", JSONObject().put("email", email).put("password", password))

    fun enrollDevice(token: String, bandSerial: String, modelSetRevision: Int = 1): ApiResult =
        post("/v1/devices/enroll", JSONObject().put("band_serial", bandSerial).put("model_set_revision", modelSetRevision), token)

    fun uploadIncident(token: String, inc: IncidentEntity): ApiResult {
        val obj = JSONObject()
            .put("enrollment_id", inc.enrollmentId)
            .put("incident_seq", inc.incidentSeq)
            .put("episode_id", inc.episodeId)
            .put("condition_flags", inc.conditionFlags)
            .put("clock_delay_flags", inc.clockDelayFlags)
            .put("model_set_revision", inc.modelSetRevision)
            .put("onset_unix_sec", inc.onsetUnixSec)
            .put("phone_rx_unix_sec", inc.phoneRxUnixSec)
            .put("location_status", inc.locationStatus)
        if (inc.lat != null && inc.lon != null) {
            obj.put("lat", inc.lat)
                .put("lon", inc.lon)
                .put("location_accuracy_m", inc.locationAccuracyM ?: 0f)
                .put("location_source", inc.locationSource ?: "phone")
                .put("location_captured_unix_sec", inc.locationCapturedUnixSec ?: inc.phoneRxUnixSec)
        }
        return post("/v1/incidents", obj, token, "${inc.enrollmentId}:${inc.incidentSeq}")
    }

    fun patchLocation(token: String, serverIncidentId: String, inc: IncidentEntity): ApiResult {
        val obj = JSONObject()
            .put("lat", inc.lat ?: return ApiResult(false, 400, error = "No coordinates"))
            .put("lon", inc.lon ?: return ApiResult(false, 400, error = "No coordinates"))
            .put("location_accuracy_m", inc.locationAccuracyM ?: 0f)
            .put("location_source", inc.locationSource ?: "fused")
            .put("location_captured_unix_sec", inc.locationCapturedUnixSec ?: (System.currentTimeMillis() / 1000L))
        return patch("/v1/incidents/$serverIncidentId/location", obj, token)
    }

    fun getIncident(token: String, serverIncidentId: String): ApiResult =
        get("/v1/incidents/$serverIncidentId", token)

    fun acknowledgeIncident(token: String, serverIncidentId: String, note: String?): ApiResult =
        post("/v1/incidents/$serverIncidentId/ack", JSONObject().put("note", note ?: ""), token)

    fun inviteCaregiver(
        token: String,
        name: String,
        email: String?,
        phoneE164: String?,
        channels: List<String>,
        whatsappOptIn: Boolean,
        homeUnlockAuth: Boolean
    ): ApiResult {
        val obj = JSONObject()
            .put("caregiver_name", name)
            .put("channels", JSONArray(channels))
            .put("whatsapp_opted_in", whatsappOptIn)
            .put("home_unlock_authorized", homeUnlockAuth)
        if (!email.isNullOrBlank()) obj.put("caregiver_email", email)
        if (!phoneE164.isNullOrBlank()) obj.put("caregiver_phone_e164", phoneE164)
        return post("/v1/caregivers/invite", obj, token)
    }

    fun revokeCaregiver(token: String, grantId: String): ApiResult =
        delete("/v1/caregivers/$grantId", token)

    fun updateSettings(
        token: String,
        overnightStartMin: Int,
        overnightEndMin: Int,
        locationSharing: Boolean,
        homeBenignUrl: String?,
        homeAccessUrl: String?,
        homeDoorName: String?,
        homeEnabled: Boolean
    ): ApiResult {
        val obj = JSONObject()
            .put("overnight_start_min", overnightStartMin)
            .put("overnight_end_min", overnightEndMin)
            .put("location_sharing_enabled", locationSharing)
            .put("home_benign_webhook_url", homeBenignUrl)
            .put("home_access_webhook_url", homeAccessUrl)
            .put("home_door_name", homeDoorName)
            .put("home_actions_enabled", homeEnabled)
        return put("/v1/patients/settings", obj, token)
    }

    fun approveHomeAccess(token: String, requestId: String): ApiResult =
        post("/v1/home-access/$requestId/approve", JSONObject(), token)
}
