package com.diacontrol.wearable.data

import android.content.Context
import android.content.SharedPreferences
import androidx.security.crypto.EncryptedSharedPreferences
import androidx.security.crypto.MasterKey

class SecurePrefs(context: Context) {
    private val prefs: SharedPreferences

    init {
        val masterKey = MasterKey.Builder(context)
            .setKeyScheme(MasterKey.KeyScheme.AES256_GCM)
            .build()
        prefs = EncryptedSharedPreferences.create(
            context,
            "diacontrol_keystore_prefs",
            masterKey,
            EncryptedSharedPreferences.PrefKeyEncryptionScheme.AES256_SIV,
            EncryptedSharedPreferences.PrefValueEncryptionScheme.AES256_GCM
        )
    }

    var accessToken: String?
        get() = prefs.getString("jwt", null)
        set(v) = prefs.edit().putString("jwt", v).apply()

    var userRole: String
        get() = prefs.getString("role", "patient") ?: "patient"
        set(v) = prefs.edit().putString("role", v).apply()

    var displayName: String
        get() = prefs.getString("display_name", "") ?: ""
        set(v) = prefs.edit().putString("display_name", v).apply()

    var bandMacAddress: String?
        get() = prefs.getString("band_mac", null)
        set(v) = prefs.edit().putString("band_mac", v).apply()

    // Confirmed active enrollment (band accepted + verified)
    var enrollmentId: String?
        get() = prefs.getString("enrollment_id", null)
        set(v) = prefs.edit().putString("enrollment_id", v).apply()

    var enrollmentEpoch: Int
        get() = prefs.getInt("enrollment_epoch", 0)
        set(v) = prefs.edit().putInt("enrollment_epoch", v).apply()

    var enrollmentSecretHex: String?
        get() = prefs.getString("enrollment_secret_hex", null)
        set(v) = prefs.edit().putString("enrollment_secret_hex", v).apply()

    // Pending enrollment persisted before band bind completes (resumable across app restarts)
    var pendingEnrollmentId: String?
        get() = prefs.getString("pending_enrollment_id", null)
        set(v) = prefs.edit().putString("pending_enrollment_id", v).apply()

    var pendingEnrollmentEpoch: Int
        get() = prefs.getInt("pending_enrollment_epoch", 0)
        set(v) = prefs.edit().putInt("pending_enrollment_epoch", v).apply()

    var pendingEnrollmentSecretHex: String?
        get() = prefs.getString("pending_enrollment_secret_hex", null)
        set(v) = prefs.edit().putString("pending_enrollment_secret_hex", v).apply()

    var pendingIsReplacement: Boolean
        get() = prefs.getBoolean("pending_is_replacement", false)
        set(v) = prefs.edit().putBoolean("pending_is_replacement", v).apply()

    var enrollmentStatus: String
        get() = prefs.getString("enrollment_status", "UNENROLLED") ?: "UNENROLLED"
        set(v) = prefs.edit().putString("enrollment_status", v).apply()

    fun promotePendingEnrollment() {
        val pid = pendingEnrollmentId ?: return
        val psec = pendingEnrollmentSecretHex ?: return
        val pep = pendingEnrollmentEpoch
        prefs.edit()
            .putString("enrollment_id", pid)
            .putInt("enrollment_epoch", pep)
            .putString("enrollment_secret_hex", psec)
            .remove("pending_enrollment_id")
            .remove("pending_enrollment_epoch")
            .remove("pending_enrollment_secret_hex")
            .remove("pending_is_replacement")
            .putString("enrollment_status", "BOUND_NEEDS_AUTH")
            .apply()
    }

    fun clearPendingEnrollment() {
        prefs.edit()
            .remove("pending_enrollment_id")
            .remove("pending_enrollment_epoch")
            .remove("pending_enrollment_secret_hex")
            .remove("pending_is_replacement")
            .apply()
    }

    var overnightStartMin: Int
        get() = prefs.getInt("ov_start", 22 * 60)
        set(v) = prefs.edit().putInt("ov_start", v).apply()

    var overnightEndMin: Int
        get() = prefs.getInt("ov_end", 7 * 60)
        set(v) = prefs.edit().putInt("ov_end", v).apply()

    var locationSharingEnabled: Boolean
        get() = prefs.getBoolean("loc_sharing", true)
        set(v) = prefs.edit().putBoolean("loc_sharing", v).apply()

    fun clearSession() {
        prefs.edit().remove("jwt").apply()
    }
}
