package com.diacontrol.wearable.location

import android.Manifest
import android.annotation.SuppressLint
import android.content.Context
import android.content.pm.PackageManager
import android.location.Location
import androidx.core.content.ContextCompat
import com.google.android.gms.location.LocationServices
import com.google.android.gms.location.Priority
import com.google.android.gms.tasks.CancellationTokenSource
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withTimeoutOrNull
import kotlin.coroutines.resume

data class BoundedLocationResult(
    val lat: Double?,
    val lon: Double?,
    val accuracyM: Float?,
    val source: String?,
    val capturedUnixSec: Long?,
    val status: String // FIX_ATTACHED | LAST_KNOWN_STALE | PERMISSION_DENIED | SHARING_DISABLED | UNAVAILABLE
)

class LocationEnricher(private val context: Context) {
    private val fusedClient = LocationServices.getFusedLocationProviderClient(context)

    fun hasLocationPermission(): Boolean {
        val fine = ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED
        val coarse = ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED
        return fine || coarse
    }

    /**
     * Bounded single-shot incident location acquisition (8 seconds max).
     * Never runs continuous background tracking. Falls back to age-labeled last-known fix or UNAVAILABLE.
     */
    @SuppressLint("MissingPermission")
    suspend fun captureBoundedFix(sharingEnabled: Boolean, timeoutMs: Long = 8_000L): BoundedLocationResult {
        if (!sharingEnabled) {
            return BoundedLocationResult(null, null, null, null, null, "SHARING_DISABLED")
        }
        if (!hasLocationPermission()) {
            return BoundedLocationResult(null, null, null, null, null, "PERMISSION_DENIED")
        }

        val cts = CancellationTokenSource()
        val current: Location? = withTimeoutOrNull(timeoutMs) {
            suspendCancellableCoroutine { cont ->
                fusedClient.getCurrentLocation(Priority.PRIORITY_HIGH_ACCURACY, cts.token)
                    .addOnSuccessListener { loc -> cont.resume(loc) }
                    .addOnFailureListener { cont.resume(null) }
                cont.invokeOnCancellation { cts.cancel() }
            }
        }
        if (current != null) {
            return BoundedLocationResult(
                lat = current.latitude,
                lon = current.longitude,
                accuracyM = current.accuracy,
                source = "fused_high_accuracy",
                capturedUnixSec = current.time / 1000L,
                status = "FIX_ATTACHED"
            )
        }

        // Fallback to last-known fix, explicitly labeled with capture age
        val lastKnown: Location? = withTimeoutOrNull(1_500L) {
            suspendCancellableCoroutine { cont ->
                fusedClient.lastLocation
                    .addOnSuccessListener { loc -> cont.resume(loc) }
                    .addOnFailureListener { cont.resume(null) }
            }
        }
        if (lastKnown != null) {
            return BoundedLocationResult(
                lat = lastKnown.latitude,
                lon = lastKnown.longitude,
                accuracyM = lastKnown.accuracy,
                source = "last_known_fallback",
                capturedUnixSec = lastKnown.time / 1000L,
                status = "LAST_KNOWN_LABELED_AGE"
            )
        }

        return BoundedLocationResult(null, null, null, null, null, "UNAVAILABLE")
    }
}
