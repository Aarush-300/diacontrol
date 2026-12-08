package com.diacontrol.wearable.ble

import com.diacontrol.wearable.protocol.ProtocolV1
import javax.crypto.Mac
import javax.crypto.spec.SecretKeySpec

enum class EnrollmentUiState {
    UNENROLLED,
    PENDING_BAND_BIND,
    BOUND_NEEDS_AUTH,
    AUTHENTICATED,
    REJECTED_ALREADY_ENROLLED,
    REJECTED_PHYSICAL_CONFIRM_REQUIRED,
    REJECTED_AUTH_FAILED,
    REJECTED_NOT_ENROLLED,
    REJECTED_EPOCH_MISMATCH,
    INCOMPATIBLE_VERSION,
    INCOMPATIBLE_MTU
}

data class EnrollmentSnapshot(
    val confirmedEpoch: Int,
    val confirmedSecretHex: String?,
    val pendingEpoch: Int,
    val pendingSecretHex: String?,
    val pendingIsReplacement: Boolean
)

sealed class ProvisioningNextAction {
    data class SendBind(val op: Int, val epoch: Int, val secretHex: String) : ProvisioningNextAction()
    data class SendAuth(val epoch: Int, val secretHex: String, val nonce: ByteArray) : ProvisioningNextAction()
    object PromotePendingAndAuth : ProvisioningNextAction()
    object SyncTimeAndSubscribe : ProvisioningNextAction()
    data class SurfaceFailure(val state: EnrollmentUiState, val message: String) : ProvisioningNextAction()
}

object EnrollmentCoordinator {
    fun computeHmacSha256(secretHex: String, nonce16: ByteArray): ByteArray {
        val secretBytes = secretHex.chunked(2).map { it.toInt(16).toByte() }.toByteArray()
        val mac = Mac.getInstance("HmacSHA256")
        mac.init(SecretKeySpec(secretBytes, "HmacSHA256"))
        return mac.doFinal(nonce16.copyOfRange(0, 16))
    }

    fun decideOnChallengeNonce(snapshot: EnrollmentSnapshot, nonce: ByteArray): ProvisioningNextAction {
        if (snapshot.pendingSecretHex != null && snapshot.pendingEpoch > 0) {
            val op = if (snapshot.pendingIsReplacement) {
                ProtocolV1.ProvisioningOp.REPLACE_ENROLLMENT
            } else {
                ProtocolV1.ProvisioningOp.BIND_FIRST
            }
            return ProvisioningNextAction.SendBind(op, snapshot.pendingEpoch, snapshot.pendingSecretHex)
        }
        if (snapshot.confirmedSecretHex != null && snapshot.confirmedEpoch > 0) {
            return ProvisioningNextAction.SendAuth(snapshot.confirmedEpoch, snapshot.confirmedSecretHex, nonce)
        }
        return ProvisioningNextAction.SurfaceFailure(EnrollmentUiState.UNENROLLED, "No enrollment secret stored")
    }

    fun decideOnProvisioningResult(
        packet: ProtocolV1.ProvisioningResultPacket,
        snapshot: EnrollmentSnapshot
    ): ProvisioningNextAction {
        if (packet.protocolVersion != ProtocolV1.PROTOCOL_VERSION) {
            return ProvisioningNextAction.SurfaceFailure(
                EnrollmentUiState.INCOMPATIBLE_VERSION,
                "Band protocol v${packet.protocolVersion} unsupported"
            )
        }
        return when (packet.forOp) {
            ProtocolV1.ProvisioningOp.BIND_FIRST, ProtocolV1.ProvisioningOp.REPLACE_ENROLLMENT -> {
                when (packet.resultCode) {
                    ProtocolV1.ProvisioningResult.OK -> ProvisioningNextAction.PromotePendingAndAuth
                    ProtocolV1.ProvisioningResult.ERR_ALREADY_ENROLLED -> {
                        // Interrupted setup recovery: if band already holds pending epoch, attempt fresh auth
                        if (snapshot.pendingSecretHex != null && packet.enrollmentEpoch.toInt() == snapshot.pendingEpoch) {
                            ProvisioningNextAction.PromotePendingAndAuth
                        } else {
                            ProvisioningNextAction.SurfaceFailure(
                                EnrollmentUiState.REJECTED_ALREADY_ENROLLED,
                                "Band already enrolled (epoch ${packet.enrollmentEpoch}). Hold band button 5s and use Replace."
                            )
                        }
                    }
                    ProtocolV1.ProvisioningResult.ERR_PHYSICAL_CONFIRM_REQUIRED -> {
                        ProvisioningNextAction.SurfaceFailure(
                            EnrollmentUiState.REJECTED_PHYSICAL_CONFIRM_REQUIRED,
                            "Hold cancel button on wristband for 5s before replacing enrollment."
                        )
                    }
                    ProtocolV1.ProvisioningResult.ERR_UNSUPPORTED_VERSION -> {
                        ProvisioningNextAction.SurfaceFailure(
                            EnrollmentUiState.INCOMPATIBLE_VERSION,
                            "Band rejected provisioning version."
                        )
                    }
                    else -> {
                        ProvisioningNextAction.SurfaceFailure(
                            EnrollmentUiState.REJECTED_AUTH_FAILED,
                            "Bind failed with code ${packet.resultCode}"
                        )
                    }
                }
            }
            ProtocolV1.ProvisioningOp.AUTH_SESSION -> {
                when (packet.resultCode) {
                    ProtocolV1.ProvisioningResult.OK -> ProvisioningNextAction.SyncTimeAndSubscribe
                    ProtocolV1.ProvisioningResult.ERR_NOT_ENROLLED -> {
                        ProvisioningNextAction.SurfaceFailure(EnrollmentUiState.REJECTED_NOT_ENROLLED, "Band is not enrolled.")
                    }
                    ProtocolV1.ProvisioningResult.ERR_EPOCH_MISMATCH -> {
                        ProvisioningNextAction.SurfaceFailure(
                            EnrollmentUiState.REJECTED_EPOCH_MISMATCH,
                            "Epoch mismatch (band epoch ${packet.enrollmentEpoch})."
                        )
                    }
                    else -> {
                        ProvisioningNextAction.SurfaceFailure(
                            EnrollmentUiState.REJECTED_AUTH_FAILED,
                            "Band rejected challenge-response authentication."
                        )
                    }
                }
            }
            ProtocolV1.ProvisioningOp.SYNC_TIME_SCHEDULE -> {
                if (packet.resultCode == ProtocolV1.ProvisioningResult.OK) {
                    ProvisioningNextAction.SyncTimeAndSubscribe
                } else {
                    ProvisioningNextAction.SurfaceFailure(
                        EnrollmentUiState.REJECTED_AUTH_FAILED,
                        "Time sync rejected (${packet.resultCode})"
                    )
                }
            }
            else -> ProvisioningNextAction.SurfaceFailure(
                EnrollmentUiState.INCOMPATIBLE_VERSION,
                "Unknown provisioning op ${packet.forOp}"
            )
        }
    }
}
