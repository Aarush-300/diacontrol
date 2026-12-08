package com.diacontrol.wearable

import com.diacontrol.wearable.ble.EnrollmentCoordinator
import com.diacontrol.wearable.ble.EnrollmentSnapshot
import com.diacontrol.wearable.ble.EnrollmentUiState
import com.diacontrol.wearable.ble.ProvisioningNextAction
import com.diacontrol.wearable.protocol.ProtocolV1
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class EnrollmentStateMachineTest {
    private val secretHex = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
    private val nonce = ByteArray(16) { 0x42 }

    @Test
    fun firstBindRequiresBandConfirmThenFreshChallengeResponse() {
        val pendingSnap = EnrollmentSnapshot(0, null, 1, secretHex, pendingIsReplacement = false)
        val firstAction = EnrollmentCoordinator.decideOnChallengeNonce(pendingSnap, nonce)
        assertTrue(firstAction is ProvisioningNextAction.SendBind)
        assertEquals(ProtocolV1.ProvisioningOp.BIND_FIRST, (firstAction as ProvisioningNextAction.SendBind).op)

        val bindOk = ProtocolV1.ProvisioningResultPacket(
            ProtocolV1.PROTOCOL_VERSION,
            ProtocolV1.ProvisioningOp.RESULT_NOTIFY,
            ProtocolV1.ProvisioningOp.BIND_FIRST,
            ProtocolV1.ProvisioningResult.OK,
            1L,
            ByteArray(16) { 0x11 }
        )
        val next = EnrollmentCoordinator.decideOnProvisioningResult(bindOk, pendingSnap)
        assertTrue(next is ProvisioningNextAction.PromotePendingAndAuth)

        val authOk = ProtocolV1.ProvisioningResultPacket(
            ProtocolV1.PROTOCOL_VERSION,
            ProtocolV1.ProvisioningOp.RESULT_NOTIFY,
            ProtocolV1.ProvisioningOp.AUTH_SESSION,
            ProtocolV1.ProvisioningResult.OK,
            1L,
            nonce
        )
        val afterAuth = EnrollmentCoordinator.decideOnProvisioningResult(authOk, pendingSnap)
        assertTrue(afterAuth is ProvisioningNextAction.SyncTimeAndSubscribe)
    }

    @Test
    fun interruptedBindRecoversWithAuthWhenBandHasPendingEpoch() {
        val pendingSnap = EnrollmentSnapshot(0, null, 2, secretHex, pendingIsReplacement = false)
        val alreadyEnrolledSameEpoch = ProtocolV1.ProvisioningResultPacket(
            ProtocolV1.PROTOCOL_VERSION,
            ProtocolV1.ProvisioningOp.RESULT_NOTIFY,
            ProtocolV1.ProvisioningOp.BIND_FIRST,
            ProtocolV1.ProvisioningResult.ERR_ALREADY_ENROLLED,
            2L,
            nonce
        )
        val action = EnrollmentCoordinator.decideOnProvisioningResult(alreadyEnrolledSameEpoch, pendingSnap)
        assertTrue(action is ProvisioningNextAction.PromotePendingAndAuth)
    }

    @Test
    fun replacementWithoutPhysicalConfirmIsRejectedAndNeverAuthenticated() {
        val replaceSnap = EnrollmentSnapshot(1, secretHex, 2, secretHex, pendingIsReplacement = true)
        val rejected = ProtocolV1.ProvisioningResultPacket(
            ProtocolV1.PROTOCOL_VERSION,
            ProtocolV1.ProvisioningOp.RESULT_NOTIFY,
            ProtocolV1.ProvisioningOp.REPLACE_ENROLLMENT,
            ProtocolV1.ProvisioningResult.ERR_PHYSICAL_CONFIRM_REQUIRED,
            1L,
            nonce
        )
        val action = EnrollmentCoordinator.decideOnProvisioningResult(rejected, replaceSnap)
        assertTrue(action is ProvisioningNextAction.SurfaceFailure)
        assertEquals(
            EnrollmentUiState.REJECTED_PHYSICAL_CONFIRM_REQUIRED,
            (action as ProvisioningNextAction.SurfaceFailure).state
        )
    }

    @Test
    fun wrongCredentialsAndMixedVersionSurfaceExplicitErrors() {
        val snap = EnrollmentSnapshot(1, secretHex, 0, null, pendingIsReplacement = false)
        val authFail = ProtocolV1.ProvisioningResultPacket(
            ProtocolV1.PROTOCOL_VERSION,
            ProtocolV1.ProvisioningOp.RESULT_NOTIFY,
            ProtocolV1.ProvisioningOp.AUTH_SESSION,
            ProtocolV1.ProvisioningResult.ERR_AUTH_FAILED,
            1L,
            nonce
        )
        val f1 = EnrollmentCoordinator.decideOnProvisioningResult(authFail, snap) as ProvisioningNextAction.SurfaceFailure
        assertEquals(EnrollmentUiState.REJECTED_AUTH_FAILED, f1.state)

        val badVer = ProtocolV1.ProvisioningResultPacket(
            99,
            ProtocolV1.ProvisioningOp.RESULT_NOTIFY,
            ProtocolV1.ProvisioningOp.AUTH_SESSION,
            ProtocolV1.ProvisioningResult.OK,
            1L,
            nonce
        )
        val f2 = EnrollmentCoordinator.decideOnProvisioningResult(badVer, snap) as ProvisioningNextAction.SurfaceFailure
        assertEquals(EnrollmentUiState.INCOMPATIBLE_VERSION, f2.state)
    }
}
