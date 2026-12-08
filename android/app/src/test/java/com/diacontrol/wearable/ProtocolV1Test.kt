package com.diacontrol.wearable

import com.diacontrol.wearable.protocol.ProtocolV1
import org.junit.Assert.assertEquals
import org.junit.Test
import java.nio.ByteBuffer
import java.nio.ByteOrder

class ProtocolV1Test {
    @Test
    fun parsesExact20ByteIncidentPacket() {
        val buf = ByteBuffer.allocate(20).order(ByteOrder.LITTLE_ENDIAN)
        buf.put(ProtocolV1.PROTOCOL_VERSION.toByte()) // protocol version
        buf.put(ProtocolV1.PacketType.INCIDENT_V1.toByte())
        buf.putLong(42L)
        buf.putInt(1700001234)
        buf.put((ProtocolV1.ConditionFlags.SEIZURE_RISK or ProtocolV1.ConditionFlags.NOCTURNAL_HYPO_RISK).toByte())
        buf.put(ProtocolV1.ClockDelayFlags.CLOCK_TRUSTED.toByte())
        buf.putShort(1.toShort())
        buf.putShort(0.toShort())

        val pkt = ProtocolV1.parseIncidentV1(buf.array())
        assertEquals(ProtocolV1.PROTOCOL_VERSION, pkt.protocolVersion)
        assertEquals(42L, pkt.incidentSeq)
        assertEquals(1700001234L, pkt.onsetUnixSec)
        assertEquals(3, pkt.conditionFlags)
        assertEquals(1, pkt.modelSetRevision)
    }

    @Test
    fun encodesExact16ByteReceipt() {
        val bytes = ProtocolV1.encodeReceiptV1(42L, ProtocolV1.ReceiptStatus.PERSISTED_NEW, 0, 1700001265L)
        assertEquals(16, bytes.size)
        assertEquals(ProtocolV1.PROTOCOL_VERSION, bytes[0].toInt() and 0xFF)
        assertEquals(ProtocolV1.PacketType.APP_RECEIPT_V1, bytes[1].toInt() and 0xFF)
    }

    @Test
    fun parsesProvisioningResultAndEncodesBind() {
        val bindBytes = ProtocolV1.encodeBindOrReplace(ProtocolV1.ProvisioningOp.BIND_FIRST, 3L, ByteArray(32) { 7 })
        assertEquals(38, bindBytes.size)
        assertEquals(ProtocolV1.ProvisioningOp.BIND_FIRST, bindBytes[1].toInt() and 0xFF)

        val resBuf = ByteBuffer.allocate(24).order(ByteOrder.LITTLE_ENDIAN)
        resBuf.put(ProtocolV1.PROTOCOL_VERSION.toByte())
        resBuf.put(ProtocolV1.ProvisioningOp.RESULT_NOTIFY.toByte())
        resBuf.put(ProtocolV1.ProvisioningOp.BIND_FIRST.toByte())
        resBuf.put(ProtocolV1.ProvisioningResult.OK.toByte())
        resBuf.putInt(3)
        resBuf.put(ByteArray(16) { 9 })
        val res = ProtocolV1.parseProvisioningResult(resBuf.array())
        assertEquals(ProtocolV1.ProvisioningOp.BIND_FIRST, res.forOp)
        assertEquals(ProtocolV1.ProvisioningResult.OK, res.resultCode)
        assertEquals(3L, res.enrollmentEpoch)
    }
}
