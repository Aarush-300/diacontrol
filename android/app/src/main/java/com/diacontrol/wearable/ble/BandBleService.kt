package com.diacontrol.wearable.ble

import android.annotation.SuppressLint
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Service
import android.bluetooth.BluetoothAdapter
import android.bluetooth.BluetoothGatt
import android.bluetooth.BluetoothGattCallback
import android.bluetooth.BluetoothGattCharacteristic
import android.bluetooth.BluetoothGattDescriptor
import android.bluetooth.BluetoothManager
import android.bluetooth.BluetoothProfile
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import androidx.core.app.NotificationCompat
import com.diacontrol.wearable.data.ApiClient
import com.diacontrol.wearable.data.BandStatusEntity
import com.diacontrol.wearable.data.DiaControlDatabase
import com.diacontrol.wearable.data.IncidentEntity
import com.diacontrol.wearable.data.SecurePrefs
import com.diacontrol.wearable.location.LocationEnricher
import com.diacontrol.wearable.protocol.ProtocolV1
import com.diacontrol.wearable.work.IncidentUploadWorker
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.TimeZone
import java.util.UUID

class BandBleService : Service() {
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    private lateinit var prefs: SecurePrefs
    private lateinit var db: DiaControlDatabase
    private lateinit var locEnricher: LocationEnricher
    private var gatt: BluetoothGatt? = null
    private var authenticated = false
    private var timeSynced = false
    private var negotiatedPayloadCap = 20

    private val cccdUuid = UUID.fromString("00002902-0000-1000-8000-00805f9b34fb")

    // Serialized GATT operation queue so Android 10-15 callbacks never overlap
    private sealed class GattOp {
        data class RequestMtu(val mtu: Int) : GattOp()
        data class ReadChar(val ch: BluetoothGattCharacteristic) : GattOp()
        data class WriteChar(val ch: BluetoothGattCharacteristic, val data: ByteArray, val tag: String) : GattOp()
        data class EnableNotifyOrIndicate(val ch: BluetoothGattCharacteristic, val isIndication: Boolean) : GattOp()
    }

    private val opQueue = ArrayDeque<GattOp>()
    private var inFlightOp: GattOp? = null
    private val queueLock = Any()

    override fun onCreate() {
        super.onCreate()
        prefs = SecurePrefs(this)
        db = DiaControlDatabase.get(this)
        locEnricher = LocationEnricher(this)
        createNotificationChannels()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val notif = buildForegroundNotification("Monitoring paired wristband over BLE")
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            startForeground(
                1001,
                notif,
                ServiceInfo.FOREGROUND_SERVICE_TYPE_CONNECTED_DEVICE or ServiceInfo.FOREGROUND_SERVICE_TYPE_LOCATION
            )
        } else {
            startForeground(1001, notif)
        }
        connectIfConfigured()
        return START_STICKY
    }

    override fun onDestroy() {
        gatt?.close()
        scope.cancel()
        super.onDestroy()
    }

    override fun onBind(intent: Intent?): IBinder? = null

    @SuppressLint("MissingPermission")
    private fun connectIfConfigured() {
        val mac = prefs.bandMacAddress ?: return
        val mgr = getSystemService(BLUETOOTH_SERVICE) as BluetoothManager
        val adapter: BluetoothAdapter = mgr.adapter ?: return
        if (!adapter.isEnabled) return
        val device = adapter.getRemoteDevice(mac)
        synchronized(queueLock) {
            opQueue.clear()
            inFlightOp = null
        }
        gatt?.close()
        gatt = device.connectGatt(this, true, gattCallback)
    }

    private fun enqueueOp(g: BluetoothGatt, op: GattOp) {
        synchronized(queueLock) {
            opQueue.addLast(op)
            if (inFlightOp == null) {
                drainNextOpLocked(g)
            }
        }
    }

    private fun completeOpAndDrain(g: BluetoothGatt) {
        synchronized(queueLock) {
            inFlightOp = null
            drainNextOpLocked(g)
        }
    }

    @SuppressLint("MissingPermission")
    private fun drainNextOpLocked(g: BluetoothGatt) {
        val next = opQueue.removeFirstOrNull() ?: return
        inFlightOp = next
        val started = when (next) {
            is GattOp.RequestMtu -> g.requestMtu(next.mtu)
            is GattOp.ReadChar -> g.readCharacteristic(next.ch)
            is GattOp.WriteChar -> writeCompat(g, next.ch, next.data)
            is GattOp.EnableNotifyOrIndicate -> enableIndicateOrNotify(g, next.ch, next.isIndication)
        }
        if (!started) {
            inFlightOp = null
            drainNextOpLocked(g)
        }
    }

    private fun currentSnapshot(): EnrollmentSnapshot = EnrollmentSnapshot(
        confirmedEpoch = prefs.enrollmentEpoch,
        confirmedSecretHex = prefs.enrollmentSecretHex,
        pendingEpoch = prefs.pendingEnrollmentEpoch,
        pendingSecretHex = prefs.pendingEnrollmentSecretHex,
        pendingIsReplacement = prefs.pendingIsReplacement
    )

    private val gattCallback = object : BluetoothGattCallback() {
        @SuppressLint("MissingPermission")
        override fun onConnectionStateChange(g: BluetoothGatt, status: Int, newState: Int) {
            if (newState == BluetoothProfile.STATE_CONNECTED) {
                authenticated = false
                timeSynced = false
                negotiatedPayloadCap = 20
                enqueueOp(g, GattOp.RequestMtu(64))
            } else if (newState == BluetoothProfile.STATE_DISCONNECTED) {
                authenticated = false
                timeSynced = false
                synchronized(queueLock) {
                    opQueue.clear()
                    inFlightOp = null
                }
                publishBandStatus(connected = false, capBytes = null)
            }
        }

        @SuppressLint("MissingPermission")
        override fun onMtuChanged(g: BluetoothGatt, mtu: Int, status: Int) {
            negotiatedPayloadCap = if (status == BluetoothGatt.GATT_SUCCESS) (mtu - 3) else 20
            if (negotiatedPayloadCap < ProtocolV1.BIND_PAYLOAD_BYTES) {
                prefs.enrollmentStatus = EnrollmentUiState.INCOMPATIBLE_MTU.name
                publishBandStatus(connected = true, capBytes = null)
                completeOpAndDrain(g)
                return
            }
            completeOpAndDrain(g)
            g.discoverServices()
        }

        @SuppressLint("MissingPermission")
        override fun onServicesDiscovered(g: BluetoothGatt, status: Int) {
            if (status != BluetoothGatt.GATT_SUCCESS) return
            val svc = g.getService(ProtocolV1.SERVICE_UUID) ?: return
            val provChar = svc.getCharacteristic(ProtocolV1.CHAR_PROVISIONING_UUID) ?: return
            // Enable provisioning result notifications FIRST, then read challenge nonce
            enqueueOp(g, GattOp.EnableNotifyOrIndicate(provChar, isIndication = false))
            enqueueOp(g, GattOp.ReadChar(provChar))
        }

        override fun onDescriptorWrite(g: BluetoothGatt, descriptor: BluetoothGattDescriptor, status: Int) {
            completeOpAndDrain(g)
        }

        override fun onCharacteristicRead(g: BluetoothGatt, characteristic: BluetoothGattCharacteristic, value: ByteArray, status: Int) {
            if (status == BluetoothGatt.GATT_SUCCESS) {
                when (characteristic.uuid) {
                    ProtocolV1.CHAR_PROVISIONING_UUID -> {
                        if (value.size >= 16) {
                            when (val next = EnrollmentCoordinator.decideOnChallengeNonce(currentSnapshot(), value)) {
                                is ProvisioningNextAction.SendBind -> {
                                    val bytes = ProtocolV1.encodeBindOrReplace(
                                        next.op,
                                        next.epoch.toLong(),
                                        next.secretHex.chunked(2).map { it.toInt(16).toByte() }.toByteArray()
                                    )
                                    enqueueOp(g, GattOp.WriteChar(characteristic, bytes, "bind"))
                                }
                                is ProvisioningNextAction.SendAuth -> {
                                    val hmac = EnrollmentCoordinator.computeHmacSha256(next.secretHex, next.nonce)
                                    val bytes = ProtocolV1.encodeAuthSession(next.epoch.toLong(), hmac)
                                    enqueueOp(g, GattOp.WriteChar(characteristic, bytes, "auth"))
                                }
                                is ProvisioningNextAction.SurfaceFailure -> {
                                    prefs.enrollmentStatus = next.state.name
                                    publishBandStatus(connected = true, capBytes = null)
                                }
                                else -> Unit
                            }
                        }
                    }
                    ProtocolV1.CHAR_CAPABILITIES_UUID -> {
                        parseCapabilities(value)
                    }
                }
            }
            completeOpAndDrain(g)
        }

        override fun onCharacteristicWrite(g: BluetoothGatt, characteristic: BluetoothGattCharacteristic, status: Int) {
            // Do NOT assume authentication on GATT write ack alone — wait for RESULT_NOTIFY!
            if (status != BluetoothGatt.GATT_SUCCESS && characteristic.uuid == ProtocolV1.CHAR_PROVISIONING_UUID) {
                authenticated = false
                prefs.enrollmentStatus = EnrollmentUiState.REJECTED_AUTH_FAILED.name
                publishBandStatus(connected = true, capBytes = null)
            }
            completeOpAndDrain(g)
        }

        override fun onCharacteristicChanged(g: BluetoothGatt, characteristic: BluetoothGattCharacteristic, value: ByteArray) {
            when (characteristic.uuid) {
                ProtocolV1.CHAR_PROVISIONING_UUID -> handleProvisioningResult(g, characteristic, value)
                ProtocolV1.CHAR_INCIDENT_UUID -> handleIncomingIncidentPacket(g, value)
                ProtocolV1.CHAR_CAPABILITIES_UUID -> parseCapabilities(value)
            }
        }
    }

    private fun handleProvisioningResult(g: BluetoothGatt, provChar: BluetoothGattCharacteristic, value: ByteArray) {
        val pkt = runCatching { ProtocolV1.parseProvisioningResult(value) }.getOrNull() ?: run {
            prefs.enrollmentStatus = EnrollmentUiState.INCOMPATIBLE_VERSION.name
            publishBandStatus(connected = true, capBytes = null)
            return
        }
        when (val action = EnrollmentCoordinator.decideOnProvisioningResult(pkt, currentSnapshot())) {
            is ProvisioningNextAction.PromotePendingAndAuth -> {
                prefs.promotePendingEnrollment()
                val secretHex = prefs.enrollmentSecretHex ?: return
                val hmac = EnrollmentCoordinator.computeHmacSha256(secretHex, pkt.freshChallengeNonce)
                val authBytes = ProtocolV1.encodeAuthSession(prefs.enrollmentEpoch.toLong(), hmac)
                enqueueOp(g, GattOp.WriteChar(provChar, authBytes, "auth_after_bind"))
            }
            is ProvisioningNextAction.SyncTimeAndSubscribe -> {
                if (!authenticated) {
                    authenticated = true
                    prefs.enrollmentStatus = EnrollmentUiState.AUTHENTICATED.name
                    syncTimeAndOvernight(g, provChar)
                } else if (!timeSynced) {
                    timeSynced = true
                    val svc = g.getService(ProtocolV1.SERVICE_UUID) ?: return
                    svc.getCharacteristic(ProtocolV1.CHAR_INCIDENT_UUID)?.let {
                        enqueueOp(g, GattOp.EnableNotifyOrIndicate(it, isIndication = true))
                    }
                    svc.getCharacteristic(ProtocolV1.CHAR_CAPABILITIES_UUID)?.let {
                        enqueueOp(g, GattOp.EnableNotifyOrIndicate(it, isIndication = false))
                        enqueueOp(g, GattOp.ReadChar(it))
                    }
                }
            }
            is ProvisioningNextAction.SurfaceFailure -> {
                authenticated = false
                prefs.enrollmentStatus = action.state.name
                publishBandStatus(connected = true, capBytes = null)
            }
            else -> Unit
        }
    }

    private fun syncTimeAndOvernight(g: BluetoothGatt, provChar: BluetoothGattCharacteristic) {
        val nowSec = System.currentTimeMillis() / 1000L
        val tzMin = (TimeZone.getDefault().getOffset(System.currentTimeMillis()) / 60_000).toShort()
        val buf = ByteBuffer.allocate(16).order(ByteOrder.LITTLE_ENDIAN)
        buf.put(ProtocolV1.PROTOCOL_VERSION.toByte())
        buf.put(ProtocolV1.ProvisioningOp.SYNC_TIME_SCHEDULE.toByte())
        buf.putLong(nowSec)
        buf.putShort(tzMin)
        buf.putShort(prefs.overnightStartMin.toShort())
        buf.putShort(prefs.overnightEndMin.toShort())
        enqueueOp(g, GattOp.WriteChar(provChar, buf.array(), "time_sync"))
    }

    @SuppressLint("MissingPermission")
    private fun enableIndicateOrNotify(g: BluetoothGatt, ch: BluetoothGattCharacteristic, isIndication: Boolean): Boolean {
        g.setCharacteristicNotification(ch, true)
        val desc = ch.getDescriptor(cccdUuid) ?: return false
        val valBytes = if (isIndication) BluetoothGattDescriptor.ENABLE_INDICATION_VALUE else BluetoothGattDescriptor.ENABLE_NOTIFICATION_VALUE
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            g.writeDescriptor(desc, valBytes) == BluetoothGatt.GATT_SUCCESS
        } else {
            @Suppress("DEPRECATION")
            desc.value = valBytes
            @Suppress("DEPRECATION")
            g.writeDescriptor(desc)
        }
    }

    @SuppressLint("MissingPermission")
    private fun writeCompat(g: BluetoothGatt, ch: BluetoothGattCharacteristic, bytes: ByteArray): Boolean {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            g.writeCharacteristic(ch, bytes, BluetoothGattCharacteristic.WRITE_TYPE_DEFAULT) == BluetoothGatt.GATT_SUCCESS
        } else {
            @Suppress("DEPRECATION")
            ch.value = bytes
            @Suppress("DEPRECATION")
            ch.writeType = BluetoothGattCharacteristic.WRITE_TYPE_DEFAULT
            @Suppress("DEPRECATION")
            g.writeCharacteristic(ch)
        }
    }

    private fun handleIncomingIncidentPacket(g: BluetoothGatt, bytes: ByteArray) {
        if (bytes.size < 2) return
        val version = bytes[0].toInt() and 0xFF
        val packetType = bytes[1].toInt() and 0xFF
        if (version != ProtocolV1.PROTOCOL_VERSION) {
            prefs.enrollmentStatus = EnrollmentUiState.INCOMPATIBLE_VERSION.name
            return
        }
        if (packetType != ProtocolV1.PacketType.INCIDENT_V1 || bytes.size != 20) {
            return
        }

        val pkt = ProtocolV1.parseIncidentV1(bytes)
        val enrollmentId = prefs.enrollmentId ?: return
        val rxSec = System.currentTimeMillis() / 1000L

        scope.launch {
            val dao = db.incidentDao()
            val existing = dao.findByKey(enrollmentId, pkt.incidentSeq)
            val isDup = existing != null
            val localId = existing?.localId ?: UUID.randomUUID().toString()

            if (!isDup) {
                val entity = IncidentEntity(
                    localId = localId,
                    enrollmentId = enrollmentId,
                    incidentSeq = pkt.incidentSeq,
                    episodeId = null,
                    conditionFlags = pkt.conditionFlags,
                    clockDelayFlags = pkt.clockDelayFlags,
                    modelSetRevision = pkt.modelSetRevision,
                    onsetUnixSec = pkt.onsetUnixSec,
                    phoneRxUnixSec = rxSec,
                    outboxState = "PHONE_PERSISTED",
                    serverIncidentId = null,
                    lat = null,
                    lon = null,
                    locationAccuracyM = null,
                    locationSource = null,
                    locationCapturedUnixSec = null,
                    locationStatus = "PENDING_FIX",
                    locationSyncPending = false,
                    lastError = null
                )
                dao.insertIfAbsent(entity)
                showPatientLocalNotification(pkt.incidentSeq)
            }

            // Write BLE application receipt ONLY AFTER durable Room commit
            val receiptStatus = if (isDup) ProtocolV1.ReceiptStatus.PERSISTED_DUPLICATE else ProtocolV1.ReceiptStatus.PERSISTED_NEW
            val receiptBytes = ProtocolV1.encodeReceiptV1(pkt.incidentSeq, receiptStatus, 0, rxSec)
            val svc = g.getService(ProtocolV1.SERVICE_UUID)
            val recChar = svc?.getCharacteristic(ProtocolV1.CHAR_RECEIPT_UUID)
            if (recChar != null) {
                enqueueOp(g, GattOp.WriteChar(recChar, receiptBytes, "app_receipt"))
            }

            if (!isDup) {
                launch {
                    val loc = locEnricher.captureBoundedFix(prefs.locationSharingEnabled, 8_000L)
                    val current = dao.findByKey(enrollmentId, pkt.incidentSeq)
                    val needsPatch = current?.serverIncidentId != null && loc.lat != null
                    dao.updateLocation(
                        localId = localId,
                        lat = loc.lat,
                        lon = loc.lon,
                        acc = loc.accuracyM,
                        src = loc.source,
                        capSec = loc.capturedUnixSec,
                        status = loc.status,
                        pending = needsPatch
                    )
                    IncidentUploadWorker.enqueueImmediate(applicationContext)
                }

                val token = prefs.accessToken
                val fresh = dao.findByKey(enrollmentId, pkt.incidentSeq)
                if (!token.isNullOrBlank() && fresh != null) {
                    val res = ApiClient().uploadIncident(token, fresh)
                    if (res.ok && res.json != null) {
                        dao.updateUploadResult(localId, "SERVER_ACCEPTED", res.json.optString("server_incident_id"), null)
                    } else {
                        dao.updateUploadResult(localId, "WAITING_NETWORK", null, res.error)
                        IncidentUploadWorker.enqueueImmediate(applicationContext)
                    }
                } else {
                    IncidentUploadWorker.enqueueImmediate(applicationContext)
                }
            }
        }
    }

    private fun parseCapabilities(bytes: ByteArray) {
        publishBandStatus(connected = true, capBytes = bytes)
    }

    private fun publishBandStatus(connected: Boolean, capBytes: ByteArray?) {
        val nowSec = System.currentTimeMillis() / 1000L
        val cap = if (capBytes != null && capBytes.size >= 14) (capBytes[1].toInt() and 0xFF) else 0
        val qf = if (capBytes != null && capBytes.size >= 14) (capBytes[2].toInt() and 0xFF) else 0
        val bat = if (capBytes != null && capBytes.size >= 14) (capBytes[3].toInt() and 0xFF) else 255
        val pending = if (capBytes != null && capBytes.size >= 14) (capBytes[4].toInt() and 0xFF) else 0
        val qdeg = if (capBytes != null && capBytes.size >= 14) ((capBytes[6].toInt() and 0xFF) != 0) else false

        scope.launch {
            db.incidentDao().upsertBandStatus(
                BandStatusEntity(
                    bleConnected = connected,
                    authenticated = authenticated,
                    enrollmentStatus = prefs.enrollmentStatus,
                    negotiatedMtuPayload = negotiatedPayloadCap,
                    imuReady = (cap and ProtocolV1.CapabilityFlags.IMU_READY) != 0,
                    ppgReady = (cap and ProtocolV1.CapabilityFlags.PPG_READY) != 0,
                    batteryPercent = bat,
                    qualityFlags = qf,
                    pendingOnBand = pending,
                    queueDegraded = qdeg,
                    seizureEnabled = (cap and ProtocolV1.CapabilityFlags.SEIZURE_MODEL_ENABLED) != 0,
                    hypoEnabled = (cap and ProtocolV1.CapabilityFlags.HYPO_MODEL_ENABLED) != 0,
                    autonomousEscalationEnabled = (cap and ProtocolV1.CapabilityFlags.AUTONOMOUS_ESCALATION_ENABLED) != 0,
                    lastSuccessfulSyncUnixSec = if (connected && authenticated) nowSec else 0L
                )
            )
        }
    }

    private fun createNotificationChannels() {
        val mgr = getSystemService(NOTIFICATION_SERVICE) as NotificationManager
        mgr.createNotificationChannel(
            NotificationChannel("band_relay", "Wristband Relay", NotificationManager.IMPORTANCE_LOW)
        )
        mgr.createNotificationChannel(
            NotificationChannel("band_alerts", "Wristband Incidents", NotificationManager.IMPORTANCE_HIGH)
        )
    }

    private fun buildForegroundNotification(text: String): Notification =
        NotificationCompat.Builder(this, "band_relay")
            .setContentTitle("DiaControl Band Relay Active")
            .setContentText(text)
            .setSmallIcon(android.R.drawable.stat_sys_data_bluetooth)
            .setOngoing(true)
            .build()

    private fun showPatientLocalNotification(seq: Long) {
        val mgr = getSystemService(NOTIFICATION_SERVICE) as NotificationManager
        val n = NotificationCompat.Builder(this, "band_alerts")
            .setContentTitle("Wristband Incident Escalated (#$seq)")
            .setContentText("30-second window expired. Relaying to backend outbox.")
            .setSmallIcon(android.R.drawable.ic_dialog_alert)
            .setPriority(NotificationCompat.PRIORITY_HIGH)
            .build()
        mgr.notify(2000 + (seq % 1000).toInt(), n)
    }
}
