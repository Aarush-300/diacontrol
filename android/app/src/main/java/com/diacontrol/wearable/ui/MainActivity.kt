package com.diacontrol.wearable.ui

import android.Manifest
import android.bluetooth.BluetoothManager
import android.content.Intent
import android.content.pm.PackageManager
import android.os.Build
import android.os.Bundle
import android.os.PowerManager
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.core.content.ContextCompat
import com.diacontrol.wearable.BuildConfig
import com.diacontrol.wearable.ble.BandBleService
import com.diacontrol.wearable.data.ApiClient
import com.diacontrol.wearable.data.DiaControlDatabase
import com.diacontrol.wearable.data.SecurePrefs
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val initialIncidentId = intent.getStringExtra("caregiver_incident_id")
        setContent {
            MaterialTheme {
                DiaControlApp(initialIncidentId)
            }
        }
    }
}

@Composable
fun DiaControlApp(initialCaregiverIncidentId: String?) {
    val ctx = LocalContext.current
    val prefs = remember { SecurePrefs(ctx) }
    val db = remember { DiaControlDatabase.get(ctx) }
    val api = remember { ApiClient() }
    val scope = rememberCoroutineScope()

    var token by remember { mutableStateOf(prefs.accessToken) }
    var role by remember { mutableStateOf(prefs.userRole) }
    var statusMsg by remember { mutableStateOf<String?>(null) }

    val requiredPerms = remember {
        buildList {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                add(Manifest.permission.BLUETOOTH_SCAN)
                add(Manifest.permission.BLUETOOTH_CONNECT)
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                add(Manifest.permission.POST_NOTIFICATIONS)
            }
            add(Manifest.permission.ACCESS_FINE_LOCATION)
        }.toTypedArray()
    }
    var missingPerms by remember {
        mutableStateOf(
            requiredPerms.filter {
                ContextCompat.checkSelfPermission(ctx, it) != PackageManager.PERMISSION_GRANTED
            }
        )
    }
    val permLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { grants ->
        missingPerms = grants.filterValues { !it }.keys.toList()
        if (missingPerms.isEmpty()) {
            ContextCompat.startForegroundService(ctx, Intent(ctx, BandBleService::class.java))
        }
    }

    Scaffold { pad ->
        Column(Modifier.padding(pad).padding(16.dp).fillMaxSize()) {
            Text("DiaControl Closed-Loop Band", style = MaterialTheme.typography.headlineSmall)
            if (!BuildConfig.AUTONOMOUS_ALERTS_ENABLED) {
                Card(colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.errorContainer)) {
                    Text(
                        "Safety notice: Autonomous medical alerts are DISABLED in this unvalidated build. " +
                            "Do not rely on this wristband for clinical diagnosis or treatment.",
                        Modifier.padding(12.dp),
                        style = MaterialTheme.typography.bodySmall
                    )
                }
            }
            Spacer(Modifier.height(10.dp))

            if (token.isNullOrBlank()) {
                AuthScreen(
                    onAuthenticated = { newToken, newRole, name ->
                        prefs.accessToken = newToken
                        prefs.userRole = newRole
                        prefs.displayName = name
                        token = newToken
                        role = newRole
                    },
                    onError = { statusMsg = it }
                )
            } else if (role == "caregiver" || !initialCaregiverIncidentId.isNullOrBlank()) {
                CaregiverView(
                    token = token!!,
                    initialIncidentId = initialCaregiverIncidentId ?: "",
                    api = api,
                    onSignOut = {
                        prefs.clearSession()
                        token = null
                    }
                )
            } else {
                PatientHomeScreen(
                    token = token!!,
                    missingPerms = missingPerms,
                    onRequestPerms = { permLauncher.launch(requiredPerms) },
                    prefs = prefs,
                    db = db,
                    api = api,
                    onSignOut = {
                        prefs.clearSession()
                        token = null
                    }
                )
            }

            statusMsg?.let {
                Spacer(Modifier.height(8.dp))
                Text(it, color = MaterialTheme.colorScheme.error)
            }
        }
    }
}

@Composable
fun AuthScreen(
    onAuthenticated: (String, String, String) -> Unit,
    onError: (String) -> Unit
) {
    val api = remember { ApiClient() }
    val scope = rememberCoroutineScope()
    var email by remember { mutableStateOf("") }
    var password by remember { mutableStateOf("") }
    var name by remember { mutableStateOf("") }
    var role by remember { mutableStateOf("patient") }
    var isRegister by remember { mutableStateOf(false) }

    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        OutlinedTextField(email, { email = it }, label = { Text("Email") }, modifier = Modifier.fillMaxWidth())
        OutlinedTextField(password, { password = it }, label = { Text("Password (min 8 chars)") }, modifier = Modifier.fillMaxWidth())
        if (isRegister) {
            OutlinedTextField(name, { name = it }, label = { Text("Display Name") }, modifier = Modifier.fillMaxWidth())
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                FilterChip(selected = role == "patient", onClick = { role = "patient" }, label = { Text("Patient") })
                FilterChip(selected = role == "caregiver", onClick = { role = "caregiver" }, label = { Text("Caregiver") })
            }
        }
        Button(onClick = {
            scope.launch {
                val res = withContext(Dispatchers.IO) {
                    if (isRegister) api.register(email, password, name, role, null, null)
                    else api.login(email, password)
                }
                if (res.ok && res.json != null) {
                    onAuthenticated(
                        res.json.getString("access_token"),
                        res.json.optString("role", role),
                        res.json.optString("display_name", name)
                    )
                } else {
                    onError(res.error ?: "Authentication failed")
                }
            }
        }) {
            Text(if (isRegister) "Create Account" else "Sign In")
        }
        TextButton(onClick = { isRegister = !isRegister }) {
            Text(if (isRegister) "Have an account? Sign in" else "New user? Register")
        }
    }
}

@Composable
fun PatientHomeScreen(
    token: String,
    missingPerms: List<String>,
    onRequestPerms: () -> Unit,
    prefs: SecurePrefs,
    db: DiaControlDatabase,
    api: ApiClient,
    onSignOut: () -> Unit
) {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    val bandStatus by db.incidentDao().observeBandStatus().collectAsState(initial = null)
    val incidents by db.incidentDao().observeRecent().collectAsState(initial = emptyList())

    var bandMac by remember { mutableStateOf(prefs.bandMacAddress ?: "") }
    var bandSerial by remember { mutableStateOf("XIAO-S3-001") }
    var replaceExisting by remember { mutableStateOf(false) }
    var cgName by remember { mutableStateOf("") }
    var cgPhone by remember { mutableStateOf("") }
    var lastGrantId by remember { mutableStateOf<String?>(null) }
    var feedback by remember { mutableStateOf("") }

    val btEnabled = (ctx.getSystemService(android.content.Context.BLUETOOTH_SERVICE) as BluetoothManager).adapter?.isEnabled == true
    val pm = ctx.getSystemService(android.content.Context.POWER_SERVICE) as PowerManager
    val ignoringBattery = pm.isIgnoringBatteryOptimizations(ctx.packageName)

    LazyColumn(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        item {
            if (missingPerms.isNotEmpty()) {
                Card(colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.errorContainer)) {
                    Column(Modifier.padding(12.dp)) {
                        Text("Missing Permissions: ${missingPerms.joinToString()}")
                        Button(onClick = onRequestPerms) { Text("Grant Required Permissions") }
                    }
                }
            }
            if (!btEnabled) {
                Text("Bluetooth is OFF — local band haptic warning still works, but phone relay is unavailable.", color = MaterialTheme.colorScheme.error)
            }
            if (!ignoringBattery) {
                TextButton(onClick = {
                    ctx.startActivity(Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS))
                }) {
                    Text("Advisory: Disable battery optimization to reduce OEM background BLE suspension")
                }
            }
        }

        item {
            Card(Modifier.fillMaxWidth()) {
                Column(Modifier.padding(12.dp)) {
                    Text("Band Status", style = MaterialTheme.typography.titleMedium)
                    val st = bandStatus
                    Text("Enrollment State: ${st?.enrollmentStatus ?: prefs.enrollmentStatus}")
                    if (st == null || !st.bleConnected) {
                        Text("Relay: OFFLINE (Band disconnected)")
                    } else {
                        Text("Relay: CONNECTED (auth=${st.authenticated}, MTU payload=${st.negotiatedMtuPayload}B) | Pending=${st.pendingOnBand}")
                        Text("IMU=${st.imuReady} PPG=${st.ppgReady} Battery=${if (st.batteryPercent == 255) "unknown" else "${st.batteryPercent}%"}")
                        Text("Seizure model=${st.seizureEnabled} | Hypo model=${st.hypoEnabled}")
                    }
                }
            }
        }

        item {
            Card(Modifier.fillMaxWidth()) {
                Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text("Enroll Wristband", style = MaterialTheme.typography.titleMedium)
                    OutlinedTextField(bandSerial, { bandSerial = it }, label = { Text("Band Serial") }, modifier = Modifier.fillMaxWidth())
                    OutlinedTextField(bandMac, { bandMac = it }, label = { Text("Band BLE MAC (AA:BB:CC:DD:EE:FF)") }, modifier = Modifier.fillMaxWidth())
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        FilterChip(selected = !replaceExisting, onClick = { replaceExisting = false }, label = { Text("First Bind") })
                        FilterChip(selected = replaceExisting, onClick = { replaceExisting = true }, label = { Text("Replace Enrolled Band") })
                    }
                    Button(onClick = {
                        scope.launch {
                            val res = withContext(Dispatchers.IO) { api.enrollDevice(token, bandSerial) }
                            if (res.ok && res.json != null) {
                                // Persist as PENDING until the wristband confirms bind + challenge-response
                                prefs.pendingEnrollmentId = res.json.getString("enrollment_id")
                                prefs.pendingEnrollmentEpoch = res.json.getInt("enrollment_epoch")
                                prefs.pendingEnrollmentSecretHex = res.json.getString("enrollment_secret_hex")
                                prefs.pendingIsReplacement = replaceExisting
                                prefs.enrollmentStatus = "PENDING_BAND_BIND"
                                prefs.bandMacAddress = bandMac.trim()
                                ContextCompat.startForegroundService(ctx, Intent(ctx, BandBleService::class.java))
                                feedback = if (replaceExisting) {
                                    "Pending replacement epoch ${prefs.pendingEnrollmentEpoch}. Hold band cancel button 5s, then BLE bind will confirm."
                                } else {
                                    "Pending first bind epoch ${prefs.pendingEnrollmentEpoch}. Waiting for band confirmation + auth."
                                }
                            } else {
                                feedback = res.error ?: "Enrollment failed"
                            }
                        }
                    }) { Text(if (replaceExisting) "Replace Band Enrollment" else "Bind New Wristband") }
                }
            }
        }

        item {
            Card(Modifier.fillMaxWidth()) {
                Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    Text("Caregiver Contacts", style = MaterialTheme.typography.titleMedium)
                    OutlinedTextField(cgName, { cgName = it }, label = { Text("Caregiver Name") }, modifier = Modifier.fillMaxWidth())
                    OutlinedTextField(cgPhone, { cgPhone = it }, label = { Text("Phone (+E.164)") }, modifier = Modifier.fillMaxWidth())
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        Button(onClick = {
                            scope.launch {
                                val res = withContext(Dispatchers.IO) {
                                    api.inviteCaregiver(token, cgName, null, cgPhone, listOf("fcm", "sms"), whatsappOptIn = false, homeUnlockAuth = false)
                                }
                                if (res.ok && res.json != null) {
                                    lastGrantId = res.json.getString("grant_id")
                                    feedback = "Caregiver enrolled ($lastGrantId)"
                                } else {
                                    feedback = res.error ?: "Invite failed"
                                }
                            }
                        }) { Text("Add Caregiver") }
                        if (lastGrantId != null) {
                            OutlinedButton(onClick = {
                                scope.launch {
                                    val res = withContext(Dispatchers.IO) { api.revokeCaregiver(token, lastGrantId!!) }
                                    feedback = if (res.ok) "Revoked $lastGrantId" else (res.error ?: "Revoke failed")
                                }
                            }) { Text("Revoke Last") }
                        }
                    }
                    if (feedback.isNotBlank()) Text(feedback)
                }
            }
        }

        item {
            Text("Durable Incident Outbox", style = MaterialTheme.typography.titleMedium)
        }
        items(incidents) { inc ->
            Card(Modifier.fillMaxWidth()) {
                Column(Modifier.padding(10.dp)) {
                    Text("Seq #${inc.incidentSeq} — ${inc.outboxState}")
                    Text("Location: ${inc.locationStatus} | Server ID: ${inc.serverIncidentId ?: "pending"}")
                }
            }
        }

        item {
            TextButton(onClick = onSignOut) { Text("Sign Out") }
        }
    }
}

@Composable
fun CaregiverView(
    token: String,
    initialIncidentId: String,
    api: ApiClient,
    onSignOut: () -> Unit
) {
    val scope = rememberCoroutineScope()
    var incidentId by remember { mutableStateOf(initialIncidentId) }
    var detailText by remember { mutableStateOf("Enter an incident ID or open from push link.") }
    var doorRequestId by remember { mutableStateOf("") }

    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text("Caregiver Response", style = MaterialTheme.typography.titleMedium)
        OutlinedTextField(incidentId, { incidentId = it }, label = { Text("Incident ID") }, modifier = Modifier.fillMaxWidth())
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(onClick = {
                scope.launch {
                    val res = withContext(Dispatchers.IO) { api.getIncident(token, incidentId.trim()) }
                    detailText = if (res.ok && res.json != null) res.json.toString(2) else (res.error ?: "Load failed")
                }
            }) { Text("Fetch Incident") }
            Button(onClick = {
                scope.launch {
                    val res = withContext(Dispatchers.IO) { api.acknowledgeIncident(token, incidentId.trim(), "Acknowledged in app") }
                    detailText = if (res.ok && res.json != null) res.json.toString(2) else (res.error ?: "Ack failed")
                }
            }) { Text("Acknowledge") }
        }
        OutlinedTextField(doorRequestId, { doorRequestId = it }, label = { Text("Door Access Request ID (optional)") }, modifier = Modifier.fillMaxWidth())
        Button(onClick = {
            scope.launch {
                val res = withContext(Dispatchers.IO) { api.approveHomeAccess(token, doorRequestId.trim()) }
                detailText = if (res.ok && res.json != null) res.json.toString(2) else (res.error ?: "Approval failed")
            }
        }) { Text("Approve Named Door Unlock") }
        Text(detailText, style = MaterialTheme.typography.bodySmall)
        TextButton(onClick = onSignOut) { Text("Sign Out") }
    }
}
