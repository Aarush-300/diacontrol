package com.diacontrol.wearable.ble

import android.companion.AssociationInfo
import android.companion.CompanionDeviceService
import android.content.BroadcastReceiver
import android.content.Context
import android.content.Intent
import androidx.core.content.ContextCompat

class BandCompanionService : CompanionDeviceService() {
    override fun onDeviceAppeared(associationInfo: AssociationInfo) {
        val intent = Intent(this, BandBleService::class.java)
        ContextCompat.startForegroundService(this, intent)
    }

    override fun onDeviceDisappeared(associationInfo: AssociationInfo) {
        // BandBleService remains aware of relay loss and updates BandStatusEntity
    }
}

class BootCompletedReceiver : BroadcastReceiver() {
    override fun onReceive(context: Context, intent: Intent) {
        if (intent.action == Intent.ACTION_BOOT_COMPLETED) {
            ContextCompat.startForegroundService(context, Intent(context, BandBleService::class.java))
        }
    }
}
