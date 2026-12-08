package com.diacontrol.wearable.data

import android.content.Context
import androidx.room.Database
import androidx.room.Room
import androidx.room.RoomDatabase

@Database(
    entities = [IncidentEntity::class, BandStatusEntity::class],
    version = 1,
    exportSchema = false
)
abstract class DiaControlDatabase : RoomDatabase() {
    abstract fun incidentDao(): IncidentDao

    companion object {
        @Volatile private var INSTANCE: DiaControlDatabase? = null

        fun get(context: Context): DiaControlDatabase =
            INSTANCE ?: synchronized(this) {
                INSTANCE ?: Room.databaseBuilder(
                    context.applicationContext,
                    DiaControlDatabase::class.java,
                    "diacontrol_outbox.db"
                ).build().also { INSTANCE = it }
            }
    }
}
