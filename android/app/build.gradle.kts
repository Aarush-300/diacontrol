plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
    id("com.google.devtools.ksp")
}

android {
    namespace = "com.diacontrol.wearable"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.diacontrol.wearable"
        minSdk = 29
        targetSdk = 35
        versionCode = 1
        versionName = "1.0.0"

        val apiBase = project.findProperty("DIACONTROL_API_BASE_URL") as String?
            ?: System.getenv("DIACONTROL_API_BASE_URL")
            ?: "https://api.diacontrol.example.com"
        buildConfigField("String", "API_BASE_URL", "\"$apiBase\"")
        buildConfigField("boolean", "AUTONOMOUS_ALERTS_ENABLED", "false")
    }

    signingConfigs {
        create("release") {
            val ksPath = System.getenv("ANDROID_KEYSTORE_PATH") ?: project.findProperty("RELEASE_STORE_FILE") as String?
            val ksPass = System.getenv("ANDROID_KEYSTORE_PASSWORD") ?: project.findProperty("RELEASE_STORE_PASSWORD") as String?
            val keyAliasVal = System.getenv("ANDROID_KEY_ALIAS") ?: project.findProperty("RELEASE_KEY_ALIAS") as String?
            val keyPassVal = System.getenv("ANDROID_KEY_PASSWORD") ?: project.findProperty("RELEASE_KEY_PASSWORD") as String?
            if (!ksPath.isNullOrBlank() && !ksPass.isNullOrBlank() && !keyAliasVal.isNullOrBlank() && !keyPassVal.isNullOrBlank()) {
                storeFile = file(ksPath)
                storePassword = ksPass
                keyAlias = keyAliasVal
                keyPassword = keyPassVal
            }
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            val relSigning = signingConfigs.getByName("release")
            if (relSigning.storeFile != null) {
                signingConfig = relSigning
            }
            // Never fall back to debug signing for release builds; Gradle assembleRelease
            // will refuse unsigned release APKs unless operator signing credentials are provided.
        }
        debug {
            applicationIdSuffix = ".debug"
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
    buildFeatures {
        compose = true
        buildConfig = true
    }
}

dependencies {
    val composeBom = platform("androidx.compose:compose-bom:2024.12.01")
    implementation(composeBom)
    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.activity:activity-compose:1.9.3")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("androidx.core:core-ktx:1.15.0")

    // Room durable local outbox
    val roomVersion = "2.6.1"
    implementation("androidx.room:room-runtime:$roomVersion")
    implementation("androidx.room:room-ktx:$roomVersion")
    ksp("androidx.room:room-compiler:$roomVersion")

    // WorkManager for durable deferred retries
    implementation("androidx.work:work-runtime-ktx:2.10.0")

    // Android Keystore-backed EncryptedSharedPreferences
    implementation("androidx.security:security-crypto:1.1.0-alpha06")

    // Bounded incident location fix
    implementation("com.google.android.gms:play-services-location:21.3.0")

    // Caregiver push receiver (requires google-services.json at deployment time)
    implementation("com.google.firebase:firebase-messaging-ktx:24.1.0")

    // HTTPS client
    implementation("com.squareup.okhttp3:okhttp:4.12.0")

    testImplementation("junit:junit:4.13.2")
}
