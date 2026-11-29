plugins {
    id("com.android.application")
    // The Flutter Gradle Plugin must be applied after the Android and Kotlin Gradle plugins.
    id("dev.flutter.flutter-gradle-plugin")
}

// Release signing. The keystore lives outside the repository; point these
// variables at it. With none set, release builds fall back to the debug key so
// `flutter run --release` works locally.
val releaseSigningEnv =
    listOf(
        "SNORE_ANDROID_KEYSTORE_PATH",
        "SNORE_ANDROID_KEYSTORE_PASSWORD",
        "SNORE_ANDROID_KEY_ALIAS",
        "SNORE_ANDROID_KEY_PASSWORD",
    ).associateWith { providers.environmentVariable(it).orNull?.takeIf(String::isNotBlank) }
val missingReleaseSigning = releaseSigningEnv.filterValues { it == null }.keys
if (missingReleaseSigning.isNotEmpty() && missingReleaseSigning.size < releaseSigningEnv.size) {
    throw GradleException("Release signing is missing: ${missingReleaseSigning.joinToString()}")
}
val hasReleaseSigning = missingReleaseSigning.isEmpty()

android {
    namespace = "io.pfleger.snore"
    compileSdk = flutter.compileSdkVersion
    ndkVersion = flutter.ndkVersion

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    defaultConfig {
        applicationId = "io.pfleger.snore"
        minSdk = flutter.minSdkVersion
        targetSdk = flutter.targetSdkVersion
        versionCode = flutter.versionCode
        versionName = flutter.versionName
    }

    signingConfigs {
        if (hasReleaseSigning) {
            create("release") {
                storeFile = file(releaseSigningEnv.getValue("SNORE_ANDROID_KEYSTORE_PATH")!!)
                storePassword = releaseSigningEnv.getValue("SNORE_ANDROID_KEYSTORE_PASSWORD")
                keyAlias = releaseSigningEnv.getValue("SNORE_ANDROID_KEY_ALIAS")
                keyPassword = releaseSigningEnv.getValue("SNORE_ANDROID_KEY_PASSWORD")
            }
        }
    }

    buildTypes {
        release {
            signingConfig = signingConfigs.getByName(if (hasReleaseSigning) "release" else "debug")
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget = org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_17
    }
}

flutter {
    source = "../.."
}
