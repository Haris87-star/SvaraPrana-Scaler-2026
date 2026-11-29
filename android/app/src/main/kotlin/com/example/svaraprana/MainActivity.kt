package com.example.svaraprana

import android.Manifest
import android.content.Context
import android.content.Intent
import android.content.SharedPreferences
import android.content.pm.PackageManager
import android.location.Location
import android.location.LocationManager
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.MediaPlayer
import android.media.MediaRecorder
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.AlarmClock
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.util.Base64
import androidx.core.app.ActivityCompat
import io.flutter.embedding.android.FlutterActivity
import io.flutter.embedding.engine.FlutterEngine
import io.flutter.plugin.common.MethodChannel
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.security.KeyStore
import java.util.Arrays
import java.util.Locale
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec
import kotlin.concurrent.thread

class MainActivity : FlutterActivity(), TextToSpeech.OnInitListener {
    private val CHANNEL = "com.svaraprana.app/native"
    private var methodChannel: MethodChannel? = null
    private val mainHandler = Handler(Looper.getMainLooper())

    private var textToSpeech: TextToSpeech? = null
    private var isTtsInitialized = false
    private var mediaPlayer: MediaPlayer? = null
    private var tempAudioFile: File? = null

    private var speechRecognizer: SpeechRecognizer? = null
    private var isListening = false
    private var pendingPermissionResult: MethodChannel.Result? = null
    private var pendingCallNumber: String? = null

    companion object {
        private const val REQ_AUDIO = 201
        private const val REQ_CALL = 202
        private const val REQ_LOCATION = 203
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        try {
            textToSpeech = TextToSpeech(applicationContext, this)
        } catch (_: Exception) {
        }
    }

    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            isTtsInitialized = true
            textToSpeech?.setSpeechRate(0.88f)
            textToSpeech?.setPitch(1.0f)
            textToSpeech?.setOnUtteranceProgressListener(object : UtteranceProgressListener() {
                override fun onStart(utteranceId: String?) {
                    mainHandler.post { methodChannel?.invokeMethod("onTtsStart", mapOf("utteranceId" to utteranceId)) }
                }

                override fun onDone(utteranceId: String?) {
                    mainHandler.post { methodChannel?.invokeMethod("onTtsDone", mapOf("utteranceId" to utteranceId)) }
                }

                @Deprecated("Deprecated in Java")
                override fun onError(utteranceId: String?) {
                    mainHandler.post { methodChannel?.invokeMethod("onTtsDone", mapOf("utteranceId" to utteranceId, "error" to true)) }
                }
            })
        }
    }

    private fun toLocale(lang: String): Locale = when (lang.lowercase(Locale.ROOT)) {
        "kn", "kannada" -> Locale("kn", "IN")
        "hi", "hindi" -> Locale("hi", "IN")
        "ta", "tamil" -> Locale("ta", "IN")
        "te", "telugu" -> Locale("te", "IN")
        else -> Locale("en", "IN")
    }

    private fun toBcp47(lang: String): String = when (lang.lowercase(Locale.ROOT)) {
        "kn", "kannada" -> "kn-IN"
        "hi", "hindi" -> "hi-IN"
        "ta", "tamil" -> "ta-IN"
        "te", "telugu" -> "te-IN"
        else -> "en-IN"
    }

    private fun stopAudioPlaybackInternal() {
        try {
            textToSpeech?.stop()
        } catch (_: Exception) {
        }
        try {
            mediaPlayer?.let { mp ->
                if (mp.isPlaying) mp.stop()
                mp.reset()
                mp.release()
            }
        } catch (_: Exception) {
        }
        mediaPlayer = null
        try {
            tempAudioFile?.delete()
        } catch (_: Exception) {
        }
        tempAudioFile = null
    }

    private fun playAudioBase64Internal(audioBase64: String, codec: String, result: MethodChannel.Result) {
        if (audioBase64.isEmpty()) {
            result.success(mapOf("played" to false, "reason" to "EMPTY_AUDIO"))
            return
        }
        try {
            stopSpeechRecognitionInternal()
            stopAudioPlaybackInternal()

            val t0 = System.currentTimeMillis()
            val bytes = Base64.decode(audioBase64, Base64.DEFAULT)
            val ext = when (codec.lowercase(Locale.ROOT)) {
                "wav" -> "wav"
                "ogg", "opus" -> "ogg"
                "aac" -> "aac"
                else -> "mp3"
            }
            val tmp = File.createTempFile("svp_tts_", ".$ext", cacheDir)
            tmp.writeBytes(bytes)
            tempAudioFile = tmp
            val decodeWriteMs = System.currentTimeMillis() - t0
            val prepStart = System.currentTimeMillis()

            val mp = MediaPlayer().apply {
                setAudioAttributes(
                    AudioAttributes.Builder()
                        .setUsage(AudioAttributes.USAGE_ASSISTANCE_ACCESSIBILITY)
                        .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                        .build()
                )
                setDataSource(tmp.absolutePath)
                setOnPreparedListener { player ->
                    val prepareMs = System.currentTimeMillis() - prepStart
                    mainHandler.post {
                        methodChannel?.invokeMethod(
                            "onTtsStart",
                            mapOf(
                                "provider" to "local_offline_tts",
                                "decodeWriteMs" to decodeWriteMs,
                                "prepareMs" to prepareMs,
                                "bytes" to bytes.size
                            )
                        )
                    }
                    player.start()
                }
                setOnCompletionListener {
                    stopAudioPlaybackInternal()
                    mainHandler.post { methodChannel?.invokeMethod("onTtsDone", mapOf("provider" to "local_offline_tts")) }
                }
                setOnErrorListener { _, what, extra ->
                    stopAudioPlaybackInternal()
                    mainHandler.post {
                        methodChannel?.invokeMethod("onTtsDone", mapOf("provider" to "local_offline_tts", "error" to true, "what" to what, "extra" to extra))
                    }
                    true
                }
                prepareAsync()
            }
            mediaPlayer = mp
            result.success(mapOf("played" to true, "provider" to "local_offline_tts"))
        } catch (e: Exception) {
            stopAudioPlaybackInternal()
            result.success(mapOf("played" to false, "reason" to (e.message ?: "MEDIA_PLAYER_ERROR")))
        }
    }

    private fun isLocaleVoiceInstalled(locale: Locale): Boolean {
        val tts = textToSpeech ?: return false
        val avail = tts.isLanguageAvailable(locale)
        if (avail == TextToSpeech.LANG_MISSING_DATA || avail == TextToSpeech.LANG_NOT_SUPPORTED || avail < 0) {
            return false
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.LOLLIPOP) {
            try {
                val voices = tts.voices
                if (voices != null && voices.isNotEmpty()) {
                    val hasMatchingVoice = voices.any { v ->
                        v.locale.language.equals(locale.language, ignoreCase = true) &&
                            !v.features.contains(TextToSpeech.Engine.KEY_FEATURE_NOT_INSTALLED)
                    }
                    if (!hasMatchingVoice) return false
                }
            } catch (_: Exception) {
            }
        }
        return true
    }

    private fun speakTextInternal(text: String, lang: String): Map<String, Any> {
        if (text.isEmpty()) return mapOf("spoken" to false, "reason" to "EMPTY_TEXT")
        if (textToSpeech == null) {
            textToSpeech = TextToSpeech(applicationContext, this)
            return mapOf("spoken" to false, "reason" to "TTS_INITIALIZING")
        }
        if (!isTtsInitialized) {
            return mapOf("spoken" to false, "reason" to "TTS_NOT_READY")
        }

        val locale = toLocale(lang)
        // Strict rule: never silently switch regional text to English en-IN
        if (!isLocaleVoiceInstalled(locale)) {
            return mapOf(
                "spoken" to false,
                "reason" to "REGIONAL_VOICE_UNAVAILABLE",
                "language" to toBcp47(lang)
            )
        }

        return try {
            stopSpeechRecognitionInternal()
            stopAudioPlaybackInternal()
            val res = textToSpeech?.setLanguage(locale) ?: TextToSpeech.LANG_NOT_SUPPORTED
            if (res == TextToSpeech.LANG_MISSING_DATA || res == TextToSpeech.LANG_NOT_SUPPORTED) {
                mapOf("spoken" to false, "reason" to "REGIONAL_VOICE_UNAVAILABLE", "language" to toBcp47(lang))
            } else {
                val params = Bundle().apply {
                    putFloat(TextToSpeech.Engine.KEY_PARAM_VOLUME, 1.0f)
                    putInt(TextToSpeech.Engine.KEY_PARAM_STREAM, AudioManager.STREAM_MUSIC)
                }
                textToSpeech?.speak(text, TextToSpeech.QUEUE_FLUSH, params, "sp_${System.currentTimeMillis()}")
                mapOf("spoken" to true, "provider" to "android_native_tts", "language" to toBcp47(lang))
            }
        } catch (e: Exception) {
            mapOf("spoken" to false, "reason" to (e.message ?: "TTS_SPEAK_ERROR"))
        }
    }

    private fun stopSpeechRecognitionInternal() {
        mainHandler.post {
            try {
                isListening = false
                speechRecognizer?.stopListening()
                speechRecognizer?.cancel()
            } catch (_: Exception) {
            }
        }
    }

    private fun startSpeechRecognitionInternal(lang: String, result: MethodChannel.Result) {
        if (ActivityCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            result.error("PERMISSION_DENIED", "Microphone permission (RECORD_AUDIO) is required.", null)
            return
        }
        if (!SpeechRecognizer.isRecognitionAvailable(applicationContext)) {
            result.error("STT_UNAVAILABLE", "On-device speech recognition service is unavailable on this device.", null)
            return
        }

        // Barge-in: immediately stop TTS and cached offline audio playback before listening
        stopAudioPlaybackInternal()

        mainHandler.post {
            try {
                speechRecognizer?.destroy()
                speechRecognizer = SpeechRecognizer.createSpeechRecognizer(applicationContext)
                var endOfSpeechAtMs: Long = 0L
                speechRecognizer?.setRecognitionListener(object : RecognitionListener {
                    override fun onReadyForSpeech(params: Bundle?) {
                        methodChannel?.invokeMethod("onSpeechReady", null)
                    }

                    override fun onBeginningOfSpeech() {
                        methodChannel?.invokeMethod("onSpeechBegin", mapOf("timestampMs" to System.currentTimeMillis()))
                    }

                    override fun onRmsChanged(rmsdB: Float) {
                        methodChannel?.invokeMethod("onSpeechRms", mapOf("rmsDb" to rmsdB.toDouble()))
                    }

                    override fun onBufferReceived(buffer: ByteArray?) {}

                    override fun onEndOfSpeech() {
                        isListening = false
                        endOfSpeechAtMs = System.currentTimeMillis()
                        methodChannel?.invokeMethod("onSpeechEnd", mapOf("timestampMs" to endOfSpeechAtMs))
                    }

                    override fun onError(error: Int) {
                        isListening = false
                        val reason = when (error) {
                            SpeechRecognizer.ERROR_AUDIO -> "AUDIO_CAPTURE_ERROR"
                            SpeechRecognizer.ERROR_CLIENT -> "CLIENT_ERROR"
                            SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> "PERMISSION_DENIED"
                            SpeechRecognizer.ERROR_NETWORK, SpeechRecognizer.ERROR_NETWORK_TIMEOUT -> "NETWORK_ERROR"
                            SpeechRecognizer.ERROR_NO_MATCH -> "UNCLEAR_OR_NO_MATCH"
                            SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> "RECOGNIZER_BUSY"
                            SpeechRecognizer.ERROR_SERVER -> "SERVER_ERROR"
                            SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> "SILENCE_TIMEOUT"
                            else -> "SPEECH_ERROR_$error"
                        }
                        methodChannel?.invokeMethod("onSpeechError", mapOf("code" to error, "reason" to reason))
                    }

                    override fun onResults(results: Bundle?) {
                        isListening = false
                        val nowMs = System.currentTimeMillis()
                        val eosToResultMs = if (endOfSpeechAtMs > 0L) (nowMs - endOfSpeechAtMs) else 0L
                        val matches = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION) ?: arrayListOf()
                        val scores = results?.getFloatArray(SpeechRecognizer.CONFIDENCE_SCORES)
                        val bestText = matches.firstOrNull() ?: ""
                        val conf = if (scores != null && scores.isNotEmpty()) scores[0].toDouble() else null
                        methodChannel?.invokeMethod(
                            "onSpeechResult",
                            mapOf(
                                "transcript" to bestText,
                                "confidence" to conf,
                                "alternatives" to matches,
                                "eosToResultMs" to eosToResultMs,
                                "endOfSpeechAtMs" to endOfSpeechAtMs
                            )
                        )
                    }

                    override fun onPartialResults(partialResults: Bundle?) {
                        val matches = partialResults?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION) ?: arrayListOf()
                        val text = matches.firstOrNull() ?: ""
                        if (text.isNotEmpty()) {
                            methodChannel?.invokeMethod("onSpeechPartial", mapOf("transcript" to text))
                        }
                    }

                    override fun onEvent(eventType: Int, params: Bundle?) {}
                })

                val intent = Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                    putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                    putExtra(RecognizerIntent.EXTRA_LANGUAGE, toBcp47(lang))
                    putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true)
                    putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_MINIMUM_LENGTH_MILLIS, 2200L)
                    putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS, 1550L)
                    putExtra(RecognizerIntent.EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS, 1550L)
                }
                isListening = true
                speechRecognizer?.startListening(intent)
                result.success(true)
            } catch (e: Exception) {
                isListening = false
                result.error("STT_START_FAILED", e.message, null)
            }
        }
    }

    private fun captureAcousticSampleInternal(durationMs: Int, result: MethodChannel.Result) {
        if (ActivityCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            result.error("PERMISSION_DENIED", "Microphone permission (RECORD_AUDIO) is required.", null)
            return
        }
        val clampedMs = durationMs.coerceIn(800, 6000)
        val sampleRate = 16000
        thread(start = true) {
            var recorder: AudioRecord? = null
            val totalSamples = (sampleRate * clampedMs) / 1000
            val pcmBuffer = ShortArray(totalSamples)
            val byteBuffer = ByteBuffer.allocate(totalSamples * 2).order(ByteOrder.LITTLE_ENDIAN)
            try {
                val minBuf = AudioRecord.getMinBufferSize(
                    sampleRate,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT
                )
                if (minBuf <= 0) {
                    mainHandler.post { result.error("AUDIO_UNSUPPORTED", "AudioRecord unavailable on this device.", null) }
                    return@thread
                }
                recorder = AudioRecord(
                    MediaRecorder.AudioSource.VOICE_RECOGNITION,
                    sampleRate,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    maxOf(minBuf * 2, sampleRate)
                )
                if (recorder.state != AudioRecord.STATE_INITIALIZED) {
                    mainHandler.post { result.error("AUDIO_INIT_FAILED", "Microphone initialization failed.", null) }
                    return@thread
                }

                recorder.startRecording()
                var readOffset = 0
                while (readOffset < totalSamples) {
                    val toRead = minOf(1024, totalSamples - readOffset)
                    val n = recorder.read(pcmBuffer, readOffset, toRead)
                    if (n <= 0) break
                    readOffset += n
                }
                recorder.stop()

                for (i in 0 until readOffset) {
                    byteBuffer.putShort(pcmBuffer[i])
                }
                val encoded = Base64.encodeToString(byteBuffer.array(), 0, readOffset * 2, Base64.NO_WRAP)
                mainHandler.post {
                    result.success(
                        mapOf(
                            "audioBase64" to encoded,
                            "sampleRate" to sampleRate,
                            "samplesCaptured" to readOffset,
                            "zeroedInNativeRam" to true
                        )
                    )
                }
            } catch (e: Exception) {
                mainHandler.post { result.error("AUDIO_CAPTURE_ERROR", e.message, null) }
            } finally {
                try {
                    recorder?.release()
                } catch (_: Exception) {
                }
                Arrays.fill(pcmBuffer, 0.toShort())
                Arrays.fill(byteBuffer.array(), 0.toByte())
            }
        }
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        val granted = grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED
        if (requestCode == REQ_AUDIO || requestCode == REQ_LOCATION) {
            pendingPermissionResult?.success(mapOf("granted" to granted))
            pendingPermissionResult = null
        } else if (requestCode == REQ_CALL) {
            val phone = pendingCallNumber
            pendingCallNumber = null
            if (!phone.isNullOrEmpty()) {
                val action = if (granted) Intent.ACTION_CALL else Intent.ACTION_DIAL
                try {
                    startActivity(Intent(action, Uri.parse("tel:$phone")).apply { flags = Intent.FLAG_ACTIVITY_NEW_TASK })
                } catch (_: Exception) {
                }
            }
        }
    }

    override fun onPause() {
        super.onPause()
        stopAudioPlaybackInternal()
        stopSpeechRecognitionInternal()
    }

    override fun onDestroy() {
        try {
            stopAudioPlaybackInternal()
            textToSpeech?.shutdown()
            speechRecognizer?.destroy()
        } catch (_: Exception) {
        }
        super.onDestroy()
    }

    override fun configureFlutterEngine(flutterEngine: FlutterEngine) {
        super.configureFlutterEngine(flutterEngine)
        methodChannel = MethodChannel(flutterEngine.dartExecutor.binaryMessenger, CHANNEL)
        val secureStorageChannel = MethodChannel(flutterEngine.dartExecutor.binaryMessenger, "com.svaraprana.app/secure_storage")

        secureStorageChannel.setMethodCallHandler { call, result ->
            val prefs = getSharedPreferences("svaraprana_secure_prefs", Context.MODE_PRIVATE)
            val keyAlias = "svaraprana_keystore_v1"
            when (call.method) {
                "write" -> {
                    val k = call.argument<String>("key") ?: ""
                    val v = call.argument<String>("value") ?: ""
                    try {
                        val encrypted = encryptString(v, keyAlias)
                        prefs.edit().putString(k, encrypted).apply()
                        result.success(true)
                    } catch (e: Exception) {
                        result.error("SECURE_WRITE_FAILED", e.message, null)
                    }
                }
                "read" -> {
                    val k = call.argument<String>("key") ?: ""
                    try {
                        val enc = prefs.getString(k, null)
                        if (enc != null) {
                            val decrypted = decryptString(enc, keyAlias)
                            result.success(decrypted)
                        } else {
                            result.success(null)
                        }
                    } catch (e: Exception) {
                        result.error("SECURE_READ_FAILED", e.message, null)
                    }
                }
                "delete" -> {
                    val k = call.argument<String>("key") ?: ""
                    prefs.edit().remove(k).apply()
                    result.success(true)
                }
                "deleteAll" -> {
                    prefs.edit().clear().apply()
                    result.success(true)
                }
                else -> result.notImplemented()
            }
        }

        methodChannel?.setMethodCallHandler { call, result ->
            when (call.method) {
                "requestMicPermission" -> {
                    if (ActivityCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
                        result.success(mapOf("granted" to true))
                    } else {
                        pendingPermissionResult = result
                        ActivityCompat.requestPermissions(this, arrayOf(Manifest.permission.RECORD_AUDIO), REQ_AUDIO)
                    }
                }
                "requestLocationPermission" -> {
                    val fine = ActivityCompat.checkSelfPermission(this, Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED
                    val coarse = ActivityCompat.checkSelfPermission(this, Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED
                    if (fine || coarse) {
                        result.success(mapOf("granted" to true))
                    } else {
                        pendingPermissionResult = result
                        ActivityCompat.requestPermissions(
                            this,
                            arrayOf(Manifest.permission.ACCESS_FINE_LOCATION, Manifest.permission.ACCESS_COARSE_LOCATION),
                            REQ_LOCATION
                        )
                    }
                }
                "speakText" -> {
                    val text = call.argument<String>("text") ?: ""
                    val lang = call.argument<String>("lang") ?: "kn"
                    result.success(speakTextInternal(text, lang))
                }
                "playAudioBase64" -> {
                    val audioB64 = call.argument<String>("audioBase64") ?: ""
                    val codec = call.argument<String>("codec") ?: "mp3"
                    playAudioBase64Internal(audioB64, codec, result)
                }
                "stopTts" -> {
                    try {
                        stopAudioPlaybackInternal()
                        result.success(true)
                    } catch (e: Exception) {
                        result.error("STOP_TTS_ERROR", e.message, null)
                    }
                }
                "startSpeechRecognition" -> {
                    val lang = call.argument<String>("lang") ?: "kn"
                    startSpeechRecognitionInternal(lang, result)
                }
                "stopSpeechRecognition" -> {
                    stopSpeechRecognitionInternal()
                    result.success(true)
                }
                "captureAcousticSample" -> {
                    val durationMs = call.argument<Int>("durationMs") ?: 2500
                    captureAcousticSampleInternal(durationMs, result)
                }
                "dialCall" -> {
                    // Honest manual phone dialer launch. Never pretends to stream AI audio into cellular calls.
                    val phone = call.argument<String>("phone") ?: ""
                    val cleanPhone = phone.replace(Regex("[^0-9+]"), "")
                    if (cleanPhone.isEmpty()) {
                        result.error("INVALID_PHONE", "Phone number is empty", null)
                        return@setMethodCallHandler
                    }
                    try {
                        textToSpeech?.stop()
                        val hasCallPerm = ActivityCompat.checkSelfPermission(this, Manifest.permission.CALL_PHONE) == PackageManager.PERMISSION_GRANTED
                        val dialUri = Uri.parse("tel:$cleanPhone")
                        if (hasCallPerm) {
                            startActivity(Intent(Intent.ACTION_CALL, dialUri).apply { flags = Intent.FLAG_ACTIVITY_NEW_TASK })
                            result.success(mapOf("launched" to true, "method" to "ACTION_CALL", "bidirectionalAudioAvailable" to false))
                        } else {
                            startActivity(Intent(Intent.ACTION_DIAL, dialUri).apply { flags = Intent.FLAG_ACTIVITY_NEW_TASK })
                            result.success(mapOf("launched" to true, "method" to "ACTION_DIAL", "bidirectionalAudioAvailable" to false))
                        }
                    } catch (e: Exception) {
                        result.error("DIAL_ERROR", e.message, null)
                    }
                }
                "getCurrentLocation" -> {
                    // Honest location check: NEVER fabricates GPS coordinates when denied or unavailable.
                    try {
                        val fine = ActivityCompat.checkSelfPermission(this, Manifest.permission.ACCESS_FINE_LOCATION) == PackageManager.PERMISSION_GRANTED
                        val coarse = ActivityCompat.checkSelfPermission(this, Manifest.permission.ACCESS_COARSE_LOCATION) == PackageManager.PERMISSION_GRANTED
                        if (!fine && !coarse) {
                            result.success(mapOf("hasLocation" to false, "reason" to "LOCATION_PERMISSION_DENIED"))
                            return@setMethodCallHandler
                        }
                        val locationManager = getSystemService(Context.LOCATION_SERVICE) as LocationManager
                        var bestLocation: Location? = null
                        for (provider in locationManager.getProviders(true)) {
                            val loc = locationManager.getLastKnownLocation(provider) ?: continue
                            if (bestLocation == null || loc.accuracy < bestLocation.accuracy) {
                                bestLocation = loc
                            }
                        }
                        if (bestLocation != null) {
                            result.success(
                                mapOf(
                                    "hasLocation" to true,
                                    "latitude" to bestLocation.latitude,
                                    "longitude" to bestLocation.longitude,
                                    "accuracy" to bestLocation.accuracy.toDouble(),
                                    "provider" to (bestLocation.provider ?: "device_gps")
                                )
                            )
                        } else {
                            result.success(mapOf("hasLocation" to false, "reason" to "NO_GPS_FIX_AVAILABLE"))
                        }
                    } catch (e: Exception) {
                        result.error("LOCATION_ERROR", e.message, null)
                    }
                }
                "openWhatsApp" -> {
                    val phone = call.argument<String>("phone") ?: ""
                    val message = call.argument<String>("message") ?: ""
                    val cleanPhone = phone.replace(Regex("[^0-9]"), "")
                    try {
                        val encoded = Uri.encode(message)
                        val webUrl = if (cleanPhone.isNotEmpty()) {
                            "https://api.whatsapp.com/send?phone=$cleanPhone&text=$encoded"
                        } else {
                            "https://api.whatsapp.com/send?text=$encoded"
                        }
                        startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(webUrl)).apply { flags = Intent.FLAG_ACTIVITY_NEW_TASK })
                        result.success(true)
                    } catch (e: Exception) {
                        result.error("WHATSAPP_ERROR", e.message, null)
                    }
                }
                "openMaps" -> {
                    val lat = call.argument<Double>("latitude")
                    val lng = call.argument<Double>("longitude")
                    val label = call.argument<String>("label") ?: "Elder Location"
                    if (lat == null || lng == null) {
                        result.error("NO_COORDINATES", "No real GPS coordinates available to open Maps.", null)
                        return@setMethodCallHandler
                    }
                    try {
                        val uri = Uri.parse("geo:$lat,$lng?q=$lat,$lng(${Uri.encode(label)})")
                        startActivity(Intent(Intent.ACTION_VIEW, uri).apply { flags = Intent.FLAG_ACTIVITY_NEW_TASK })
                        result.success(true)
                    } catch (e: Exception) {
                        result.error("MAPS_ERROR", e.message, null)
                    }
                }
                "setDeviceAlarm" -> {
                    val hour = call.argument<Int>("hour") ?: 8
                    val minute = call.argument<Int>("minute") ?: 0
                    val message = call.argument<String>("message") ?: "SvaraPrana Medication Reminder"
                    try {
                        val alarmIntent = Intent(AlarmClock.ACTION_SET_ALARM).apply {
                            putExtra(AlarmClock.EXTRA_HOUR, hour)
                            putExtra(AlarmClock.EXTRA_MINUTES, minute)
                            putExtra(AlarmClock.EXTRA_MESSAGE, message)
                            putExtra(AlarmClock.EXTRA_SKIP_UI, false)
                            flags = Intent.FLAG_ACTIVITY_NEW_TASK
                        }
                        startActivity(alarmIntent)
                        result.success(true)
                    } catch (e: Exception) {
                        result.error("ALARM_ERROR", e.message, null)
                    }
                }
                else -> result.notImplemented()
            }
        }
    }

    private fun getOrCreateSecretKey(alias: String): SecretKey {
        val keyStore = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        if (!keyStore.containsAlias(alias)) {
            val keyGen = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore")
            val spec = KeyGenParameterSpec.Builder(
                alias,
                KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT
            )
                .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                .setKeySize(256)
                .build()
            keyGen.init(spec)
            return keyGen.generateKey()
        }
        val entry = keyStore.getEntry(alias, null) as KeyStore.SecretKeyEntry
        return entry.secretKey
    }

    private fun encryptString(plainText: String, alias: String): String {
        val secretKey = getOrCreateSecretKey(alias)
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.ENCRYPT_MODE, secretKey)
        val iv = cipher.iv
        val cipherText = cipher.doFinal(plainText.toByteArray(Charsets.UTF_8))
        val combined = ByteArray(iv.size + cipherText.size)
        System.arraycopy(iv, 0, combined, 0, iv.size)
        System.arraycopy(cipherText, 0, combined, iv.size, cipherText.size)
        return Base64.encodeToString(combined, Base64.NO_WRAP)
    }

    private fun decryptString(combinedBase64: String, alias: String): String {
        val combined = Base64.decode(combinedBase64, Base64.NO_WRAP)
        if (combined.size < 12) {
            throw IllegalArgumentException("Invalid encrypted payload size")
        }
        val iv = ByteArray(12)
        val cipherText = ByteArray(combined.size - 12)
        System.arraycopy(combined, 0, iv, 0, 12)
        System.arraycopy(combined, 12, cipherText, 0, cipherText.size)

        val secretKey = getOrCreateSecretKey(alias)
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        val spec = GCMParameterSpec(128, iv)
        cipher.init(Cipher.DECRYPT_MODE, secretKey, spec)
        val decrypted = cipher.doFinal(cipherText)
        return String(decrypted, Charsets.UTF_8)
    }
}
