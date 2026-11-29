import 'package:flutter/material.dart';

import 'models/care_models.dart';
import 'services/care_api_service.dart';
import 'services/native_bridge.dart';
import 'theme/svaraprana_theme.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const SvaraPranaApp());
}

/// SvaraPrana (स्वरप्राण) — Voice-First Eldercare Companion
/// Scaler × Wispr Flow Hackathon 2026
class SvaraPranaApp extends StatelessWidget {
  final CareApiService? apiService;
  final bool autoConnectBackend;

  const SvaraPranaApp({
    super.key,
    this.apiService,
    this.autoConnectBackend = true,
  });

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'SvaraPrana Care',
      debugShowCheckedModeBanner: false,
      theme: SvaraPranaTheme.buildTheme(),
      home: CareHomeScreen(
        apiService: apiService,
        autoConnectBackend: autoConnectBackend,
      ),
    );
  }
}

class CareHomeScreen extends StatefulWidget {
  final CareApiService? apiService;
  final bool autoConnectBackend;

  const CareHomeScreen({
    super.key,
    this.apiService,
    this.autoConnectBackend = true,
  });

  @override
  State<CareHomeScreen> createState() => _CareHomeScreenState();
}

class _CareHomeScreenState extends State<CareHomeScreen> {
  static const Map<String, String> _languages = {
    'kn': 'Kannada (ಕನ್ನಡ)',
    'ta': 'Tamil (தமிழ்)',
    'te': 'Telugu (తెలుగు)',
    'hi': 'Hindi (हिन्दी)',
    'en': 'English (India)',
  };

  late final CareApiService _api;
  final TextEditingController _utteranceController = TextEditingController();
  final TextEditingController _backendUrlController = TextEditingController();
  final TextEditingController _authUsernameController = TextEditingController();
  final TextEditingController _authPasswordController = TextEditingController();
  bool _enableServerAuth = false;
  bool _obscurePassword = true;
  String? _testConnectionStatus;
  bool _isTestingConnection = false;

  int _tabIndex = 0;
  bool _backendConnected = false;
  bool _isLoading = false;
  String? _connectionError;
  String _telephonyMode = 'VOICE_DEMO_MODE';
  bool _liveTelephonyAvailable = false;

  List<PatientProfile> _patients = const [
    PatientProfile(
      id: 'amma_savithri',
      name: 'Savithri Devi',
      relation: 'Mother (Amma)',
      age: 68,
      phone: '+919000000101',
      language: 'kn',
      city: 'Bengaluru, Karnataka',
      address: 'Demo Residence, Bengaluru',
      phoneType: 'Nokia 105 (2G Keypad)',
      consentVoice: true,
      consentTelemetry: true,
    ),
  ];
  String _activePatientId = 'amma_savithri';
  String _selectedLang = 'kn';
  String _caregiverLang = 'en';
  String _ttsEngineLabel = 'Voice: Offline Engine (checking status...)';
  int _speechSeq = 0;
  int _voiceTurnSeq = 0;
  bool _autoListenAfterSpeech = false;

  List<Map<String, dynamic>> _medications = [];
  List<Map<String, dynamic>> _reminders = [];
  List<Map<String, dynamic>> _refills = [];
  List<Map<String, dynamic>> _careCircle = [];
  List<Map<String, dynamic>> _escalations = [];
  List<Map<String, dynamic>> _adherenceLogs = [];
  Map<String, dynamic>? _caregiverFollowup;
  Map<String, dynamic>? _scheduleSummary;

  // Voice-First Session State
  String? _activeSessionId;
  bool _isListening = false;
  bool _isSpeaking = false;
  String _smartIndicatorState = 'Ready to listen';
  String _voiceStatusNote = 'Ready for voice check-in.';
  DateTime? _promptFinishedAt;
  DateTime? _speechEndAt;
  double? _eosToResultMs;
  Map<String, dynamic>? _lastTurnTimings;
  final List<VoiceTurnItem> _conversation = [];
  Map<String, dynamic>? _latestAcoustics;
  Map<String, dynamic>? _latestHesitation;
  Map<String, dynamic>? _latestAudioQuality;

  // Honest Location State (never fabricated)
  bool _hasDeviceGps = false;
  double? _gpsLat;
  double? _gpsLng;
  double? _gpsAccuracy;
  String _gpsNote = 'Location not acquired';

  PatientProfile get _activePatient => _patients.firstWhere(
    (p) => p.id == _activePatientId,
    orElse: () => _patients.first,
  );

  @override
  void initState() {
    super.initState();
    _api = widget.apiService ?? CareApiService();
    _backendUrlController.text = _api.baseUrl;
    _enableServerAuth = _api.authEnabled;
    _authUsernameController.text = _api.authUsername ?? '';
    _authPasswordController.text = _api.authPassword ?? '';

    _initCredentialsAndConnect();
    NativeBridge.setEventListener(_handleNativeEvent);
  }

  Future<void> _initCredentialsAndConnect() async {
    await _api.loadPersistedCredentials();
    if (mounted) {
      setState(() {
        _backendUrlController.text = _api.baseUrl;
        _enableServerAuth = _api.authEnabled;
        _authUsernameController.text = _api.authUsername ?? '';
        _authPasswordController.text = _api.authPassword ?? '';
      });
    }
    if (widget.autoConnectBackend) {
      _refreshAll();
    }
  }

  @override
  void dispose() {
    _speechSeq++;
    NativeBridge.setEventListener(null);
    NativeBridge.stopTts();
    NativeBridge.stopSpeechRecognition();
    _utteranceController.dispose();
    _backendUrlController.dispose();
    _authUsernameController.dispose();
    _authPasswordController.dispose();
    super.dispose();
  }

  void _handleNativeEvent(String method, Map<String, dynamic> args) {
    if (!mounted) return;
    switch (method) {
      case 'onTtsStart':
        setState(() {
          _isSpeaking = true;
          final prepMs = args['prepareMs'];
          final decMs = args['decodeWriteMs'];
          final eosToAudible =
              _speechEndAt != null
                  ? DateTime.now().difference(_speechEndAt!).inMilliseconds
                  : null;
          if (eosToAudible != null || prepMs != null) {
            _lastTurnTimings = {
              ...?_lastTurnTimings,
              if (decMs != null) 'decode_write_ms': decMs,
              if (prepMs != null) 'media_prepare_ms': prepMs,
              if (eosToAudible != null) 'eos_to_audible_ms': eosToAudible,
            };
          }
          _speechEndAt = null;
        });
        break;
      case 'onTtsDone':
        if (_isSpeaking) {
          _onTtsPlaybackCompleted(
            _speechSeq,
            'Voice prompt finished. Ready for reply.',
          );
        }
        break;
      case 'onTtsError':
        setState(() {
          _isSpeaking = false;
          _voiceStatusNote =
              'Native TTS error (${args['reason'] ?? 'UNKNOWN'}).';
        });
        break;
      case 'onSpeechBegin':
        setState(() {
          _smartIndicatorState = 'Speech detected';
          _voiceStatusNote = 'Speech detected...';
        });
        break;
      case 'onSpeechEnd':
        _speechEndAt = DateTime.now();
        setState(() {
          _smartIndicatorState = 'Processing';
          _voiceStatusNote = _localizedProcessingText(_selectedLang);
        });
        break;
      case 'onSpeechPartial':
        final partial = (args['transcript'] ?? '').toString();
        if (partial.isNotEmpty) {
          setState(() {
            _smartIndicatorState = 'Speech detected';
            _voiceStatusNote = 'Hearing: "$partial"';
          });
        }
        break;
      case 'onSpeechResult':
        final transcript = (args['transcript'] ?? '').toString();
        final confRaw = args['confidence'];
        final double? confidence = confRaw is num ? confRaw.toDouble() : null;
        final eosRaw = args['eosToResultMs'];
        _eosToResultMs = eosRaw is num ? eosRaw.toDouble() : null;
        _speechEndAt ??= DateTime.now();
        setState(() {
          _isListening = false;
          _smartIndicatorState = 'Processing';
          _voiceStatusNote = _localizedProcessingText(_selectedLang);
        });
        _submitVoiceTurnWithOptionalSample(
          transcript: transcript,
          asrConfidence: confidence,
        );
        break;
      case 'onSpeechError':
        final reason = (args['reason'] ?? 'UNKNOWN').toString();
        setState(() {
          _isListening = false;
          _smartIndicatorState =
              reason == 'PERMISSION_DENIED'
                  ? 'Microphone unavailable'
                  : (reason == 'SILENCE_TIMEOUT'
                      ? 'Waiting for elder to finish'
                      : 'Manual confirmation available');
          _voiceStatusNote = _friendlySpeechError(reason);
        });
        if (reason == 'SILENCE_TIMEOUT') {
          _submitVoiceTurnWithOptionalSample(transcript: '');
        }
        break;
    }
  }

  String _friendlySpeechError(String reason) {
    switch (reason) {
      case 'PERMISSION_DENIED':
        return 'Microphone permission denied. Please allow microphone access or use keypad/text input.';
      case 'SILENCE_TIMEOUT':
        return 'No speech detected. Sending gentle silence check...';
      case 'UNCLEAR_OR_NO_MATCH':
        return 'Could not hear clearly due to noise or unclear speech. Please retry or type below.';
      case 'NETWORK_ERROR':
        return 'Speech service network issue. You can retry or tap a keypad option below.';
      default:
        return 'Voice capture interrupted ($reason). Please retry or type your response.';
    }
  }

  Future<void> _refreshAll() async {
    setState(() {
      _isLoading = true;
      _connectionError = null;
    });
    try {
      final health = await _api.getHealth();
      final pList = await _api.listPatients();
      final patientsJson = (pList['patients'] as List?) ?? [];
      if (patientsJson.isNotEmpty) {
        _patients =
            patientsJson
                .map(
                  (e) => PatientProfile.fromJson(
                    Map<String, dynamic>.from(e as Map),
                  ),
                )
                .toList();
        if (!_patients.any((p) => p.id == _activePatientId)) {
          _activePatientId = _patients.first.id;
        }
      }
      final tel = Map<String, dynamic>.from(
        (health['telephony'] as Map?) ?? {},
      );
      _telephonyMode = (tel['active_mode'] ?? 'VOICE_DEMO_MODE').toString();
      _liveTelephonyAvailable = tel['live_telephony_available'] == true;
      Map<String, dynamic> tts = Map<String, dynamic>.from(
        (health['tts'] as Map?) ?? {},
      );
      if (tts.isEmpty) {
        try {
          tts = await _api.getTtsStatus();
        } catch (_) {}
      }
      _ttsEngineLabel = _formatTtsChip(tts);
      _selectedLang = _activePatient.language;
      _caregiverLang = _activePatient.caregiverLanguage;
      await _loadOverview();
      if (mounted) {
        setState(() {
          _backendConnected = true;
          _isLoading = false;
        });
      }
    } catch (e) {
      if (mounted) {
        setState(() {
          _backendConnected = false;
          _isLoading = false;
          if (e is ApiException) {
            _connectionError = e.message;
          } else {
            _connectionError =
                'Backend unreachable at ${_api.baseUrl}. Check URL and credentials in Settings.';
          }
        });
      }
    }
  }

  Future<void> _loadOverview() async {
    final ov = await _api.getOverview(_activePatientId);
    if (!mounted) return;
    setState(() {
      _medications = List<Map<String, dynamic>>.from(
        (ov['medications'] as List?)?.map(
              (e) => Map<String, dynamic>.from(e as Map),
            ) ??
            [],
      );
      _reminders = List<Map<String, dynamic>>.from(
        (ov['reminders'] as List?)?.map(
              (e) => Map<String, dynamic>.from(e as Map),
            ) ??
            [],
      );
      _refills = List<Map<String, dynamic>>.from(
        (ov['refill_requests'] as List?)?.map(
              (e) => Map<String, dynamic>.from(e as Map),
            ) ??
            [],
      );
      _careCircle = List<Map<String, dynamic>>.from(
        (ov['care_circle'] as List?)?.map(
              (e) => Map<String, dynamic>.from(e as Map),
            ) ??
            [],
      );
      _escalations = List<Map<String, dynamic>>.from(
        (ov['escalations'] as List?)?.map(
              (e) => Map<String, dynamic>.from(e as Map),
            ) ??
            [],
      );
      _adherenceLogs = List<Map<String, dynamic>>.from(
        (ov['adherence_logs'] as List?)?.map(
              (e) => Map<String, dynamic>.from(e as Map),
            ) ??
            [],
      );
      _caregiverFollowup =
          ov['caregiver_followup'] is Map
              ? Map<String, dynamic>.from(ov['caregiver_followup'] as Map)
              : null;
      _scheduleSummary =
          ov['schedule_summary'] is Map
              ? Map<String, dynamic>.from(ov['schedule_summary'] as Map)
              : null;
    });
  }

  String _localizedProcessingText(String lang) {
    switch (lang) {
      case 'kn':
        return 'ನಿಮ್ಮ ಉತ್ತರವನ್ನು ಪರಿಶೀಲಿಸಲಾಗುತ್ತಿದೆ…';
      case 'ta':
        return 'உங்கள் பதிலைச் சரிபார்க்கிறேன்…';
      case 'te':
        return 'మీ సమాధానాన్ని పరిశీలిస్తున్నాము…';
      case 'hi':
        return 'आपका उत्तर जाँचा जा रहा है…';
      default:
        return 'Processing your response…';
    }
  }

  String _caregiverUiText(String en, {String? kn, String? ta, String? te, String? hi}) {
    switch (_caregiverLang) {
      case 'kn':
        return kn ?? en;
      case 'ta':
        return ta ?? en;
      case 'te':
        return te ?? en;
      case 'hi':
        return hi ?? en;
      default:
        return en;
    }
  }

  String _localizedScheduleStatus(String status) {
    switch (status.toLowerCase()) {
      case 'due':
        return _caregiverUiText('Due now', kn: 'ಈಗ ಸಮಯವಾಗಿದೆ', ta: 'இப்போது நேரம்', te: 'ఇప్పుడు సమయం', hi: 'अभी समय है');
      case 'completed':
        return _caregiverUiText('Completed', kn: 'ಪೂರ್ಣಗೊಂಡಿದೆ', ta: 'முடிந்தது', te: 'పూర్తయింది', hi: 'पूर्ण');
      case 'overdue':
        return _caregiverUiText('Overdue', kn: 'ಸಮಯ ಮೀರಿದೆ', ta: 'தாமதம்', te: 'సమయం దాటింది', hi: 'समय बीत गया');
      case 'uncertain':
        return _caregiverUiText('Uncertain', kn: 'ಅನಿಶ್ಚಿತ', ta: 'உறுதியற்றது', te: 'సందేహం', hi: 'अनिश्चित');
      case 'not_taken':
        return _caregiverUiText('Not taken', kn: 'ತೆಗೆದುಕೊಂಡಿಲ್ಲ', ta: 'எடுக்கவில்லை', te: 'వేసుకోలేదు', hi: 'नहीं ली');
      default:
        return _caregiverUiText('Upcoming', kn: 'ಮುಂದಿದೆ', ta: 'அடுத்து வரும்', te: 'రాబోయేది', hi: 'आगामी');
    }
  }

  Color _scheduleBadgeBg(String status) {
    switch (status.toLowerCase()) {
      case 'completed':
      case 'due':
        return SvaraPranaTheme.sageSoft;
      case 'overdue':
        return const Color(0xFFF6E6E3);
      case 'uncertain':
      case 'not_taken':
        return SvaraPranaTheme.cautionSoft;
      default:
        return SvaraPranaTheme.canvas;
    }
  }

  Color _scheduleBadgeFg(String status) {
    switch (status.toLowerCase()) {
      case 'completed':
      case 'due':
        return SvaraPranaTheme.sageDark;
      case 'overdue':
        return SvaraPranaTheme.emergency;
      case 'uncertain':
      case 'not_taken':
        return SvaraPranaTheme.caution;
      default:
        return SvaraPranaTheme.inkSecondary;
    }
  }

  Widget _responsiveHeaderBar({
    required Widget title,
    required Widget action,
    double breakpoint = 410,
  }) {
    return LayoutBuilder(
      builder: (context, constraints) {
        final textScale = MediaQuery.textScalerOf(context).scale(1.0);
        final stacked = constraints.maxWidth < breakpoint || textScale > 1.1;
        if (stacked) {
          return Column(
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              title,
              const SizedBox(height: 10),
              Wrap(
                spacing: 8,
                runSpacing: 8,
                children: [action],
              ),
            ],
          );
        }
        return Row(
          mainAxisAlignment: MainAxisAlignment.spaceBetween,
          crossAxisAlignment: CrossAxisAlignment.center,
          children: [
            Expanded(child: title),
            const SizedBox(width: 12),
            Flexible(fit: FlexFit.loose, child: action),
          ],
        );
      },
    );
  }

  void _showSnack(String msg, {bool isError = false}) {
    if (!mounted) return;
    ScaffoldMessenger.of(context).clearSnackBars();
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(msg),
        backgroundColor:
            isError ? SvaraPranaTheme.emergency : SvaraPranaTheme.sageDark,
        behavior: SnackBarBehavior.floating,
      ),
    );
  }

  String _formatTtsChip(Map<String, dynamic> tts) {
    final sarvamActive =
        tts['sarvam_enabled'] == true && tts['sarvam_configured'] == true;
    final model =
        (tts['model'] ?? tts['default_model'] ?? 'VITS Rasa 13 + Kokoro-82M').toString();
    if (sarvamActive) {
      return 'Voice: Sarvam Bulbul ($model)';
    }
    if (tts['ready'] == true) {
      return 'Voice: Offline $model (5 Languages Ready)';
    }
    return 'Voice: Local Offline Engine · Matching Native Only';
  }

  String _caregiverHintText(String caregiverLang, String elderLang) {
    final elderLabel = _languages[elderLang] ?? elderLang;
    switch (caregiverLang) {
      case 'kn':
        return 'ಪೋಷಕರ UI ಭಾಷೆ: ಕನ್ನಡ • ಹಿರಿಯರ ಧ್ವನಿ ಭಾಷೆ: $elderLabel';
      case 'ta':
        return 'பராமரிப்பாளர் UI மொழி: தமிழ் • பெரியவர் குரல் மொழி: $elderLabel';
      case 'te':
        return 'సంరక్షకుని UI భాష: తెలుగు • పెద్దవారి వాయిస్ భాష: $elderLabel';
      case 'hi':
        return 'देखभालकर्ता UI भाषा: हिन्दी • बुजुर्ग की आवाज़ भाषा: $elderLabel';
      default:
        return 'Caregiver dashboard: English • Elder hears & speaks: $elderLabel';
    }
  }

  Future<void> _stopAllVoiceAudio({
    bool stopRecognition = true,
    bool cancelTurn = false,
  }) async {
    _speechSeq++;
    if (cancelTurn) {
      _voiceTurnSeq++;
    }
    await NativeBridge.stopTts();
    if (stopRecognition) {
      await NativeBridge.stopSpeechRecognition();
    }
    if (mounted) {
      setState(() {
        _isSpeaking = false;
        if (stopRecognition) _isListening = false;
        if (cancelTurn) {
          _isLoading = false;
          _smartIndicatorState = 'Ready to listen';
          _voiceStatusNote = 'Voice turn interrupted cleanly. Ready when you are.';
        }
      });
    }
    if (cancelTurn && _backendConnected && _activeSessionId != null) {
      try {
        await _api.sendVoiceTurn(
          _activeSessionId!,
          cancelled: true,
          language: _selectedLang,
          requestId: 'fl_cancel_${DateTime.now().millisecondsSinceEpoch}',
        );
      } catch (_) {}
    }
  }

  void _onTtsPlaybackCompleted(int seq, String statusMsg) {
    if (!mounted || seq != _speechSeq) return;
    setState(() {
      _isSpeaking = false;
      _smartIndicatorState = 'Ready to listen';
      _promptFinishedAt = DateTime.now();
      _voiceStatusNote = statusMsg;
    });
    if (_autoListenAfterSpeech && _activeSessionId != null && !_isListening) {
      _listenWithMicrophone();
    }
  }

  Future<void> _speakNativeFallback(
    int seq,
    String text,
    String lang,
    String reasonNote,
  ) async {
    if (!mounted || seq != _speechSeq) return;
    final nativeRes = await NativeBridge.speakNativeMatchingOnly(
      text,
      lang: lang,
      onDone:
          () => _onTtsPlaybackCompleted(
            seq,
            'Spoken via matching native $lang voice ($reasonNote).',
          ),
      onError: () {
        if (!mounted || seq != _speechSeq) return;
        setState(() {
          _isSpeaking = false;
          _promptFinishedAt = DateTime.now();
          _voiceStatusNote = 'Native $lang audio error ($reasonNote).';
        });
      },
    );
    if (!mounted || seq != _speechSeq) return;
    if (nativeRes['spoken'] == true) {
      setState(() {
        _ttsEngineLabel =
            'Voice: Native ${nativeRes['locale'] ?? lang} (Fallback)';
        _voiceStatusNote =
            'Speaking via native matching $lang voice ($reasonNote)...';
      });
    } else {
      final errDetail = (nativeRes['reason'] ?? reasonNote).toString();
      setState(() {
        _isSpeaking = false;
        _promptFinishedAt = DateTime.now();
        _ttsEngineLabel = 'Voice Unavailable ($lang) — No English Fallback';
        _voiceStatusNote =
            'Voice unavailable for ${_languages[lang] ?? lang}: $errDetail. Silent English fallback is disabled.';
      });
      _showSnack(
        'Audio unavailable in ${_languages[lang] ?? lang} ($errDetail). No English fallback used.',
        isError: true,
      );
    }
  }

  Future<void> _speakAssistantReply(
    String text,
    String lang, {
    Map<String, dynamic>? inlineTts,
  }) async {
    final clean = text.trim();
    if (clean.isEmpty) return;
    if (!_activePatient.consentVoice) {
      setState(
        () =>
            _voiceStatusNote =
                'Enable voice processing consent before speaking audio.',
      );
      return;
    }

    final int seq = ++_speechSeq;
    await NativeBridge.stopTts();
    if (NativeBridge.isAndroid) {
      await NativeBridge.stopSpeechRecognition();
    }
    if (!mounted || seq != _speechSeq) return;

    final hasInline =
        inlineTts != null &&
        inlineTts['ok'] == true &&
        (inlineTts['audio_base64'] ?? '').toString().isNotEmpty;

    setState(() {
      _isSpeaking = true;
      _isListening = false;
      _smartIndicatorState = 'Speaking';
      _voiceStatusNote =
          hasInline
              ? 'Playing ${_languages[lang] ?? lang} response...'
              : 'Synthesizing natural ${_languages[lang] ?? lang} voice...';
    });

    try {
      final res =
          hasInline
              ? inlineTts
              : await _api.synthesizeTts(
                text: clean,
                language: lang,
                patientId: _activePatientId,
                sessionId: _activeSessionId,
                pace: 0.92,
                codec: 'wav',
                isPersonalized: true,
              );
      if (!mounted || seq != _speechSeq) return;

      final b64 = (res['audio_base64'] ?? '').toString();
      if (b64.isEmpty) {
        await _speakNativeFallback(
          seq,
          clean,
          lang,
          'Empty audio returned by TTS',
        );
        return;
      }

      final codec = (res['codec'] ?? 'mp3').toString();
      final mimeType = (res['mime_type'] ?? 'audio/mpeg').toString();
      final provider = (res['provider'] ?? 'local_offline_tts').toString();
      final model = (res['model'] ?? 'VITS Rasa 13 + Kokoro-82M').toString();
      final speaker = (res['speaker'] ?? '').toString();
      final engineTag = provider == 'sarvam_bulbul' ? 'Sarvam $model' : model;

      setState(() {
        _ttsEngineLabel =
            'Voice: $engineTag${speaker.isNotEmpty ? ' ($speaker)' : ''}';
        _voiceStatusNote =
            'Speaking ${_languages[lang] ?? lang} via $engineTag...';
      });

      final partial = res['partial'] == true;
      final contToken = (res['continuation_token'] ?? '').toString();
      Future<Map<String, dynamic>?>? contFuture;
      if (partial && contToken.isNotEmpty) {
        contFuture = _api.fetchTtsContinuation(contToken);
      }

      final playRes = await NativeBridge.playBase64Audio(
        b64,
        codec: codec,
        mimeType: mimeType,
        onDone: () async {
          if (!mounted || seq != _speechSeq) return;
          if (contFuture != null) {
            final cont = await contFuture;
            if (!mounted || seq != _speechSeq) return;
            final cB64 = (cont?['audio_base64'] ?? '').toString();
            if (cont != null && cont['ok'] == true && cB64.isNotEmpty) {
              final cCodec = (cont['codec'] ?? codec).toString();
              final cMime = (cont['mime_type'] ?? mimeType).toString();
              final play2 = await NativeBridge.playBase64Audio(
                cB64,
                codec: cCodec,
                mimeType: cMime,
                onDone:
                    () => _onTtsPlaybackCompleted(
                      seq,
                      'Spoke ${_languages[lang] ?? lang} via $engineTag. Ready for reply.',
                    ),
                onError:
                    () => _onTtsPlaybackCompleted(
                      seq,
                      'Spoke ${_languages[lang] ?? lang} via $engineTag. Ready for reply.',
                    ),
              );
              if (play2['played'] == true) return;
            }
          }
          _onTtsPlaybackCompleted(
            seq,
            'Spoke ${_languages[lang] ?? lang} via $engineTag. Ready for reply.',
          );
        },
        onError: () async {
          if (!mounted || seq != _speechSeq) return;
          await _speakNativeFallback(
            seq,
            clean,
            lang,
            'Device audio playback failed or autoplay blocked',
          );
        },
      );
      if (!mounted || seq != _speechSeq) return;
      if (playRes['played'] != true) {
        await _speakNativeFallback(
          seq,
          clean,
          lang,
          (playRes['reason'] ?? 'Device audio player could not start')
              .toString(),
        );
      }
    } on ApiException catch (e) {
      if (!mounted || seq != _speechSeq) return;
      final code =
          (e.detailMap?['error_code'] ??
                  e.detailMap?['code'] ??
                  'TTS_HTTP_${e.statusCode}')
              .toString();
      final allowFallback = e.detailMap?['allow_native_fallback'] == true;
      if (e.statusCode == 403 &&
          (code == 'VOICE_CONSENT_REQUIRED' ||
              e.message.toLowerCase().contains('consent'))) {
        setState(() {
          _isSpeaking = false;
          _voiceStatusNote = e.message;
        });
        _showSnack(e.message, isError: true);
        return;
      }
      if (allowFallback) {
        await _speakNativeFallback(seq, clean, lang, '$code: ${e.message}');
      } else {
        setState(() {
          _isSpeaking = false;
          _promptFinishedAt = DateTime.now();
          _voiceStatusNote = 'TTS blocked ($code): ${e.message}';
        });
        _showSnack('TTS error: ${e.message}', isError: true);
      }
    } catch (e) {
      if (!mounted || seq != _speechSeq) return;
      await _speakNativeFallback(seq, clean, lang, 'TTS request failed: $e');
    }
  }

  Future<void> _switchElderLanguage(String newLang) async {
    setState(() {
      _selectedLang = newLang;
      _isSpeaking = false;
      _voiceStatusNote =
          'Switched elder voice language to ${_languages[newLang] ?? newLang}.';
    });
    await _stopAllVoiceAudio();
    if (!_backendConnected) return;
    try {
      await _api.updatePatientLanguages(
        _activePatientId,
        elderLanguage: newLang,
      );
      if (_activeSessionId != null) {
        final res = await _api.updateSessionLanguage(
          _activeSessionId!,
          newLang,
        );
        final greeting = (res['assistant_reply'] ?? '').toString();
        if (greeting.isNotEmpty && mounted) {
          setState(() {
            _conversation.add(
              VoiceTurnItem(
                role: 'assistant',
                text: greeting,
                language: newLang,
              ),
            );
            _promptFinishedAt = DateTime.now();
          });
          await _speakAssistantReply(greeting, newLang);
        }
      }
    } catch (e) {
      _showSnack(
        'Could not update elder language on backend: $e',
        isError: true,
      );
    }
  }

  Future<void> _switchCaregiverLanguage(String newLang) async {
    setState(() => _caregiverLang = newLang);
    if (!_backendConnected) return;
    try {
      await _api.updatePatientLanguages(
        _activePatientId,
        caregiverLanguage: newLang,
      );
    } catch (e) {
      _showSnack('Could not save caregiver UI language: $e', isError: true);
    }
  }

  Future<void> _startVoiceSession({bool viaTelephonyGateway = false}) async {
    if (!_activePatient.consentVoice) {
      _showSnack(
        'Enable voice processing consent before starting a check-in.',
        isError: true,
      );
      return;
    }
    await _stopAllVoiceAudio();
    setState(() {
      _isLoading = true;
      _conversation.clear();
      _latestAcoustics = null;
      _latestHesitation = null;
      _voiceStatusNote = 'Starting voice session...';
    });
    try {
      final res =
          viaTelephonyGateway
              ? await _api.initiateTelephonyCall(
                _activePatientId,
                language: _selectedLang,
              )
              : await _api.startVoiceSession(
                _activePatientId,
                language: _selectedLang,
                mode: 'VOICE_DEMO',
                includeTts: true,
                ttsCodec: 'wav',
              );

      final prompt =
          (res['assistant_reply'] ?? res['initial_prompt'] ?? '').toString();
      final modeLabel =
          (res['call_mode'] ?? res['mode'] ?? 'VOICE_DEMO').toString();
      final inlineTts =
          res['tts'] is Map ? Map<String, dynamic>.from(res['tts'] as Map) : null;
      setState(() {
        _activeSessionId = res['session_id']?.toString();
        if (res['schedule_summary'] is Map) {
          _scheduleSummary = Map<String, dynamic>.from(
            res['schedule_summary'] as Map,
          );
        }
        _conversation.add(
          VoiceTurnItem(
            role: 'assistant',
            text: prompt,
            language: _selectedLang,
          ),
        );
        _voiceStatusNote =
            res['is_live_cellular_call'] == true
                ? 'Live telephony call initiated ($modeLabel).'
                : 'Voice Demo Mode active. Tap "Speak Now" or respond below.';
        _promptFinishedAt = DateTime.now();
        _isLoading = false;
      });
      await _speakAssistantReply(prompt, _selectedLang, inlineTts: inlineTts);
    } catch (e) {
      setState(() {
        _isLoading = false;
        _voiceStatusNote = 'Could not start session: $e';
      });
      _showSnack('Failed to start voice session: $e', isError: true);
    }
  }

  Future<void> _listenWithMicrophone() async {
    if (_activeSessionId == null) {
      await _startVoiceSession();
      if (_activeSessionId == null) return;
    }
    // Support interruption / barge-in: stop assistant speech before capturing mic
    await _stopAllVoiceAudio(stopRecognition: false);

    if (!NativeBridge.isAndroid) {
      setState(() {
        _smartIndicatorState = 'Microphone unavailable';
        _voiceStatusNote =
            'Live microphone SpeechRecognizer runs on Android handsets or the Web app. Manual confirmation available via Key 1 / Key 2 below.';
      });
      return;
    }

    final granted = await NativeBridge.requestMicPermission();
    if (!granted) {
      setState(() {
        _smartIndicatorState = 'Microphone unavailable';
        _voiceStatusNote =
            'Microphone permission denied. Please grant permission or use text/keypad fallback.';
      });
      return;
    }

    final err = await NativeBridge.startSpeechRecognition(lang: _selectedLang);
    if (err != null) {
      setState(() {
        _smartIndicatorState = 'Manual confirmation available';
        _voiceStatusNote = 'Speech recognizer error: $err';
      });
    } else {
      setState(() {
        _isListening = true;
        _smartIndicatorState = 'Listening';
        _voiceStatusNote =
            'Listening in ${_languages[_selectedLang] ?? _selectedLang}...';
      });
    }
  }

  Future<void> _captureAcousticSampleAndAnalyze() async {
    if (!_activePatient.consentTelemetry) {
      _showSnack('Enable acoustic telemetry consent first.', isError: true);
      return;
    }
    if (!NativeBridge.isAndroid) {
      _showSnack(
        'Direct AudioRecord PCM capture runs on Android; use the Web app on desktop browsers.',
      );
      return;
    }
    final granted = await NativeBridge.requestMicPermission();
    if (!granted) {
      _showSnack('Microphone permission denied.', isError: true);
      return;
    }
    setState(
      () =>
          _voiceStatusNote = 'Capturing 2.5s temporary audio buffer in RAM...',
    );
    final cap = await NativeBridge.captureAcousticSample(durationMs: 2500);
    if (cap == null || cap['audioBase64'] == null) {
      setState(() => _voiceStatusNote = 'Could not capture microphone audio.');
      return;
    }
    if (_activeSessionId == null) {
      await _startVoiceSession();
    }
    await _submitVoiceTurnWithOptionalSample(
      transcript:
          _utteranceController.text.trim().isNotEmpty
              ? _utteranceController.text.trim()
              : null,
      audioBase64: cap['audioBase64']?.toString(),
      sampleRate: (cap['sampleRate'] as num?)?.toInt() ?? 16000,
    );
  }

  Future<void> _submitVoiceTurnWithOptionalSample({
    String? transcript,
    String? dtmfDigit,
    String? audioBase64,
    int sampleRate = 16000,
    double? asrConfidence,
  }) async {
    if (_activeSessionId == null) {
      await _startVoiceSession();
      if (_activeSessionId == null) return;
    }
    await _stopAllVoiceAudio(stopRecognition: false);
    final int myTurnSeq = ++_voiceTurnSeq;
    final String reqId =
        'fl_${myTurnSeq}_${DateTime.now().millisecondsSinceEpoch}';
    final latencyMs =
        _promptFinishedAt != null
            ? DateTime.now()
                .difference(_promptFinishedAt!)
                .inMilliseconds
                .toDouble()
                .clamp(0.0, 30000.0)
            : null;

    setState(() {
      _isLoading = true;
      _smartIndicatorState = 'Processing';
      _voiceStatusNote = _localizedProcessingText(_selectedLang);
    });
    final turnReqStart = DateTime.now();
    try {
      final res = await _api.sendVoiceTurn(
        _activeSessionId!,
        transcript: transcript,
        dtmfDigit: dtmfDigit,
        audioBase64: audioBase64,
        sampleRate: sampleRate,
        responseLatencyMs: latencyMs,
        language: _selectedLang,
        asrConfidence: asrConfidence,
        requestId: reqId,
        includeTts: true,
        ttsCodec: 'wav',
      );
      if (!mounted || myTurnSeq != _voiceTurnSeq) return;
      final nlu = Map<String, dynamic>.from((res['nlu'] as Map?) ?? {});
      final reply = (res['assistant_reply'] ?? '').toString();
      final replyLang = (res['reply_language'] ?? _selectedLang).toString();
      final inlineTts =
          res['tts'] is Map ? Map<String, dynamic>.from(res['tts'] as Map) : null;
      final srvTimings =
          res['timings_ms'] is Map
              ? Map<String, dynamic>.from(res['timings_ms'] as Map)
              : null;
      final turnRttMs = DateTime.now().difference(turnReqStart).inMilliseconds;
      final aq =
          res['audio_quality'] is Map
              ? Map<String, dynamic>.from(res['audio_quality'] as Map)
              : null;
      final sess =
          res['session'] is Map
              ? Map<String, dynamic>.from(res['session'] as Map)
              : null;
      final curStep = (sess?['current_step'] ?? '').toString();
      final userDisplay =
          (transcript != null && transcript.isNotEmpty)
              ? transcript
              : (dtmfDigit != null ? 'Keypad $dtmfDigit' : '(Silence)');

      String nextSmart = 'Ready to listen';
      if (aq != null && aq['primary_issue'] == 'EXCESSIVE_BACKGROUND_NOISE') {
        nextSmart = 'Background noise detected';
      } else if (curStep == 'MANUAL_FALLBACK_OFFERED' ||
          curStep == 'UNABLE_TO_COMPLETE') {
        nextSmart = 'Manual confirmation available';
      } else if (curStep == 'PENDING_CONFIRMATION' ||
          curStep == 'CLARIFICATION' ||
          nlu['needs_clarification'] == true) {
        nextSmart = 'Clarification required';
      }

      setState(() {
        _conversation.add(
          VoiceTurnItem(
            role: 'user',
            text: userDisplay,
            language: (nlu['detected_language'] ?? _selectedLang).toString(),
            intent: nlu['intent']?.toString(),
            latencyMs: latencyMs,
          ),
        );
        _conversation.add(
          VoiceTurnItem(role: 'assistant', text: reply, language: replyLang),
        );
        if (res['schedule_summary'] is Map) {
          _scheduleSummary = Map<String, dynamic>.from(
            res['schedule_summary'] as Map,
          );
        }
        _lastTurnTimings = {
          if (_eosToResultMs != null) 'eos_to_result_ms': _eosToResultMs!.round(),
          'turn_rtt_ms': turnRttMs,
          ...?srvTimings,
        };
        _latestAcoustics =
            res['acoustic_summary'] is Map
                ? Map<String, dynamic>.from(res['acoustic_summary'] as Map)
                : null;
        _latestHesitation =
            res['hesitation_assessment'] is Map
                ? Map<String, dynamic>.from(res['hesitation_assessment'] as Map)
                : null;
        _latestAudioQuality = aq;
        _smartIndicatorState = nextSmart;
        _voiceStatusNote = 'Intent: ${nlu['intent'] ?? 'PROCESSED'}';
        _utteranceController.clear();
        _isLoading = false;
      });
      // Refresh overview concurrently without delaying spoken playback!
      _loadOverview().catchError((_) {});
      if (!mounted || myTurnSeq != _voiceTurnSeq) return;
      await _speakAssistantReply(reply, replyLang, inlineTts: inlineTts);
    } catch (e) {
      if (!mounted || myTurnSeq != _voiceTurnSeq) return;
      setState(() {
        _isLoading = false;
        _smartIndicatorState = 'Manual confirmation available';
        _voiceStatusNote = 'Turn failed: $e';
      });
      _showSnack('Failed to process voice turn: $e', isError: true);
    }
  }

  Future<void> _acquireHonestGps() async {
    if (!NativeBridge.isAndroid) {
      setState(() {
        _hasDeviceGps = false;
        _gpsNote =
            'Live GPS hardware check requires an Android device; using registered address only.';
      });
      return;
    }
    final granted = await NativeBridge.requestLocationPermission();
    if (!granted) {
      setState(() {
        _hasDeviceGps = false;
        _gpsNote =
            'Location permission denied. Coordinates will NOT be fabricated.';
      });
      return;
    }
    final loc = await NativeBridge.getCurrentLocation();
    setState(() {
      if (loc['hasLocation'] == true) {
        _hasDeviceGps = true;
        _gpsLat = (loc['latitude'] as num?)?.toDouble();
        _gpsLng = (loc['longitude'] as num?)?.toDouble();
        _gpsAccuracy = (loc['accuracy'] as num?)?.toDouble();
        _gpsNote =
            'Device GPS acquired (±${_gpsAccuracy?.toStringAsFixed(0) ?? '?'}m)';
      } else {
        _hasDeviceGps = false;
        _gpsLat = null;
        _gpsLng = null;
        _gpsNote =
            'Device GPS unavailable (${loc['reason'] ?? 'no fix'}). Using registered address only.';
      }
    });
  }

  @override
  Widget build(BuildContext context) {
    final isWide = MediaQuery.of(context).size.width >= 820;

    return Scaffold(
      appBar: AppBar(
        title: Row(
          children: [
            ClipRRect(
              borderRadius: BorderRadius.circular(8),
              child: Image.asset(
                'assets/icons/icon-192.png',
                width: 32,
                height: 32,
                fit: BoxFit.cover,
                semanticLabel: 'SvaraPrana Voice of Care emblem',
              ),
            ),
            const SizedBox(width: 10),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text(
                    'SvaraPrana',
                    style: TextStyle(
                      fontFamily: 'CormorantGaramond',
                      fontSize: 22,
                      fontWeight: FontWeight.w600,
                      color: SvaraPranaTheme.cardPorcelain,
                    ),
                  ),
                  Text(
                    'Care that listens. • ${_activePatient.name} • ${_languages[_selectedLang] ?? _selectedLang}',
                    overflow: TextOverflow.ellipsis,
                    style: const TextStyle(
                      fontSize: 12,
                      color: SvaraPranaTheme.softSage,
                      fontWeight: FontWeight.w500,
                    ),
                  ),
                ],
              ),
            ),
          ],
        ),
        actions: [
          Padding(
            padding: const EdgeInsets.only(right: 12),
            child: Chip(
              backgroundColor:
                  _backendConnected
                      ? SvaraPranaTheme.softSage
                      : SvaraPranaTheme.cautionSoft,
              side: const BorderSide(
                color: SvaraPranaTheme.champagneGold,
                width: 0.8,
              ),
              label: Text(
                _backendConnected ? 'Connected' : 'Offline',
                style: TextStyle(
                  fontSize: 12,
                  fontWeight: FontWeight.w700,
                  color:
                      _backendConnected
                          ? SvaraPranaTheme.deepForest
                          : SvaraPranaTheme.caution,
                ),
              ),
            ),
          ),
        ],
      ),
      body: SafeArea(
        child: Row(
          children: [
            if (isWide)
              NavigationRail(
                backgroundColor: SvaraPranaTheme.deepForest,
                selectedIndex: _tabIndex,
                onDestinationSelected: (i) {
                  _stopAllVoiceAudio();
                  setState(() => _tabIndex = i);
                },
                labelType: NavigationRailLabelType.all,
                destinations: const [
                  NavigationRailDestination(
                    icon: Icon(Icons.mic_none, color: SvaraPranaTheme.softSage),
                    selectedIcon: Icon(
                      Icons.mic,
                      color: SvaraPranaTheme.deepForest,
                    ),
                    label: Text('Voice Care'),
                  ),
                  NavigationRailDestination(
                    icon: Icon(
                      Icons.medication_outlined,
                      color: SvaraPranaTheme.softSage,
                    ),
                    selectedIcon: Icon(
                      Icons.medication,
                      color: SvaraPranaTheme.deepForest,
                    ),
                    label: Text('Medications'),
                  ),
                  NavigationRailDestination(
                    icon: Icon(
                      Icons.health_and_safety_outlined,
                      color: SvaraPranaTheme.softSage,
                    ),
                    selectedIcon: Icon(
                      Icons.health_and_safety,
                      color: SvaraPranaTheme.deepForest,
                    ),
                    label: Text('Care & Safety'),
                  ),
                ],
              ),
            Expanded(
              child: Column(
                children: [
                  if (_connectionError != null)
                    Container(
                      width: double.infinity,
                      color: SvaraPranaTheme.cautionSoft,
                      padding: const EdgeInsets.symmetric(
                        horizontal: 16,
                        vertical: 10,
                      ),
                      child: Row(
                        children: [
                          const Icon(
                            Icons.cloud_off,
                            size: 18,
                            color: SvaraPranaTheme.caution,
                          ),
                          const SizedBox(width: 10),
                          Expanded(
                            child: Text(
                              _connectionError!,
                              style: const TextStyle(
                                fontSize: 12.5,
                                color: SvaraPranaTheme.inkPrimary,
                              ),
                            ),
                          ),
                          TextButton(
                            onPressed: _refreshAll,
                            child: const Text('Retry'),
                          ),
                        ],
                      ),
                    ),
                  Expanded(
                    child: IndexedStack(
                      index: _tabIndex,
                      children: [
                        _buildVoiceCareTab(),
                        _buildMedicationsTab(),
                        _buildSafetyPrivacyTab(),
                      ],
                    ),
                  ),
                ],
              ),
            ),
          ],
        ),
      ),
      bottomNavigationBar:
          isWide
              ? null
              : NavigationBar(
                backgroundColor: SvaraPranaTheme.surface,
                indicatorColor: SvaraPranaTheme.sageSoft,
                selectedIndex: _tabIndex,
                onDestinationSelected: (i) {
                  _stopAllVoiceAudio();
                  setState(() => _tabIndex = i);
                },
                destinations: [
                  NavigationDestination(
                    icon: const Icon(Icons.mic_none),
                    selectedIcon: const Icon(Icons.mic),
                    label: _caregiverUiText('Voice Care', kn: 'ಧ್ವನಿ ಆರೈಕೆ', ta: 'குரல் பராமரிப்பு', te: 'వాయిస్ కేర్', hi: 'वॉइस देखभाल'),
                  ),
                  NavigationDestination(
                    icon: const Icon(Icons.medication_outlined),
                    selectedIcon: const Icon(Icons.medication),
                    label: _caregiverUiText('Medications', kn: 'ಔಷಧಿಗಳು', ta: 'மருந்துகள்', te: 'మందులు', hi: 'दवाइयाँ'),
                  ),
                  NavigationDestination(
                    icon: const Icon(Icons.health_and_safety_outlined),
                    selectedIcon: const Icon(Icons.health_and_safety),
                    label: _caregiverUiText('Care & Safety', kn: 'ಆರೈಕೆ ಸುರಕ್ಷತೆ', ta: 'பாதுகாப்பு', te: 'భద్రత', hi: 'सुरक्षा'),
                  ),
                ],
              ),
    );
  }

  String _greetingPrefix(String lang) {
    final h = DateTime.now().hour;
    switch (lang) {
      case 'kn':
        return h < 12 ? 'ಶುಭೋದಯ' : (h < 17 ? 'ಶುಭ ಮಧ್ಯಾಹ್ನ' : 'ಶುಭ ಸಂಜೆ');
      case 'ta':
        return h < 12
            ? 'காலை வணக்கம்'
            : (h < 17 ? 'மதிய வணக்கம்' : 'மாலை வணக்கம்');
      case 'te':
        return h < 12
            ? 'శుభోదయం'
            : (h < 17 ? 'శుభ మధ్యాహ్నం' : 'శుభ సాయంత్రం');
      case 'hi':
        return h < 12 ? 'सुप्रभात' : (h < 17 ? 'नमस्कार' : 'शुभ संध्या');
      default:
        return h < 12
            ? 'Good morning'
            : (h < 17 ? 'Good afternoon' : 'Good evening');
    }
  }

  // ---------------------------------------------------------------------------
  // TAB 1: VOICE-FIRST COMPANION & ACOUSTIC TELEMETRY
  // ---------------------------------------------------------------------------
  Widget _buildVoiceCareTab() {
    final p = _activePatient;
    final takenCount = _medications.where((m) => m['taken_today'] == true).length;
    final totalCount = _medications.length;
    return SingleChildScrollView(
      padding: const EdgeInsets.all(16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
        // Quiet Luxury Time-Aware Sanctuary Hero Banner
        Container(
          padding: const EdgeInsets.all(18),
          decoration: BoxDecoration(
            color: SvaraPranaTheme.deepForest,
            borderRadius: BorderRadius.circular(20),
            border: Border.all(
              color: SvaraPranaTheme.champagneGold.withValues(alpha: 0.45),
            ),
          ),
          child: Row(
            children: [
              Expanded(
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      '${_greetingPrefix(_caregiverLang)}, ${p.name}',
                      style: const TextStyle(
                        fontFamily: 'PlayfairDisplay',
                        fontSize: 22,
                        fontWeight: FontWeight.w600,
                        color: SvaraPranaTheme.cardPorcelain,
                      ),
                    ),
                    const SizedBox(height: 6),
                    Text(
                      totalCount > 0
                          ? '$takenCount of $totalCount daily medications verified today'
                          : 'Ready for today’s multilingual voice check-in',
                      style: const TextStyle(
                        fontSize: 13.5,
                        color: SvaraPranaTheme.softSage,
                      ),
                    ),
                  ],
                ),
              ),
              const SizedBox(width: 12),
              Container(
                width: 48,
                height: 48,
                decoration: BoxDecoration(
                  shape: BoxShape.circle,
                  color: SvaraPranaTheme.deepForestDark,
                  border: Border.all(
                    color: SvaraPranaTheme.champagneGold,
                    width: 1.5,
                  ),
                ),
                child: Icon(
                  _isListening ? Icons.hearing : Icons.mic,
                  color: SvaraPranaTheme.cardPorcelain,
                ),
              ),
            ],
          ),
        ),
        const SizedBox(height: 16),

        // Profile & Language Header Card
        Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                LayoutBuilder(
                  builder: (context, constraints) {
                    final textScale = MediaQuery.textScalerOf(context).scale(1.0);
                    final profileField = DropdownButtonFormField<String>(
                      isExpanded: true,
                      initialValue: _activePatientId,
                      decoration: const InputDecoration(
                        labelText: 'Active Care Profile',
                      ),
                      items:
                          _patients
                              .map(
                                (pt) => DropdownMenuItem(
                                  value: pt.id,
                                  child: Text(
                                    '${pt.name} (${pt.relation})',
                                    overflow: TextOverflow.ellipsis,
                                  ),
                                ),
                              )
                              .toList(),
                      onChanged: (val) {
                        if (val == null) return;
                        _stopAllVoiceAudio();
                        setState(() {
                          _activePatientId = val;
                          _selectedLang = _activePatient.language;
                          _caregiverLang = _activePatient.caregiverLanguage;
                          _activeSessionId = null;
                          _conversation.clear();
                        });
                        if (_backendConnected) _loadOverview();
                      },
                    );
                    final elderLangField = DropdownButtonFormField<String>(
                      key: ValueKey('elder_lang_$_selectedLang'),
                      isExpanded: true,
                      initialValue: _selectedLang,
                      decoration: const InputDecoration(
                        labelText: 'Elder Voice Language',
                      ),
                      items:
                          _languages.entries
                              .map(
                                (e) => DropdownMenuItem(
                                  value: e.key,
                                  child: Text(
                                    e.value,
                                    overflow: TextOverflow.ellipsis,
                                  ),
                                ),
                              )
                              .toList(),
                      onChanged: (val) {
                        if (val != null && val != _selectedLang) {
                          _switchElderLanguage(val);
                        }
                      },
                    );
                    if (constraints.maxWidth < 460 || textScale > 1.15) {
                      return Column(
                        crossAxisAlignment: CrossAxisAlignment.stretch,
                        children: [
                          profileField,
                          const SizedBox(height: 10),
                          elderLangField,
                        ],
                      );
                    }
                    return Row(
                      children: [
                        Expanded(child: profileField),
                        const SizedBox(width: 12),
                        Expanded(child: elderLangField),
                      ],
                    );
                  },
                ),
                const SizedBox(height: 10),
                DropdownButtonFormField<String>(
                  key: ValueKey('caregiver_lang_$_caregiverLang'),
                  isExpanded: true,
                  initialValue: _caregiverLang,
                  decoration: const InputDecoration(
                    labelText: 'Caregiver Dashboard Language (Independent)',
                  ),
                  items:
                      _languages.entries
                          .map(
                            (e) => DropdownMenuItem(
                              value: e.key,
                              child: Text(
                                e.value,
                                overflow: TextOverflow.ellipsis,
                              ),
                            ),
                          )
                          .toList(),
                  onChanged: (val) {
                    if (val != null && val != _caregiverLang) {
                      _switchCaregiverLanguage(val);
                    }
                  },
                ),
                const SizedBox(height: 6),
                Text(
                  _caregiverHintText(_caregiverLang, _selectedLang),
                  style: const TextStyle(
                    fontSize: 12.5,
                    color: SvaraPranaTheme.inkSecondary,
                  ),
                ),
                const SizedBox(height: 12),
                Wrap(
                  spacing: 8,
                  runSpacing: 8,
                  children: [
                    Chip(
                      backgroundColor: SvaraPranaTheme.sageSoft,
                      side: BorderSide.none,
                      label: Text(
                        _ttsEngineLabel,
                        style: const TextStyle(
                          fontSize: 12,
                          color: SvaraPranaTheme.sageDark,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ),
                    FilterChip(
                      selected: _autoListenAfterSpeech,
                      label: const Text(
                        'Auto-listen after AI speech',
                        style: TextStyle(fontSize: 12),
                      ),
                      onSelected:
                          (val) => setState(() => _autoListenAfterSpeech = val),
                    ),
                    Chip(
                      backgroundColor: SvaraPranaTheme.sageSoft,
                      side: BorderSide.none,
                      label: Text(
                        _liveTelephonyAvailable
                            ? 'Telephony Ready: $_telephonyMode'
                            : 'Mode: Live Microphone Voice Demo (Telephony keys not set)',
                        style: const TextStyle(
                          fontSize: 12,
                          color: SvaraPranaTheme.sageDark,
                          fontWeight: FontWeight.w600,
                        ),
                      ),
                    ),
                    if (!p.consentVoice)
                      ActionChip(
                        backgroundColor: SvaraPranaTheme.cautionSoft,
                        label: const Text(
                          'Voice consent disabled — Tap to enable',
                          style: TextStyle(fontSize: 12),
                        ),
                        onPressed:
                            () => _toggleConsent(true, p.consentTelemetry),
                      ),
                  ],
                ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 16),

        // Primary Voice Check-In Workspace
        Card(
          child: Padding(
            padding: const EdgeInsets.all(18),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                _responsiveHeaderBar(
                  breakpoint: 400,
                  title: const Text(
                    'Voice Check-In Companion',
                    style: TextStyle(
                      fontSize: 17,
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                  action: Chip(
                    backgroundColor: SvaraPranaTheme.sageSoft,
                    side: BorderSide.none,
                    label: Text(
                      _smartIndicatorState,
                      style: const TextStyle(
                        fontSize: 12,
                        fontWeight: FontWeight.w600,
                        color: SvaraPranaTheme.sageDark,
                      ),
                    ),
                  ),
                ),
                const SizedBox(height: 6),
                Text(
                  _voiceStatusNote,
                  style: const TextStyle(
                    fontSize: 13.5,
                    color: SvaraPranaTheme.inkSecondary,
                  ),
                ),
                if (_scheduleSummary != null) ...[
                  const SizedBox(height: 8),
                  _buildRoutineContextBanner(_scheduleSummary!),
                ],
                if (_lastTurnTimings != null) ...[
                  const SizedBox(height: 6),
                  Text(
                    'Pipeline latency: Backend ${_lastTurnTimings!['backend_total_ms'] ?? '?'} ms'
                    '${_lastTurnTimings!['tts_ms'] != null ? ' (TTS ${_lastTurnTimings!['tts_ms']} ms)' : ''}'
                    '${_lastTurnTimings!['eos_to_audible_ms'] != null ? ' • Total EOS→Audio ${_lastTurnTimings!['eos_to_audible_ms']} ms' : ''}',
                    style: const TextStyle(
                      fontSize: 12,
                      color: SvaraPranaTheme.sageDark,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ],
                if (_latestAudioQuality != null &&
                    _latestAudioQuality!['primary_issue'] != null &&
                    _latestAudioQuality!['primary_issue'] != 'OK') ...[
                  const SizedBox(height: 8),
                  Container(
                    width: double.infinity,
                    padding: const EdgeInsets.all(10),
                    decoration: BoxDecoration(
                      color: SvaraPranaTheme.cautionSoft,
                      borderRadius: BorderRadius.circular(8),
                    ),
                    child: Text(
                      (_latestAudioQuality!['localized_message'] ??
                              _latestAudioQuality!['retry_reason'] ??
                              _latestAudioQuality!['primary_issue'])
                          .toString(),
                      style: const TextStyle(
                        fontSize: 12.5,
                        color: SvaraPranaTheme.caution,
                      ),
                    ),
                  ),
                ],
                const SizedBox(height: 16),
                Center(
                  child: GestureDetector(
                    onTap: _isLoading ? null : _listenWithMicrophone,
                    child: AnimatedContainer(
                      duration: const Duration(milliseconds: 200),
                      width: 136,
                      height: 136,
                      decoration: BoxDecoration(
                        shape: BoxShape.circle,
                        border: Border.all(
                          color:
                              _isListening
                                  ? SvaraPranaTheme.champagneGold
                                  : SvaraPranaTheme.champagneGold.withValues(
                                    alpha: 0.45,
                                  ),
                          width: _isListening ? 2.5 : 1.2,
                        ),
                      ),
                      padding: const EdgeInsets.all(10),
                      child: Container(
                        decoration: BoxDecoration(
                          shape: BoxShape.circle,
                          color: SvaraPranaTheme.deepForest,
                          border: Border.all(
                            color: SvaraPranaTheme.champagneGold,
                            width: 1.8,
                          ),
                        ),
                        child: Column(
                          mainAxisAlignment: MainAxisAlignment.center,
                          children: [
                            Icon(
                              _isListening
                                  ? Icons.hearing
                                  : (_isSpeaking
                                      ? Icons.graphic_eq
                                      : Icons.mic_none_rounded),
                              size: 34,
                              color: SvaraPranaTheme.cardPorcelain,
                            ),
                            const SizedBox(height: 4),
                            Text(
                              _isListening ? 'LISTENING' : 'TAP TO SPEAK',
                              style: const TextStyle(
                                fontSize: 10.5,
                                fontWeight: FontWeight.w700,
                                letterSpacing: 0.8,
                                color: SvaraPranaTheme.softSage,
                              ),
                            ),
                          ],
                        ),
                      ),
                    ),
                  ),
                ),
                const SizedBox(height: 16),
                Wrap(
                  spacing: 10,
                  runSpacing: 10,
                  children: [
                    FilledButton.icon(
                      style: FilledButton.styleFrom(
                        backgroundColor: SvaraPranaTheme.sage,
                      ),
                      onPressed: _isLoading ? null : () => _startVoiceSession(),
                      icon: const Icon(Icons.play_circle_outline),
                      label: Text(
                        _activeSessionId == null
                            ? 'Start Voice Check-In'
                            : 'Restart Check-In',
                      ),
                    ),
                    OutlinedButton.icon(
                      onPressed: _isLoading ? null : _listenWithMicrophone,
                      icon: Icon(_isListening ? Icons.hearing : Icons.mic),
                      label: Text(_isListening ? 'Listening...' : 'Speak Now'),
                    ),
                    if (_isSpeaking || _isListening || _isLoading)
                      OutlinedButton.icon(
                        onPressed:
                            () => _stopAllVoiceAudio(
                              stopRecognition: true,
                              cancelTurn: true,
                            ),
                        icon: const Icon(Icons.stop_circle_outlined),
                        label: const Text('Stop / Interrupt'),
                      ),
                    OutlinedButton.icon(
                      onPressed:
                          _isLoading ? null : _captureAcousticSampleAndAnalyze,
                      icon: const Icon(Icons.graphic_eq),
                      label: const Text('Capture Acoustic Sample'),
                    ),
                    if (_liveTelephonyAvailable)
                      OutlinedButton.icon(
                        onPressed:
                            _isLoading
                                ? null
                                : () => _startVoiceSession(
                                  viaTelephonyGateway: true,
                                ),
                        icon: const Icon(Icons.call_outlined),
                        label: const Text('Place Telephony Call'),
                      ),
                  ],
                ),
                const SizedBox(height: 16),

                // Live Conversation Feed
                Container(
                  constraints: const BoxConstraints(
                    minHeight: 150,
                    maxHeight: 280,
                  ),
                  padding: const EdgeInsets.all(12),
                  decoration: BoxDecoration(
                    color: SvaraPranaTheme.canvas,
                    borderRadius: BorderRadius.circular(10),
                    border: Border.all(color: SvaraPranaTheme.border),
                  ),
                  child:
                      _conversation.isEmpty
                          ? const Center(
                            child: Text(
                              'Tap "Start Voice Check-In" to begin a multilingual voice conversation.',
                              style: TextStyle(
                                color: SvaraPranaTheme.inkSecondary,
                              ),
                              textAlign: TextAlign.center,
                            ),
                          )
                          : ListView.separated(
                            shrinkWrap: true,
                            itemCount: _conversation.length,
                            separatorBuilder:
                                (_, __) => const SizedBox(height: 10),
                            itemBuilder: (_, idx) {
                              final t = _conversation[idx];
                              final isUser = t.role == 'user';
                              return Align(
                                alignment:
                                    isUser
                                        ? Alignment.centerRight
                                        : Alignment.centerLeft,
                                child: Container(
                                  padding: const EdgeInsets.all(12),
                                  decoration: BoxDecoration(
                                    color:
                                        isUser
                                            ? SvaraPranaTheme.sageSoft
                                            : SvaraPranaTheme.surface,
                                    borderRadius: BorderRadius.circular(10),
                                    border: Border.all(
                                      color: SvaraPranaTheme.border,
                                    ),
                                  ),
                                  child: Column(
                                    crossAxisAlignment:
                                        CrossAxisAlignment.start,
                                    children: [
                                      Text(
                                        isUser
                                            ? 'Elder (${t.language.toUpperCase()}${t.intent != null ? ' • ${t.intent}' : ''})'
                                            : 'SvaraPrana (${t.language.toUpperCase()})',
                                        style: const TextStyle(
                                          fontSize: 11.5,
                                          fontWeight: FontWeight.w600,
                                          color: SvaraPranaTheme.inkSecondary,
                                        ),
                                      ),
                                      const SizedBox(height: 4),
                                      Text(
                                        t.text,
                                        style: const TextStyle(fontSize: 14.5),
                                      ),
                                    ],
                                  ),
                                ),
                              );
                            },
                          ),
                ),
                const SizedBox(height: 14),

                // Spoken / Fallback Text + Keypad Input
                Row(
                  children: [
                    Expanded(
                      child: TextField(
                        controller: _utteranceController,
                        decoration: const InputDecoration(
                          labelText: 'Spoken / Mixed-Language Input',
                          hintText:
                              'e.g. "Haan BP tablet tagonde" or "I skipped evening calcium"',
                        ),
                        onSubmitted:
                            (val) => _submitVoiceTurnWithOptionalSample(
                              transcript: val.trim(),
                            ),
                      ),
                    ),
                    const SizedBox(width: 8),
                    FilledButton(
                      style: FilledButton.styleFrom(
                        backgroundColor: SvaraPranaTheme.sage,
                      ),
                      onPressed:
                          _isLoading
                              ? null
                              : () => _submitVoiceTurnWithOptionalSample(
                                transcript: _utteranceController.text.trim(),
                              ),
                      child: const Text('Send'),
                    ),
                  ],
                ),
                const SizedBox(height: 10),
                Wrap(
                  spacing: 8,
                  runSpacing: 8,
                  children: [
                    OutlinedButton(
                      onPressed:
                          _isLoading
                              ? null
                              : () => _submitVoiceTurnWithOptionalSample(
                                dtmfDigit: '1',
                              ),
                      child: const Text('Keypad 1: Taken'),
                    ),
                    OutlinedButton(
                      onPressed:
                          _isLoading
                              ? null
                              : () => _submitVoiceTurnWithOptionalSample(
                                dtmfDigit: '2',
                              ),
                      child: const Text('Keypad 2: Not Taken'),
                    ),
                    OutlinedButton(
                      onPressed:
                          _isLoading
                              ? null
                              : () => _submitVoiceTurnWithOptionalSample(
                                transcript: '',
                              ),
                      child: const Text('Simulate Silence Retry'),
                    ),
                    OutlinedButton(
                      style: OutlinedButton.styleFrom(
                        foregroundColor: SvaraPranaTheme.emergency,
                      ),
                      onPressed:
                          _isLoading
                              ? null
                              : () => _submitVoiceTurnWithOptionalSample(
                                dtmfDigit: '9',
                              ),
                      child: const Text('Urgent Help (9)'),
                    ),
                  ],
                ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 16),

        // Genuine Acoustic Metrics Card (only displays real measured features)
        Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text(
                  'Measured Acoustic Signals (Ephemeral RAM)',
                  style: TextStyle(fontSize: 16, fontWeight: FontWeight.w700),
                ),
                const SizedBox(height: 6),
                if (_latestAcoustics == null)
                  const Text(
                    'No audio sample processed yet. Capture a microphone sample during a voice turn to view measured pitch, energy, pause duration, and signal quality.',
                    style: TextStyle(
                      fontSize: 13.5,
                      color: SvaraPranaTheme.inkSecondary,
                    ),
                  )
                else ...[
                  Wrap(
                    spacing: 16,
                    runSpacing: 10,
                    children: [
                      _metricChip(
                        'Signal Quality',
                        '${_latestAcoustics!['signal_quality']}',
                      ),
                      _metricChip(
                        'F0 Pitch',
                        _latestAcoustics!['f0_hz'] != null
                            ? '${_latestAcoustics!['f0_hz']} Hz'
                            : 'N/A',
                      ),
                      _metricChip(
                        'Pitch Var',
                        _latestAcoustics!['f0_std_hz'] != null
                            ? '${_latestAcoustics!['f0_std_hz']} Hz'
                            : 'N/A',
                      ),
                      _metricChip(
                        'Energy',
                        '${_latestAcoustics!['energy_dbfs']} dBFS',
                      ),
                      _metricChip(
                        'Pause Gap',
                        '${_latestAcoustics!['pause_duration_ms']} ms',
                      ),
                      _metricChip('SNR', '${_latestAcoustics!['snr_db']} dB'),
                      _metricChip(
                        'Jitter',
                        _latestAcoustics!['jitter_pct'] != null
                            ? '${_latestAcoustics!['jitter_pct']}%'
                            : 'N/A (signal gate)',
                      ),
                    ],
                  ),
                  if (_latestHesitation != null) ...[
                    const SizedBox(height: 10),
                    Text(
                      'Follow-up status: ${_latestHesitation!['status']} — ${_latestHesitation!['recommended_action']}',
                      style: const TextStyle(
                        fontSize: 13,
                        color: SvaraPranaTheme.inkSecondary,
                      ),
                    ),
                  ],
                  const SizedBox(height: 6),
                  Text(
                    _latestAcoustics!['ram_destruction']?['dpdp_compliant'] ==
                            true
                        ? 'Audio buffer cleared after signal check (recordings not retained)'
                        : 'Audio check completed locally',
                    style: const TextStyle(
                      fontSize: 12,
                      color: SvaraPranaTheme.sageDark,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ],
              ],
            ),
          ),
        ),
      ],
      ),
    );
  }

  Widget _metricChip(String label, String value) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
      decoration: BoxDecoration(
        color: SvaraPranaTheme.canvas,
        borderRadius: BorderRadius.circular(8),
        border: Border.all(color: SvaraPranaTheme.border),
      ),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            label,
            style: const TextStyle(
              fontSize: 11.5,
              color: SvaraPranaTheme.inkSecondary,
            ),
          ),
          Text(
            value,
            style: const TextStyle(fontSize: 14, fontWeight: FontWeight.w700),
          ),
        ],
      ),
    );
  }

  Widget _buildRoutineContextBanner(Map<String, dynamic> sched) {
    final dueList = (sched['due_occurrences'] as List?) ?? const [];
    final overdueList = (sched['overdue_occurrences'] as List?) ?? const [];
    final nextSched = sched['next_scheduled'] is Map ? Map<String, dynamic>.from(sched['next_scheduled'] as Map) : null;
    final activeRoutine = (sched['active_routine'] ?? '').toString();
    final localTime = (sched['local_time'] ?? '').toString();
    final tz = (sched['timezone'] ?? 'Asia/Kolkata').toString();

    String msg;
    Color bg = SvaraPranaTheme.canvas;
    Color borderCol = SvaraPranaTheme.border;
    Color txtCol = SvaraPranaTheme.inkPrimary;
    if (dueList.isNotEmpty) {
      final first = Map<String, dynamic>.from(dueList.first as Map);
      msg = '${activeRoutine.isNotEmpty ? "$activeRoutine routine due" : "Due now"} ($localTime $tz): ${first['medication_name']} at ${first['scheduled_time']}.';
      bg = SvaraPranaTheme.sageSoft;
      txtCol = SvaraPranaTheme.sageDark;
    } else if (overdueList.isNotEmpty) {
      final firstOv = Map<String, dynamic>.from(overdueList.first as Map);
      msg = 'Overdue (${firstOv['slot']} ${firstOv['scheduled_time']}): ${firstOv['medication_name']} (never double-dose).${nextSched != null ? " Next: ${nextSched['medication_name']} at ${nextSched['scheduled_time']}." : ""}';
      bg = SvaraPranaTheme.cautionSoft;
      txtCol = SvaraPranaTheme.caution;
    } else if (nextSched != null) {
      msg = 'No dose due right now ($localTime $tz). Next scheduled: ${nextSched['medication_name']} at ${nextSched['scheduled_time']} (${nextSched['slot']}).';
    } else {
      msg = 'No remaining scheduled doses due today ($localTime $tz).';
      bg = SvaraPranaTheme.sageSoft;
      txtCol = SvaraPranaTheme.sageDark;
    }

    return Container(
      width: double.infinity,
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
      decoration: BoxDecoration(
        color: bg,
        borderRadius: BorderRadius.circular(10),
        border: Border.all(color: borderCol),
      ),
      child: Text(
        msg,
        style: TextStyle(fontSize: 13, fontWeight: FontWeight.w600, color: txtCol),
      ),
    );
  }

  // ---------------------------------------------------------------------------
  // TAB 2: MEDICATIONS, REMINDERS & JAN AUSHADHI REFILL APPROVAL
  // ---------------------------------------------------------------------------
  Widget _buildMedicationsTab() {
    final cfCounts =
        _caregiverFollowup?['counts'] is Map
            ? Map<String, dynamic>.from(_caregiverFollowup!['counts'] as Map)
            : <String, dynamic>{};
    final cfReasons =
        (_caregiverFollowup?['followup_reasons'] as List?)
            ?.map((e) => e.toString())
            .toList() ??
        const <String>[];

    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        if (_caregiverFollowup != null) ...[
          Card(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text(
                    'Caregiver Follow-Up Intelligence',
                    style: TextStyle(fontSize: 16, fontWeight: FontWeight.w700),
                  ),
                  const SizedBox(height: 6),
                  Wrap(
                    spacing: 8,
                    runSpacing: 8,
                    children: [
                      _metricChip(
                        'Confirmed taken',
                        '${cfCounts['CONFIRMED_TAKEN'] ?? 0}',
                      ),
                      _metricChip(
                        'Reported not taken',
                        '${cfCounts['REPORTED_NOT_TAKEN'] ?? 0}',
                      ),
                      _metricChip(
                        'Uncertain',
                        '${cfCounts['UNCERTAIN'] ?? 0}',
                      ),
                      _metricChip(
                        'Pending confirmation',
                        '${cfCounts['PENDING_CONFIRMATION'] ?? 0}',
                      ),
                      _metricChip(
                        'Unable to complete',
                        '${cfCounts['UNABLE_TO_COMPLETE'] ?? 0}',
                      ),
                      _metricChip(
                        'Not yet checked in',
                        '${cfCounts['NOT_YET_CHECKED_IN'] ?? 0}',
                      ),
                    ],
                  ),
                  if (cfReasons.isNotEmpty) ...[
                    const SizedBox(height: 10),
                    ...cfReasons
                        .take(4)
                        .map(
                          (r) => Padding(
                            padding: const EdgeInsets.only(bottom: 4),
                            child: Text(
                              '• $r',
                              style: const TextStyle(
                                fontSize: 12.5,
                                color: SvaraPranaTheme.caution,
                              ),
                            ),
                          ),
                        ),
                  ],
                ],
              ),
            ),
          ),
          const SizedBox(height: 12),
        ],
        _responsiveHeaderBar(
          breakpoint: 400,
          title: Text(
            _caregiverUiText(
              'Daily Medication Schedule',
              kn: 'ದೈನಂದಿನ ಔಷಧಿ ವೇಳಾಪಟ್ಟಿ',
              ta: 'தினசரி மருந்து அட்டவணை',
              te: 'రోజువారీ మందుల పట్టిక',
              hi: 'दैनिक दवा समय-सारणी',
            ),
            style: const TextStyle(fontSize: 17, fontWeight: FontWeight.w700),
          ),
          action: FilledButton.icon(
            style: FilledButton.styleFrom(
              backgroundColor: SvaraPranaTheme.sage,
              minimumSize: const Size(48, 48),
            ),
            onPressed: _showAddMedicationDialog,
            icon: const Icon(Icons.add),
            label: Text(
              _caregiverUiText(
                'Add Medication',
                kn: 'ಔಷಧಿ ಸೇರಿಸಿ',
                ta: 'மருந்து சேர்க்க',
                te: 'మందు చేర్చు',
                hi: 'दवाई जोड़ें',
              ),
            ),
          ),
        ),
        if (_scheduleSummary != null) ...[
          const SizedBox(height: 10),
          _buildRoutineContextBanner(_scheduleSummary!),
        ],
        const SizedBox(height: 12),
        if (_medications.isEmpty)
          const Card(
            child: Padding(
              padding: EdgeInsets.all(16),
              child: Text(
                'No medications loaded yet. Connect to backend or add a medication.',
              ),
            ),
          )
        else
          ..._medications.map((med) {
            final taken = med['taken_today'] == true;
            final medId = (med['id'] as num?)?.toInt();
            final name = '${med['name']} ${med['dosage']}'.trim();
            final schedStatus = (med['schedule_status'] ?? (taken ? 'completed' : 'upcoming')).toString();
            final schedLabel = _localizedScheduleStatus(schedStatus);
            return Padding(
              padding: const EdgeInsets.only(bottom: 10),
              child: Card(
                child: Padding(
                  padding: const EdgeInsets.all(14),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Wrap(
                        spacing: 8,
                        runSpacing: 6,
                        crossAxisAlignment: WrapCrossAlignment.center,
                        children: [
                          Text(
                            name,
                            style: const TextStyle(
                              fontSize: 16,
                              fontWeight: FontWeight.w700,
                            ),
                          ),
                          Container(
                            padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 4),
                            decoration: BoxDecoration(
                              color: _scheduleBadgeBg(schedStatus),
                              borderRadius: BorderRadius.circular(14),
                              border: Border.all(color: SvaraPranaTheme.border),
                            ),
                            child: Text(
                              schedLabel,
                              style: TextStyle(
                                fontSize: 12,
                                fontWeight: FontWeight.w700,
                                color: _scheduleBadgeFg(schedStatus),
                              ),
                            ),
                          ),
                        ],
                      ),
                      const SizedBox(height: 6),
                      Text(
                        '${med['slot']} • ${med['scheduled_time']} • ${med['tablets_remaining']}/${med['pack_size']} tablets left\nJan Aushadhi: ₹${med['jan_aushadhi_price']} (Retail MRP ₹${med['retail_mrp']})',
                        style: const TextStyle(
                          fontSize: 13.5,
                          color: SvaraPranaTheme.inkSecondary,
                        ),
                      ),
                      const SizedBox(height: 10),
                      Wrap(
                        spacing: 8,
                        runSpacing: 8,
                        children: [
                          FilledButton(
                            style: FilledButton.styleFrom(
                              backgroundColor:
                                  taken
                                      ? SvaraPranaTheme.sageSoft
                                      : SvaraPranaTheme.sage,
                              foregroundColor:
                                  taken ? SvaraPranaTheme.sageDark : Colors.white,
                              minimumSize: const Size(48, 48),
                            ),
                            onPressed: () async {
                              if (medId == null) return;
                              try {
                                await _api.logAdherence({
                                  'patient_id': _activePatientId,
                                  'medication_id': medId,
                                  'slot_name': med['slot'] ?? 'Morning',
                                  'medication_name': name,
                                  'status':
                                      taken
                                          ? 'SKIPPED_OR_PENDING'
                                          : 'TAKEN_CONFIRMED',
                                  'confirmation_method': 'caregiver_app',
                                  'idempotency_key':
                                      '${_activePatientId}_${medId}_${DateTime.now().toIso8601String().substring(0, 10)}_${taken ? 'undo' : 'taken'}',
                                });
                                await _loadOverview();
                                _showSnack(
                                  taken
                                      ? '$name marked pending.'
                                      : '$name confirmed for today.',
                                );
                              } catch (e) {
                                _showSnack('Update failed: $e', isError: true);
                              }
                            },
                            child: Text(taken ? 'Confirmed' : 'Mark Taken'),
                          ),
                        ],
                      ),
                    ],
                  ),
                ),
              ),
            );
          }),
        const SizedBox(height: 16),

        // Reminders Card
        Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                _responsiveHeaderBar(
                  breakpoint: 390,
                  title: Text(
                    _caregiverUiText(
                      'Scheduled Reminders',
                      kn: 'ನಿಗದಿತ ಜ್ಞಾಪನೆಗಳು',
                      ta: 'நினைவூட்டல்கள்',
                      te: 'రిమైండర్లు',
                      hi: 'अनुस्मारक समय',
                    ),
                    style: const TextStyle(
                      fontSize: 16,
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                  action: OutlinedButton.icon(
                    onPressed: _showAddReminderDialog,
                    icon: const Icon(Icons.alarm_add, size: 18),
                    label: Text(
                      _caregiverUiText(
                        'Add Reminder',
                        kn: 'ಜ್ಞಾಪನೆ ಸೇರಿಸಿ',
                        ta: 'சேர்க்க',
                        te: 'జోడించు',
                        hi: 'जोड़ें',
                      ),
                    ),
                  ),
                ),
                const SizedBox(height: 6),
                const Text(
                  'Displays scheduled check-in times; background push notifications are not active automatically—use Device Alarm for native alarm clock alerts.',
                  style: TextStyle(fontSize: 12, color: SvaraPranaTheme.inkSecondary),
                ),
                const SizedBox(height: 8),
                if (_reminders.isEmpty)
                  const Text(
                    'No reminders scheduled.',
                    style: TextStyle(color: SvaraPranaTheme.inkSecondary),
                  )
                else
                  ..._reminders.map(
                    (r) {
                      final timeParts = (r['scheduled_time']?.toString() ?? '08:00').split(':');
                      final almH = int.tryParse(timeParts.first) ?? 8;
                      final almM = timeParts.length > 1 ? (int.tryParse(timeParts[1].replaceAll(RegExp(r'[^0-9]'), '')) ?? 0) : 0;
                      return Padding(
                        padding: const EdgeInsets.only(bottom: 8),
                        child: Column(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            Text(
                              r['title']?.toString() ?? '',
                              style: const TextStyle(fontWeight: FontWeight.w600),
                            ),
                            const SizedBox(height: 2),
                            Wrap(
                              spacing: 8,
                              runSpacing: 4,
                              crossAxisAlignment: WrapCrossAlignment.center,
                              children: [
                                Text(
                                  '${r['scheduled_time']} • ${r['status']}',
                                  style: const TextStyle(
                                    fontSize: 12.5,
                                    color: SvaraPranaTheme.inkSecondary,
                                  ),
                                ),
                                if (NativeBridge.isAndroid)
                                  TextButton(
                                    onPressed:
                                        () => NativeBridge.setDeviceAlarm(
                                          hour: almH.clamp(0, 23),
                                          minute: almM.clamp(0, 59),
                                          message:
                                              r['title']?.toString() ??
                                              'Medication Reminder',
                                        ),
                                    child: const Text('Device Alarm'),
                                  ),
                              ],
                            ),
                          ],
                        ),
                      );
                    },
                  ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 16),

        // Jan Aushadhi Refill Requests (With Caregiver Approval)
        Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                _responsiveHeaderBar(
                  breakpoint: 390,
                  title: const Text(
                    'Jan Aushadhi Refill Tracking',
                    style: TextStyle(
                      fontSize: 16,
                      fontWeight: FontWeight.w700,
                    ),
                  ),
                  action: FilledButton(
                    style: FilledButton.styleFrom(
                      backgroundColor: SvaraPranaTheme.sage,
                      minimumSize: const Size(48, 48),
                    ),
                    onPressed:
                        _medications.isEmpty
                            ? null
                            : () async {
                              try {
                                await _api.createRefillRequest({
                                  'patient_id': _activePatientId,
                                  'pharmacy_name':
                                      'Jan Aushadhi Kendra (Partner Network)',
                                  'items':
                                      _medications
                                          .map(
                                            (m) => {
                                              'medication_id': m['id'],
                                              'name':
                                                  '${m['name']} ${m['dosage']}'
                                                      .trim(),
                                              'pack_size':
                                                  m['pack_size'] ?? 30,
                                              'jan_aushadhi_price':
                                                  m['jan_aushadhi_price'] ??
                                                  0.0,
                                              'retail_mrp':
                                                  m['retail_mrp'] ?? 0.0,
                                            },
                                          )
                                          .toList(),
                                  'caregiver_name':
                                      _careCircle.isNotEmpty
                                          ? _careCircle.first['name']
                                          : 'Caregiver',
                                });
                                await _loadOverview();
                                _showSnack(
                                  'Refill request created; awaiting caregiver approval.',
                                );
                              } catch (e) {
                                _showSnack('Refill error: $e', isError: true);
                              }
                            },
                    child: const Text('Request Refill'),
                  ),
                ),
                const SizedBox(height: 10),
                if (_refills.isEmpty)
                  const Text(
                    'No refill requests yet.',
                    style: TextStyle(color: SvaraPranaTheme.inkSecondary),
                  )
                else
                  ..._refills.map((rf) {
                    final approved = rf['caregiver_approved'] == 1;
                    final status = (rf['status'] ?? '').toString();
                    final rfId = (rf['id'] as num).toInt();
                    return Container(
                      margin: const EdgeInsets.only(bottom: 8),
                      padding: const EdgeInsets.all(12),
                      decoration: BoxDecoration(
                        color: SvaraPranaTheme.canvas,
                        borderRadius: BorderRadius.circular(10),
                        border: Border.all(color: SvaraPranaTheme.border),
                      ),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            'Refill #$rfId • ${rf['pharmacy_name']}',
                            style: const TextStyle(fontWeight: FontWeight.w600),
                          ),
                          Text(
                            'Status: $status • Jan Aushadhi: ₹${rf['jan_aushadhi_total']} (Retail ₹${rf['retail_total']})',
                            style: const TextStyle(
                              fontSize: 12.5,
                              color: SvaraPranaTheme.inkSecondary,
                            ),
                          ),
                          if (!approved &&
                              status == 'PENDING_CAREGIVER_APPROVAL') ...[
                            const SizedBox(height: 8),
                            Wrap(
                              spacing: 8,
                              runSpacing: 8,
                              children: [
                                FilledButton(
                                  style: FilledButton.styleFrom(
                                    backgroundColor: SvaraPranaTheme.sage,
                                  ),
                                  onPressed: () async {
                                    await _api.approveRefill(
                                      rfId,
                                      'Caregiver',
                                      true,
                                    );
                                    await _loadOverview();
                                    _showSnack(
                                      'Refill #$rfId approved for Jan Aushadhi dispatch.',
                                    );
                                  },
                                  child: const Text('Approve Refill'),
                                ),
                                OutlinedButton(
                                  onPressed: () async {
                                    await _api.approveRefill(
                                      rfId,
                                      'Caregiver',
                                      false,
                                    );
                                    await _loadOverview();
                                  },
                                  child: const Text('Decline'),
                                ),
                              ],
                            ),
                          ],
                        ],
                      ),
                    );
                  }),
              ],
            ),
          ),
        ),
        const SizedBox(height: 16),

        // Recent Persistence Logs
        if (_adherenceLogs.isNotEmpty)
          Card(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  const Text(
                    'Adherence Log History',
                    style: TextStyle(fontSize: 16, fontWeight: FontWeight.w700),
                  ),
                  const SizedBox(height: 8),
                  ..._adherenceLogs
                      .take(8)
                      .map(
                        (l) => ListTile(
                          dense: true,
                          contentPadding: EdgeInsets.zero,
                          title: Text('${l['medication']} — ${l['status']}'),
                          subtitle: Text(
                            '${l['confirmation_method']} • ${l['timestamp']}',
                          ),
                        ),
                      ),
                ],
              ),
            ),
          ),
      ],
    );
  }

  // ---------------------------------------------------------------------------
  // TAB 3: CARE CIRCLE, HONEST EMERGENCY ESCALATION & PRIVACY CONTROLS
  // ---------------------------------------------------------------------------
  Widget _buildSafetyPrivacyTab() {
    final p = _activePatient;
    return ListView(
      padding: const EdgeInsets.all(16),
      children: [
        // Emergency Escalation Card
        Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text(
                  'Emergency Escalation & Caregiver Alert',
                  style: TextStyle(
                    fontSize: 17,
                    fontWeight: FontWeight.w700,
                    color: SvaraPranaTheme.emergency,
                  ),
                ),
                const SizedBox(height: 6),
                const Text(
                  'Simulated emergency drills log caregiver alerts cleanly and NEVER claim real ambulance dispatch. For real emergencies, dial 108 directly using your phone dialer.',
                  style: TextStyle(
                    fontSize: 13,
                    color: SvaraPranaTheme.inkSecondary,
                  ),
                ),
                const SizedBox(height: 10),
                Text(
                  _hasDeviceGps && _gpsLat != null && _gpsLng != null
                      ? 'GPS Ready: ${_gpsLat!.toStringAsFixed(5)}, ${_gpsLng!.toStringAsFixed(5)} (±${_gpsAccuracy?.toStringAsFixed(0) ?? '?'}m)'
                      : 'Location status: $_gpsNote • Registered address: ${p.address}',
                  style: const TextStyle(
                    fontSize: 13,
                    fontWeight: FontWeight.w500,
                  ),
                ),
                const SizedBox(height: 12),
                Wrap(
                  spacing: 10,
                  runSpacing: 10,
                  children: [
                    OutlinedButton.icon(
                      onPressed: _acquireHonestGps,
                      icon: const Icon(Icons.my_location),
                      label: const Text('Check Device GPS'),
                    ),
                    FilledButton.icon(
                      style: FilledButton.styleFrom(
                        backgroundColor: SvaraPranaTheme.emergency,
                      ),
                      onPressed: () async {
                        try {
                          final res = await _api.dispatchEmergency({
                            'patient_id': _activePatientId,
                            'trigger_reason':
                                'Caregiver triggered simulated SOS check',
                            if (_hasDeviceGps && _gpsLat != null)
                              'latitude': _gpsLat,
                            if (_hasDeviceGps && _gpsLng != null)
                              'longitude': _gpsLng,
                            'location_source':
                                _hasDeviceGps
                                    ? 'DEVICE_GPS'
                                    : 'REGISTERED_ADDRESS_ONLY',
                            'is_simulation': true,
                          });
                          await _loadOverview();
                          _showSnack(
                            'Simulated escalation logged (${res['ambulance_dispatch_mode']}). Ambulance NOT dispatched.',
                          );
                        } catch (e) {
                          _showSnack('Escalation error: $e', isError: true);
                        }
                      },
                      icon: const Icon(Icons.warning_amber_rounded),
                      label: const Text('Run Simulated SOS Escalation'),
                    ),
                    OutlinedButton.icon(
                      onPressed: () => NativeBridge.dialPhone('108'),
                      icon: const Icon(Icons.phone),
                      label: const Text('Dial 108 (Manual Carrier Call)'),
                    ),
                  ],
                ),
                if (_escalations.isNotEmpty) ...[
                  const SizedBox(height: 12),
                  const Divider(),
                  ..._escalations
                      .take(3)
                      .map(
                        (e) => ListTile(
                          dense: true,
                          contentPadding: EdgeInsets.zero,
                          title: Text(
                            'Tier ${e['tier']}: ${e['trigger_reason']}',
                          ),
                          subtitle: Text(
                            'Ambulance status: ${e['ambulance_status']} • Location: ${e['location_source']}',
                          ),
                        ),
                      ),
                ],
              ],
            ),
          ),
        ),
        const SizedBox(height: 16),

        // Care Circle Card
        Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text(
                  'Care Circle Contacts',
                  style: TextStyle(fontSize: 16, fontWeight: FontWeight.w700),
                ),
                const SizedBox(height: 4),
                const Text(
                  'Phone dialing opens the device dialer for a direct human call (Android restricts automated call audio injection).',
                  style: TextStyle(
                    fontSize: 12.5,
                    color: SvaraPranaTheme.inkSecondary,
                  ),
                ),
                const SizedBox(height: 10),
                ..._careCircle.map(
                  (c) => ListTile(
                    contentPadding: EdgeInsets.zero,
                    title: Text(
                      c['name']?.toString() ?? '',
                      style: const TextStyle(fontWeight: FontWeight.w600),
                    ),
                    subtitle: Text(
                      '${c['role']} • +91 ••••• ${(c['phone'] ?? '').toString().length >= 4 ? (c['phone'] ?? '').toString().substring((c['phone'] ?? '').toString().length - 4) : '0000'}',
                    ),
                    trailing: Wrap(
                      spacing: 6,
                      children: [
                        IconButton(
                          tooltip:
                              (c['phone'] ?? '').toString().startsWith('+919000')
                                  ? 'Demo contact — calling disabled'
                                  : 'Open phone dialer',
                          icon: const Icon(Icons.call_outlined),
                          onPressed:
                              (c['phone'] ?? '').toString().startsWith('+919000')
                                  ? () => _showSnack(
                                    'Demo contact number: external calling disabled.',
                                  )
                                  : () => NativeBridge.dialPhone(
                                    c['phone']?.toString() ?? '',
                                  ),
                        ),
                        IconButton(
                          tooltip: 'Send WhatsApp care check-in',
                          icon: const Icon(Icons.chat_bubble_outline),
                          onPressed:
                              () => NativeBridge.openWhatsApp(
                                phone: c['phone']?.toString(),
                                message:
                                    'SvaraPrana Care Update for ${p.name}: Please check in when convenient.',
                              ),
                        ),
                      ],
                    ),
                  ),
                ),
              ],
            ),
          ),
        ),
        const SizedBox(height: 16),

        // Privacy, Consent & Backend Configuration
        Card(
          child: Padding(
            padding: const EdgeInsets.all(16),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                const Text(
                  'Privacy, Consent & Server Connection',
                  style: TextStyle(fontSize: 16, fontWeight: FontWeight.w700),
                ),
                SwitchListTile(
                  contentPadding: EdgeInsets.zero,
                  title: const Text('Voice Processing Consent'),
                  subtitle: const Text(
                    'Required before microphone speech recognition or voice check-ins',
                  ),
                  value: p.consentVoice,
                  onChanged: (val) => _toggleConsent(val, p.consentTelemetry),
                ),
                SwitchListTile(
                  contentPadding: EdgeInsets.zero,
                  title: const Text('Save daily check-in summaries'),
                  subtitle: const Text(
                    'Voice processing runs locally; recordings are not retained by default',
                  ),
                  value: p.consentTelemetry,
                  onChanged: (val) => _toggleConsent(p.consentVoice, val),
                ),
                const SizedBox(height: 10),
                Card(
                  elevation: 0,
                  color: SvaraPranaTheme.cardPorcelain,
                  shape: RoundedRectangleBorder(
                    borderRadius: BorderRadius.circular(12),
                    side: const BorderSide(color: SvaraPranaTheme.borderHairline),
                  ),
                  child: Padding(
                    padding: const EdgeInsets.all(12),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        const Text(
                          'Backend Connectivity & Authentication',
                          style: TextStyle(
                            fontFamily: 'PlayfairDisplay',
                            fontSize: 16,
                            fontWeight: FontWeight.w600,
                            color: SvaraPranaTheme.charcoalInk,
                          ),
                        ),
                        const SizedBox(height: 8),
                        TextField(
                          controller: _backendUrlController,
                          decoration: const InputDecoration(
                            labelText: 'Backend API Base URL',
                            hintText: 'https://svaraprana.duckdns.org',
                            prefixIcon: Icon(Icons.cloud_outlined),
                          ),
                        ),
                        const SizedBox(height: 10),
                        SwitchListTile(
                          contentPadding: EdgeInsets.zero,
                          title: const Text('Enable Server Authentication (HTTP Basic)'),
                          subtitle: const Text('Required for authenticated public endpoints and reverse proxies'),
                          value: _enableServerAuth,
                          onChanged: (val) {
                            setState(() {
                              _enableServerAuth = val;
                            });
                          },
                        ),
                        if (_enableServerAuth) ...[
                          const SizedBox(height: 8),
                          TextField(
                            controller: _authUsernameController,
                            decoration: const InputDecoration(
                              labelText: 'Username',
                              prefixIcon: Icon(Icons.person_outline),
                            ),
                          ),
                          const SizedBox(height: 10),
                          TextField(
                            controller: _authPasswordController,
                            obscureText: _obscurePassword,
                            decoration: InputDecoration(
                              labelText: 'Password',
                              prefixIcon: const Icon(Icons.lock_outline),
                              suffixIcon: IconButton(
                                icon: Icon(_obscurePassword ? Icons.visibility_off : Icons.visibility),
                                onPressed: () {
                                  setState(() {
                                    _obscurePassword = !_obscurePassword;
                                  });
                                },
                              ),
                            ),
                          ),
                        ],
                        const SizedBox(height: 14),
                        Wrap(
                          spacing: 8,
                          runSpacing: 8,
                          children: [
                            OutlinedButton.icon(
                              onPressed: _isTestingConnection
                                  ? null
                                  : () async {
                                      setState(() {
                                        _isTestingConnection = true;
                                        _testConnectionStatus = 'Testing connection...';
                                      });
                                      final testUrl = _backendUrlController.text.trim();
                                      final testUser = _authUsernameController.text.trim();
                                      final testPass = _authPasswordController.text;

                                      final testApi = CareApiService(
                                        initialBaseUrl: testUrl,
                                        storage: _api.secureStorage,
                                      );
                                      testApi.authEnabled = _enableServerAuth;
                                      testApi.authUsername = testUser.isNotEmpty ? testUser : null;
                                      testApi.authPassword = testPass.isNotEmpty ? testPass : null;

                                      try {
                                        final health = await testApi.getHealth();
                                        if (mounted) {
                                          setState(() {
                                            _isTestingConnection = false;
                                            _testConnectionStatus =
                                                'Connected successfully: ${health['status'] ?? 'OPERATIONAL'} (${health['service'] ?? 'SvaraPrana'})';
                                          });
                                        }
                                      } catch (e) {
                                        if (mounted) {
                                          setState(() {
                                            _isTestingConnection = false;
                                            _testConnectionStatus = e is ApiException ? e.message : e.toString();
                                          });
                                        }
                                      }
                                    },
                              icon: _isTestingConnection
                                  ? const SizedBox(
                                      width: 16,
                                      height: 16,
                                      child: CircularProgressIndicator(strokeWidth: 2),
                                    )
                                  : const Icon(Icons.network_check_outlined, size: 18),
                              label: const Text('Test Connection'),
                            ),
                            ElevatedButton.icon(
                              style: ElevatedButton.styleFrom(
                                backgroundColor: SvaraPranaTheme.deepForest,
                                foregroundColor: SvaraPranaTheme.champagneGold,
                              ),
                              onPressed: () async {
                                final newUrl = _backendUrlController.text.trim();
                                final newUser = _authUsernameController.text.trim();
                                final newPass = _authPasswordController.text;

                                await _api.saveCredentials(
                                  newBaseUrl: newUrl,
                                  newAuthEnabled: _enableServerAuth,
                                  username: newUser.isNotEmpty ? newUser : null,
                                  password: newPass.isNotEmpty ? newPass : null,
                                );
                                if (mounted) {
                                  ScaffoldMessenger.of(context).showSnackBar(
                                    const SnackBar(content: Text('Connection & security settings saved successfully.')),
                                  );
                                }
                                _refreshAll();
                              },
                              icon: const Icon(Icons.save_outlined, size: 18),
                              label: const Text('Save Connection'),
                            ),
                          ],
                        ),
                        if (_testConnectionStatus != null) ...[
                          const SizedBox(height: 10),
                          Container(
                            padding: const EdgeInsets.all(8),
                            decoration: BoxDecoration(
                              color: _testConnectionStatus!.contains('successfully')
                                  ? SvaraPranaTheme.softSage
                                  : SvaraPranaTheme.emergencySoft,
                              borderRadius: BorderRadius.circular(6),
                            ),
                            child: Row(
                              children: [
                                Icon(
                                  _testConnectionStatus!.contains('successfully')
                                      ? Icons.check_circle_outline
                                      : Icons.error_outline,
                                  size: 18,
                                  color: _testConnectionStatus!.contains('successfully')
                                      ? SvaraPranaTheme.deepForest
                                      : SvaraPranaTheme.emergency,
                                ),
                                const SizedBox(width: 8),
                                Expanded(
                                  child: Text(
                                    _testConnectionStatus!,
                                    style: TextStyle(
                                      fontSize: 13,
                                      color: _testConnectionStatus!.contains('successfully')
                                          ? SvaraPranaTheme.deepForestDark
                                          : SvaraPranaTheme.terracottaInk,
                                    ),
                                  ),
                                ),
                              ],
                            ),
                          ),
                        ],
                      ],
                    ),
                  ),
                ),
                const SizedBox(height: 14),
                OutlinedButton.icon(
                  style: OutlinedButton.styleFrom(
                    foregroundColor: SvaraPranaTheme.emergency,
                  ),
                  onPressed: _confirmAndDeleteData,
                  icon: const Icon(Icons.delete_outline),
                  label: const Text(
                    'Delete All Telemetry Data for Active Elder',
                  ),
                ),
              ],
            ),
          ),
        ),
      ],
    );
  }

  Future<void> _toggleConsent(bool voice, bool telemetry) async {
    try {
      await _api.updateConsent(_activePatientId, voice, telemetry);
      await _refreshAll();
      _showSnack('Privacy consent preferences saved.');
    } catch (e) {
      setState(() {
        _patients =
            _patients
                .map(
                  (pt) =>
                      pt.id == _activePatientId
                          ? pt.copyWith(
                            consentVoice: voice,
                            consentTelemetry: telemetry,
                          )
                          : pt,
                )
                .toList();
      });
    }
  }

  Future<void> _confirmAndDeleteData() async {
    final confirmed = await showDialog<bool>(
      context: context,
      builder:
          (ctx) => AlertDialog(
            title: const Text('Delete Telemetry Data?'),
            content: Text(
              'This permanently deletes adherence logs, voice sessions, escalations, and refills for ${_activePatient.name} and revokes consent.',
            ),
            actions: [
              TextButton(
                onPressed: () => Navigator.pop(ctx, false),
                child: const Text('Cancel'),
              ),
              FilledButton(
                style: FilledButton.styleFrom(
                  backgroundColor: SvaraPranaTheme.emergency,
                ),
                onPressed: () => Navigator.pop(ctx, true),
                child: const Text('Delete Data'),
              ),
            ],
          ),
    );
    if (confirmed != true) return;
    try {
      await _api.deletePatientData(_activePatientId);
      setState(() {
        _conversation.clear();
        _latestAcoustics = null;
        _latestHesitation = null;
      });
      await _refreshAll();
      _showSnack('Patient telemetry data erased.');
    } catch (e) {
      _showSnack('Deletion error: $e', isError: true);
    }
  }

  Future<void> _showAddMedicationDialog() async {
    final nameCtrl = TextEditingController();
    final doseCtrl = TextEditingController(text: '40mg');
    final timeCtrl = TextEditingController(text: '08:00');
    String slot = 'Morning';
    const defaultTimes = {
      'Morning': '08:00',
      'Afternoon': '13:30',
      'Evening': '20:30',
      'Night': '22:00',
    };
    await showDialog(
      context: context,
      builder:
          (ctx) => StatefulBuilder(
            builder: (ctx, setDialogState) => AlertDialog(
              title: const Text('Add Medication'),
              content: SingleChildScrollView(
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  children: [
                    TextField(
                      controller: nameCtrl,
                      decoration: const InputDecoration(
                        labelText: 'Medication Name',
                      ),
                    ),
                    const SizedBox(height: 10),
                    TextField(
                      controller: doseCtrl,
                      decoration: const InputDecoration(labelText: 'Dosage'),
                    ),
                    const SizedBox(height: 10),
                    DropdownButtonFormField<String>(
                      isExpanded: true,
                      initialValue: slot,
                      decoration: const InputDecoration(labelText: 'Routine Slot'),
                      items:
                          const ['Morning', 'Afternoon', 'Evening', 'Night']
                              .map(
                                (s) => DropdownMenuItem(value: s, child: Text(s)),
                              )
                              .toList(),
                      onChanged: (v) {
                        if (v != null) {
                          setDialogState(() {
                            slot = v;
                            timeCtrl.text = defaultTimes[v] ?? '08:00';
                          });
                        }
                      },
                    ),
                    const SizedBox(height: 10),
                    TextField(
                      controller: timeCtrl,
                      decoration: const InputDecoration(
                        labelText: 'Scheduled Time (HH:MM)',
                      ),
                    ),
                  ],
                ),
              ),
              actions: [
                TextButton(
                  onPressed: () => Navigator.pop(ctx),
                  child: const Text('Cancel'),
                ),
                FilledButton(
                  style: FilledButton.styleFrom(
                    backgroundColor: SvaraPranaTheme.sage,
                  ),
                  onPressed: () async {
                    if (nameCtrl.text.trim().isEmpty) return;
                    Navigator.pop(ctx);
                    try {
                      await _api.addMedication({
                        'patient_id': _activePatientId,
                        'name': nameCtrl.text.trim(),
                        'dosage': doseCtrl.text.trim(),
                        'slot': slot,
                        'scheduled_time':
                            timeCtrl.text.trim().isNotEmpty
                                ? timeCtrl.text.trim()
                                : (defaultTimes[slot] ?? '08:00'),
                      });
                      await _loadOverview();
                      _showSnack('Medication added.');
                    } catch (e) {
                      _showSnack('Error adding medication: $e', isError: true);
                    }
                  },
                  child: const Text('Save'),
                ),
              ],
            ),
          ),
    );
  }

  Future<void> _showAddReminderDialog() async {
    final titleCtrl = TextEditingController(text: 'Evening Medicine Check');
    final timeCtrl = TextEditingController(text: '20:30');
    await showDialog(
      context: context,
      builder:
          (ctx) => AlertDialog(
            title: const Text('Schedule Reminder'),
            content: SingleChildScrollView(
              child: Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  TextField(
                    controller: titleCtrl,
                    decoration: const InputDecoration(
                      labelText: 'Reminder Title',
                    ),
                  ),
                  const SizedBox(height: 10),
                  TextField(
                    controller: timeCtrl,
                    decoration: const InputDecoration(labelText: 'Time (HH:MM)'),
                  ),
                ],
              ),
            ),
            actions: [
              TextButton(
                onPressed: () => Navigator.pop(ctx),
                child: const Text('Cancel'),
              ),
              FilledButton(
                style: FilledButton.styleFrom(
                  backgroundColor: SvaraPranaTheme.sage,
                ),
                onPressed: () async {
                  if (titleCtrl.text.trim().isEmpty) return;
                  Navigator.pop(ctx);
                  try {
                    await _api.createReminder({
                      'patient_id': _activePatientId,
                      'title': titleCtrl.text.trim(),
                      'scheduled_time': timeCtrl.text.trim(),
                    });
                    await _loadOverview();
                    _showSnack('Reminder scheduled.');
                  } catch (e) {
                    _showSnack('Error scheduling reminder: $e', isError: true);
                  }
                },
                child: const Text('Schedule'),
              ),
            ],
          ),
    );
  }
}
