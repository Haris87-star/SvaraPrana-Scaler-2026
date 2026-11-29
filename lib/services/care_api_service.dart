import 'dart:convert';
import 'package:flutter/foundation.dart';

import 'http_transport_stub.dart'
    if (dart.library.io) 'http_transport_io.dart'
    if (dart.library.js_interop) 'http_transport_web.dart';
import 'secure_storage_service.dart';

/// Cross-platform zero-dependency HTTP client communicating with the SvaraPrana FastAPI backend.
class CareApiService {
  static const String _envBaseUrl = String.fromEnvironment('SVARAPRANA_API_URL');
  String baseUrl;

  final SecureStorageService secureStorage;

  bool authEnabled = false;
  String? authUsername;
  String? authPassword;

  final dynamic customHttpClient;

  CareApiService({
    String? initialBaseUrl,
    SecureStorageService? storage,
    this.customHttpClient,
  })  : baseUrl = initialBaseUrl ??
            (_envBaseUrl.isNotEmpty
                ? _envBaseUrl
                : ((!kIsWeb && defaultTargetPlatform == TargetPlatform.android)
                    ? 'http://10.0.2.2:8010'
                    : 'http://127.0.0.1:8010')),
        secureStorage = storage ?? AndroidKeystoreSecureStorageService();

  /// Loads persisted connection and authentication credentials from secure storage.
  Future<void> loadPersistedCredentials() async {
    try {
      final savedUrl = await secureStorage.read('backend_base_url');
      if (savedUrl != null && savedUrl.trim().isNotEmpty) {
        baseUrl = savedUrl.trim();
      }
      final enabledStr = await secureStorage.read('auth_enabled');
      authEnabled = enabledStr == 'true';
      if (authEnabled) {
        authUsername = await secureStorage.read('auth_username');
        authPassword = await secureStorage.read('auth_password');
      }
    } catch (_) {}
  }

  /// Persists or clears connection and authentication credentials.
  Future<void> saveCredentials({
    required String newBaseUrl,
    required bool newAuthEnabled,
    String? username,
    String? password,
  }) async {
    final oldOrigin = computeOrigin(Uri.parse(baseUrl));
    final newUri = Uri.parse(newBaseUrl.trim());
    final newOrigin = computeOrigin(newUri);

    baseUrl = newBaseUrl.trim();
    authEnabled = newAuthEnabled;
    authUsername = username?.trim();
    authPassword = password;

    await secureStorage.write('backend_base_url', baseUrl);
    await secureStorage.write('auth_enabled', authEnabled ? 'true' : 'false');

    if (authEnabled && authUsername != null && authPassword != null) {
      await secureStorage.write('auth_username', authUsername!);
      await secureStorage.write('auth_password', authPassword!);
    } else {
      await secureStorage.delete('auth_username');
      await secureStorage.delete('auth_password');
    }

    if (oldOrigin != newOrigin && !authEnabled) {
      // Clear credentials when backend origin changes and auth is not explicitly enabled
      await secureStorage.delete('auth_username');
      await secureStorage.delete('auth_password');
      authUsername = null;
      authPassword = null;
    }
  }

  /// Computes the normalized, authoritative origin string for a URI:
  /// scheme (lowercase) + host (lowercase) + effective port (accounting for default ports).
  static String computeOrigin(Uri uri) {
    final scheme = uri.scheme.toLowerCase();
    if (scheme.isEmpty) return '';
    final host = uri.host.toLowerCase();
    final effectivePort = uri.hasPort
        ? uri.port
        : (scheme == 'https'
            ? 443
            : (scheme == 'http' ? 80 : 0));
    return '$scheme://$host:$effectivePort';
  }

  /// Evaluates whether two URIs share the exact same scheme, host, and effective port.
  static bool isSameOrigin(Uri a, Uri b) {
    if (a.scheme.toLowerCase() != b.scheme.toLowerCase()) return false;
    if (a.host.toLowerCase() != b.host.toLowerCase()) return false;
    final portA = a.hasPort
        ? a.port
        : (a.scheme.toLowerCase() == 'https' ? 443 : (a.scheme.toLowerCase() == 'http' ? 80 : 0));
    final portB = b.hasPort
        ? b.port
        : (b.scheme.toLowerCase() == 'https' ? 443 : (b.scheme.toLowerCase() == 'http' ? 80 : 0));
    return portA == portB;
  }

  /// Builds authorization headers.
  /// Strict Security Invariants:
  /// 1. HTTP Basic credentials are strictly prohibited over plain HTTP under all circumstances
  ///    (including localhost, 127.0.0.1, 10.0.2.2 emulator, private LAN, and .local domains).
  /// 2. Scheme must be strictly 'https'. Any non-HTTPS scheme throws ApiException(400).
  /// 3. Complete origin isolation: scheme, case-insensitive host, and effective port must match configured baseUrl.
  /// 4. When auth is disabled, returns null (allowing unauthenticated local development HTTP).
  @visibleForTesting
  Map<String, String>? buildAuthHeadersForTesting(Uri targetUri) => _buildAuthHeaders(targetUri);

  Map<String, String>? _buildAuthHeaders(Uri targetUri) {
    if (!authEnabled || authUsername == null || authPassword == null) {
      return null;
    }

    // Invariant 1 & 2: Strict HTTPS. Never allow credentials over cleartext HTTP under any circumstances.
    final targetScheme = targetUri.scheme.toLowerCase();
    if (targetScheme != 'https') {
      throw const ApiException(
        400,
        'Insecure Connection Blocked: HTTP Basic authentication strictly requires HTTPS. Cleartext HTTP credentials are prohibited across all hosts including localhost and local network.',
      );
    }

    final baseUri = Uri.parse(baseUrl);
    final baseScheme = baseUri.scheme.toLowerCase();
    if (baseScheme != 'https') {
      throw const ApiException(
        400,
        'Insecure Configuration Blocked: The configured Base URL must use HTTPS to enable server authentication.',
      );
    }

    // Invariant 3: Complete origin matching (scheme, case-insensitive host, and effective port).
    if (!isSameOrigin(targetUri, baseUri)) {
      // Disallow sending credentials to different origin
      throw const ApiException(
        403,
        'Cross-Origin Authentication Blocked: Credentials cannot be forwarded to a different scheme, host, or port.',
      );
    }

    final raw = '$authUsername:$authPassword';
    final token = base64Encode(utf8.encode(raw));
    return {'Authorization': 'Basic $token'};
  }

  Future<Map<String, dynamic>> _request(
    String method,
    String path, {
    Map<String, dynamic>? body,
    Duration timeout = const Duration(seconds: 8),
  }) async {
    final uri = Uri.parse('$baseUrl$path');
    final authHeaders = _buildAuthHeaders(uri);

    try {
      // Invariant: Authenticated requests must NOT follow redirects automatically to prevent
      // credential forwarding or HTTPS-to-HTTP downgrade.
      final allowRedirects = !authEnabled;
      final resp = await sendHttpRequest(
        method,
        uri,
        jsonBody: body != null ? jsonEncode(body) : null,
        headers: authHeaders,
        followRedirects: allowRedirects,
        customClient: customHttpClient,
        timeout: timeout,
      );

      // Check if server returned a redirect response on an authenticated call
      if (resp.statusCode >= 300 && resp.statusCode < 400) {
        throw const ApiException(
          403,
          'Redirect Blocked: The server returned an HTTP redirect on an authenticated request. Automatic redirects are disabled to prevent credential leakage.',
        );
      }

      final text = resp.body;
      final decoded = text.isNotEmpty ? jsonDecode(text) : <String, dynamic>{};

      if (resp.statusCode >= 400) {
        if (resp.statusCode == 401) {
          throw const ApiException(
            401,
            'Authentication Failed (HTTP 401): Incorrect username or password. Please check your credentials in Settings.',
          );
        }
        if (resp.statusCode == 403) {
          throw const ApiException(
            403,
            'Access Forbidden (HTTP 403): Your account does not have permission to access this resource.',
          );
        }

        if (decoded is Map) {
          final topMap = Map<String, dynamic>.from(decoded);
          final rawDetail = topMap['detail'];
          if (rawDetail is Map) {
            final map = Map<String, dynamic>.from(rawDetail);
            throw ApiException(
              resp.statusCode,
              (map['message'] ?? map['code'] ?? map.toString()).toString(),
              detailMap: map,
            );
          }
          throw ApiException(
            resp.statusCode,
            (topMap['message'] ?? rawDetail ?? topMap.toString()).toString(),
            detailMap: topMap,
          );
        }
        throw ApiException(resp.statusCode, text.isNotEmpty ? text : 'Server returned HTTP ${resp.statusCode}');
      }
      return decoded is Map<String, dynamic> ? decoded : {'data': decoded};
    } on ApiException {
      rethrow;
    } catch (e) {
      final s = e.toString().toLowerCase();
      if (s.contains('handshake') ||
          s.contains('certificate') ||
          s.contains('cert') ||
          s.contains('tls') ||
          s.contains('ssl') ||
          s.contains('connection closed before full header was received') ||
          s.contains('connection closed') ||
          s.contains('clientexception')) {
        throw ApiException(
          0,
          'TLS Certificate Error: Failed to establish a secure SSL/TLS connection with the server ($e).',
        );
      }
      if (s.contains('timeout')) {
        throw ApiException(
          408,
          'Network Timeout: The server did not respond within ${timeout.inSeconds} seconds. Check your internet connection.',
        );
      }
      if (s.contains('format') || s.contains('invalid') || s.contains('uri')) {
        throw ApiException(
          0,
          'Invalid Server URL: The configured Base URL is not a valid address.',
        );
      }
      throw ApiException(
        0,
        'Backend Unavailable: Could not connect to $baseUrl. Verify that the server is online and reachable.',
      );
    }
  }

  Future<Map<String, dynamic>> getHealth() => _request('GET', '/api/system/health');
  Future<Map<String, dynamic>> getTtsStatus() => _request('GET', '/api/tts/status');
  Future<Map<String, dynamic>> listPatients() => _request('GET', '/api/patients');
  Future<Map<String, dynamic>> getOverview(String patientId) =>
      _request('GET', '/api/patients/$patientId/overview');

  Future<Map<String, dynamic>> updatePatient(
    String patientId,
    Map<String, dynamic> payload,
  ) =>
      _request('PUT', '/api/patients/$patientId', body: payload);

  Future<Map<String, dynamic>> updatePatientLanguages(
    String patientId, {
    String? elderLanguage,
    String? caregiverLanguage,
  }) =>
      _request('PATCH', '/api/patients/$patientId/languages', body: {
        if (elderLanguage != null) 'elder_language': elderLanguage,
        if (caregiverLanguage != null) 'caregiver_language': caregiverLanguage,
      });

  Future<Map<String, dynamic>> updateConsent(String patientId, bool voice, bool telemetry) =>
      _request('POST', '/api/patients/$patientId/consent', body: {
        'consent_voice': voice,
        'consent_telemetry': telemetry,
      });

  Future<Map<String, dynamic>> deletePatientData(String patientId) =>
      _request('DELETE', '/api/patients/$patientId/data');

  Future<Map<String, dynamic>> startVoiceSession(
    String patientId, {
    String? language,
    String mode = 'VOICE_DEMO',
    bool includeTts = true,
    String ttsCodec = 'wav',
    bool ttsEarlyChunk = true,
  }) =>
      _request('POST', '/api/voice/session/start', body: {
        'patient_id': patientId,
        'language': language,
        'mode': mode,
        'include_tts': includeTts,
        'tts_codec': ttsCodec,
        'tts_early_chunk': ttsEarlyChunk,
      });

  Future<Map<String, dynamic>?> fetchTtsContinuation(String token) async {
    try {
      return await _request(
        'GET',
        '/api/tts/continuation/$token',
        timeout: const Duration(seconds: 15),
      );
    } catch (_) {
      return null;
    }
  }

  Future<Map<String, dynamic>> updateSessionLanguage(String sessionId, String language) =>
      _request('PATCH', '/api/voice/session/$sessionId/language', body: {
        'language': language,
      });

  Future<Map<String, dynamic>> synthesizeTts({
    required String text,
    required String language,
    String? patientId,
    String? sessionId,
    double pace = 0.92,
    String codec = 'wav',
    bool isPersonalized = true,
  }) =>
      _request(
        'POST',
        '/api/tts/synthesize',
        timeout: const Duration(seconds: 15),
        body: {
          'text': text,
          'language': language,
          if (patientId != null) 'patient_id': patientId,
          if (sessionId != null) 'session_id': sessionId,
          'pace': pace,
          'codec': codec,
          'is_personalized': isPersonalized,
        },
      );

  Future<Map<String, dynamic>> sendVoiceTurn(
    String sessionId, {
    String? transcript,
    String? dtmfDigit,
    String? audioBase64,
    int sampleRate = 16000,
    double? responseLatencyMs,
    String? language,
    double? asrConfidence,
    String? requestId,
    bool cancelled = false,
    bool includeTts = true,
    String ttsCodec = 'wav',
    bool ttsEarlyChunk = true,
  }) =>
      _request('POST', '/api/voice/session/$sessionId/turn', body: {
        if (transcript != null) 'transcript': transcript,
        if (dtmfDigit != null) 'dtmf_digit': dtmfDigit,
        if (audioBase64 != null) 'audio_base64': audioBase64,
        'sample_rate': sampleRate,
        if (responseLatencyMs != null) 'response_latency_ms': responseLatencyMs,
        if (language != null) 'language': language,
        if (asrConfidence != null) 'asr_confidence': asrConfidence,
        if (requestId != null) 'request_id': requestId,
        if (cancelled) 'cancelled': true,
        'include_tts': includeTts && !cancelled,
        'tts_codec': ttsCodec,
        'tts_early_chunk': ttsEarlyChunk && !cancelled,
      });

  Future<Map<String, dynamic>> initiateTelephonyCall(String patientId, {String? phone, String? language}) =>
      _request('POST', '/api/telephony/call', body: {
        'patient_id': patientId,
        if (phone != null) 'phone_number': phone,
        if (language != null) 'language': language,
      });

  Future<Map<String, dynamic>> addMedication(Map<String, dynamic> payload) =>
      _request('POST', '/api/medications', body: payload);

  Future<Map<String, dynamic>> logAdherence(Map<String, dynamic> payload) =>
      _request('POST', '/api/adherence/log', body: payload);

  Future<Map<String, dynamic>> createReminder(Map<String, dynamic> payload) =>
      _request('POST', '/api/reminders', body: payload);

  Future<Map<String, dynamic>> createRefillRequest(Map<String, dynamic> payload) =>
      _request('POST', '/api/refills/request', body: payload);

  Future<Map<String, dynamic>> approveRefill(int refillId, String approvedBy, bool approve) =>
      _request('POST', '/api/refills/$refillId/approve', body: {
        'approved_by': approvedBy,
        'approve': approve,
      });

  Future<Map<String, dynamic>> dispatchEmergency(Map<String, dynamic> payload) =>
      _request('POST', '/api/emergency/dispatch', body: payload);

  Future<Map<String, dynamic>> upsertCareContact(Map<String, dynamic> payload) =>
      _request('POST', '/api/care-circle', body: payload);
}

class ApiException implements Exception {
  final int statusCode;
  final String message;
  final Map<String, dynamic>? detailMap;
  const ApiException(this.statusCode, this.message, {this.detailMap});

  @override
  String toString() => 'HTTP $statusCode: $message';
}
