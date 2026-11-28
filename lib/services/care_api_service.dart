import 'dart:convert';
import 'package:flutter/foundation.dart';

import 'http_transport_stub.dart'
    if (dart.library.io) 'http_transport_io.dart'
    if (dart.library.js_interop) 'http_transport_web.dart';

/// Cross-platform zero-dependency HTTP client communicating with the SvaraPrana FastAPI backend.
class CareApiService {
  static const String _envBaseUrl = String.fromEnvironment('SVARAPRANA_API_URL');
  String baseUrl;

  CareApiService({String? initialBaseUrl})
      : baseUrl = initialBaseUrl ??
            (_envBaseUrl.isNotEmpty
                ? _envBaseUrl
                : ((!kIsWeb && defaultTargetPlatform == TargetPlatform.android)
                    ? 'http://10.0.2.2:8010'
                    : 'http://127.0.0.1:8010'));

  Future<Map<String, dynamic>> _request(
    String method,
    String path, {
    Map<String, dynamic>? body,
    Duration timeout = const Duration(seconds: 8),
  }) async {
    final uri = Uri.parse('$baseUrl$path');
    final resp = await sendHttpRequest(
      method,
      uri,
      jsonBody: body != null ? jsonEncode(body) : null,
      timeout: timeout,
    );
    final text = resp.body;
    final decoded = text.isNotEmpty ? jsonDecode(text) : <String, dynamic>{};
    if (resp.statusCode >= 400) {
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
      throw ApiException(resp.statusCode, text);
    }
    return decoded is Map<String, dynamic> ? decoded : {'data': decoded};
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
  ApiException(this.statusCode, this.message, {this.detailMap});

  @override
  String toString() => 'HTTP $statusCode: $message';
}
