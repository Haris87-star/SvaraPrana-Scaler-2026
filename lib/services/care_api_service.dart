import 'dart:convert';
import 'dart:io';

/// Lightweight zero-dependency HTTP client communicating with the SvaraPrana FastAPI backend.
class CareApiService {
  String baseUrl;

  CareApiService({String? initialBaseUrl})
      : baseUrl = initialBaseUrl ??
            (Platform.isAndroid ? 'http://10.0.2.2:8000' : 'http://127.0.0.1:8000');

  Future<Map<String, dynamic>> _request(
    String method,
    String path, {
    Map<String, dynamic>? body,
    Duration timeout = const Duration(seconds: 8),
  }) async {
    final client = HttpClient()..connectionTimeout = timeout;
    try {
      final uri = Uri.parse('$baseUrl$path');
      final req = await client.openUrl(method, uri).timeout(timeout);
      req.headers.set(HttpHeaders.contentTypeHeader, 'application/json; charset=utf-8');
      if (body != null) {
        req.add(utf8.encode(jsonEncode(body)));
      }
      final resp = await req.close().timeout(timeout);
      final text = await resp.transform(utf8.decoder).join();
      final decoded = text.isNotEmpty ? jsonDecode(text) : <String, dynamic>{};
      if (resp.statusCode >= 400) {
        final detail = decoded is Map ? (decoded['detail'] ?? decoded.toString()) : text;
        throw ApiException(resp.statusCode, detail.toString());
      }
      return decoded is Map<String, dynamic> ? decoded : {'data': decoded};
    } finally {
      client.close(force: true);
    }
  }

  Future<Map<String, dynamic>> getHealth() => _request('GET', '/api/system/health');
  Future<Map<String, dynamic>> listPatients() => _request('GET', '/api/patients');
  Future<Map<String, dynamic>> getOverview(String patientId) =>
      _request('GET', '/api/patients/$patientId/overview');

  Future<Map<String, dynamic>> updateConsent(String patientId, bool voice, bool telemetry) =>
      _request('POST', '/api/patients/$patientId/consent', body: {
        'consent_voice': voice,
        'consent_telemetry': telemetry,
      });

  Future<Map<String, dynamic>> deletePatientData(String patientId) =>
      _request('DELETE', '/api/patients/$patientId/data');

  Future<Map<String, dynamic>> startVoiceSession(String patientId, {String? language, String mode = 'VOICE_DEMO'}) =>
      _request('POST', '/api/voice/session/start', body: {
        'patient_id': patientId,
        'language': language,
        'mode': mode,
      });

  Future<Map<String, dynamic>> sendVoiceTurn(
    String sessionId, {
    String? transcript,
    String? dtmfDigit,
    String? audioBase64,
    int sampleRate = 16000,
    double? responseLatencyMs,
  }) =>
      _request('POST', '/api/voice/session/$sessionId/turn', body: {
        if (transcript != null) 'transcript': transcript,
        if (dtmfDigit != null) 'dtmf_digit': dtmfDigit,
        if (audioBase64 != null) 'audio_base64': audioBase64,
        'sample_rate': sampleRate,
        if (responseLatencyMs != null) 'response_latency_ms': responseLatencyMs,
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
  ApiException(this.statusCode, this.message);

  @override
  String toString() => 'HTTP $statusCode: $message';
}
