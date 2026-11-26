/// Domain models for SvaraPrana care profiles, voice turns, medications, refills, and acoustic readouts.
class PatientProfile {
  final String id;
  final String name;
  final String relation;
  final int age;
  final String phone;
  final String language;
  final String caregiverLanguage;
  final String city;
  final String address;
  final String phoneType;
  final bool consentVoice;
  final bool consentTelemetry;

  const PatientProfile({
    required this.id,
    required this.name,
    required this.relation,
    required this.age,
    required this.phone,
    required this.language,
    this.caregiverLanguage = 'en',
    required this.city,
    required this.address,
    required this.phoneType,
    required this.consentVoice,
    required this.consentTelemetry,
  });

  factory PatientProfile.fromJson(Map<String, dynamic> j) => PatientProfile(
        id: (j['id'] ?? '').toString(),
        name: (j['name'] ?? '').toString(),
        relation: (j['relation'] ?? 'Parent').toString(),
        age: (j['age'] as num?)?.toInt() ?? 70,
        phone: (j['phone'] ?? '').toString(),
        language: (j['language'] ?? 'kn').toString(),
        caregiverLanguage: (j['caregiver_language'] ?? 'en').toString(),
        city: (j['city'] ?? '').toString(),
        address: (j['address'] ?? '').toString(),
        phoneType: (j['phone_type'] ?? 'Feature Phone').toString(),
        consentVoice: j['consent_voice'] == 1 || j['consent_voice'] == true,
        consentTelemetry: j['consent_telemetry'] == 1 || j['consent_telemetry'] == true,
      );

  PatientProfile copyWith({
    bool? consentVoice,
    bool? consentTelemetry,
    String? language,
    String? caregiverLanguage,
  }) =>
      PatientProfile(
        id: id,
        name: name,
        relation: relation,
        age: age,
        phone: phone,
        language: language ?? this.language,
        caregiverLanguage: caregiverLanguage ?? this.caregiverLanguage,
        city: city,
        address: address,
        phoneType: phoneType,
        consentVoice: consentVoice ?? this.consentVoice,
        consentTelemetry: consentTelemetry ?? this.consentTelemetry,
      );
}

class VoiceTurnItem {
  final String role;
  final String text;
  final String language;
  final String? intent;
  final double? latencyMs;

  const VoiceTurnItem({
    required this.role,
    required this.text,
    required this.language,
    this.intent,
    this.latencyMs,
  });
}
