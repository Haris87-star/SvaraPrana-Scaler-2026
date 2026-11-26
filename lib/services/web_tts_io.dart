Future<bool> playWebBase64Audio(
  String audioBase64,
  String mimeType, {
  void Function()? onDone,
  void Function()? onError,
}) async =>
    false;

Future<Map<String, dynamic>> speakWebMatchingLocale(
  String text,
  String langCode, {
  void Function()? onDone,
  void Function()? onError,
}) async =>
    {'spoken': false, 'reason': 'NON_WEB_RUNTIME'};

void stopWebAudio() {}
