import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

typedef SpeechCallback = void Function(String method, Map<String, dynamic> args);

/// Bridges Flutter UI to Android Kotlin native SpeechRecognizer, AudioRecord PCM capture,
/// TextToSpeech, LocationManager, and manual phone dialer (without pretending carrier audio access).
class NativeBridge {
  static const MethodChannel _channel = MethodChannel('com.svaraprana.app/native');
  static bool _handlerInstalled = false;
  static SpeechCallback? _listener;

  static void setEventListener(SpeechCallback? listener) {
    _listener = listener;
    if (!_handlerInstalled) {
      _handlerInstalled = true;
      _channel.setMethodCallHandler((call) async {
        final raw = call.arguments;
        final Map<String, dynamic> map = raw is Map
            ? raw.map((k, v) => MapEntry(k.toString(), v))
            : <String, dynamic>{};
        _listener?.call(call.method, map);
      });
    }
  }

  static bool get isAndroid => !kIsWeb && defaultTargetPlatform == TargetPlatform.android;

  static Future<bool> requestMicPermission() async {
    if (!isAndroid) return false;
    try {
      final res = await _channel.invokeMethod<Map>('requestMicPermission');
      return res?['granted'] == true;
    } catch (_) {
      return false;
    }
  }

  static Future<bool> requestLocationPermission() async {
    if (!isAndroid) return false;
    try {
      final res = await _channel.invokeMethod<Map>('requestLocationPermission');
      return res?['granted'] == true;
    } catch (_) {
      return false;
    }
  }

  static Future<bool> speakText(String text, {String lang = 'kn'}) async {
    if (!isAndroid) return false;
    try {
      await _channel.invokeMethod('speakText', {'text': text, 'lang': lang});
      return true;
    } catch (_) {
      return false;
    }
  }

  static Future<void> stopTts() async {
    if (!isAndroid) return;
    try {
      await _channel.invokeMethod('stopTts');
    } catch (_) {}
  }

  static Future<String?> startSpeechRecognition({required String lang}) async {
    if (!isAndroid) return 'Speech recognition channel is available on Android devices or Web browser.';
    try {
      await _channel.invokeMethod('startSpeechRecognition', {'lang': lang});
      return null;
    } on PlatformException catch (e) {
      return e.message ?? e.code;
    } catch (e) {
      return e.toString();
    }
  }

  static Future<void> stopSpeechRecognition() async {
    if (!isAndroid) return;
    try {
      await _channel.invokeMethod('stopSpeechRecognition');
    } catch (_) {}
  }

  static Future<Map<String, dynamic>?> captureAcousticSample({int durationMs = 2500}) async {
    if (!isAndroid) return null;
    try {
      final res = await _channel.invokeMethod<Map>('captureAcousticSample', {'durationMs': durationMs});
      return res?.map((k, v) => MapEntry(k.toString(), v));
    } catch (_) {
      return null;
    }
  }

  static Future<Map<String, dynamic>> dialPhone(String phone) async {
    if (!isAndroid) {
      return {'launched': false, 'reason': 'Native carrier dialer requires Android handset.'};
    }
    try {
      final res = await _channel.invokeMethod<Map>('dialCall', {'phone': phone});
      return res?.map((k, v) => MapEntry(k.toString(), v)) ?? {'launched': true};
    } catch (e) {
      return {'launched': false, 'reason': e.toString()};
    }
  }

  static Future<Map<String, dynamic>> getCurrentLocation() async {
    if (!isAndroid) {
      return {'hasLocation': false, 'reason': 'NON_ANDROID_RUNTIME'};
    }
    try {
      final res = await _channel.invokeMethod<Map>('getCurrentLocation');
      return res?.map((k, v) => MapEntry(k.toString(), v)) ?? {'hasLocation': false};
    } catch (e) {
      return {'hasLocation': false, 'reason': e.toString()};
    }
  }

  static Future<bool> openWhatsApp({String? phone, required String message}) async {
    if (!isAndroid) return false;
    try {
      await _channel.invokeMethod('openWhatsApp', {'phone': phone ?? '', 'message': message});
      return true;
    } catch (_) {
      return false;
    }
  }

  static Future<bool> setDeviceAlarm({required int hour, required int minute, required String message}) async {
    if (!isAndroid) return false;
    try {
      await _channel.invokeMethod('setDeviceAlarm', {'hour': hour, 'minute': minute, 'message': message});
      return true;
    } catch (_) {
      return false;
    }
  }
}
