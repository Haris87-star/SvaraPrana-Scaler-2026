import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

/// Abstract contract for secure key-value storage.
abstract class SecureStorageService {
  Future<void> write(String key, String value);
  Future<String?> read(String key);
  Future<void> delete(String key);
  Future<void> deleteAll();
}

/// In-memory storage for test environments or web/desktop fallbacks.
class InMemorySecureStorageService implements SecureStorageService {
  final Map<String, String> _storage = <String, String>{};

  @override
  Future<void> write(String key, String value) async {
    _storage[key] = value;
  }

  @override
  Future<String?> read(String key) async {
    return _storage[key];
  }

  @override
  Future<void> delete(String key) async {
    _storage.remove(key);
  }

  @override
  Future<void> deleteAll() async {
    _storage.clear();
  }
}

/// Production Android Keystore-backed secure storage via MethodChannel.
/// On non-Android platforms or if native channel is unavailable, delegates to fallback storage.
class AndroidKeystoreSecureStorageService implements SecureStorageService {
  static const MethodChannel _channel = MethodChannel('com.svaraprana.app/secure_storage');
  final SecureStorageService _fallback;

  AndroidKeystoreSecureStorageService({SecureStorageService? fallback})
      : _fallback = fallback ?? InMemorySecureStorageService();

  bool get _isAndroid => !kIsWeb && defaultTargetPlatform == TargetPlatform.android;

  @override
  Future<void> write(String key, String value) async {
    if (!_isAndroid) {
      await _fallback.write(key, value);
      return;
    }
    try {
      await _channel.invokeMethod('write', {'key': key, 'value': value});
    } catch (_) {
      // Fallback if Keystore or channel fails
      await _fallback.write(key, value);
    }
  }

  @override
  Future<String?> read(String key) async {
    if (!_isAndroid) {
      return _fallback.read(key);
    }
    try {
      final res = await _channel.invokeMethod<String>('read', {'key': key});
      return res ?? await _fallback.read(key);
    } catch (_) {
      return _fallback.read(key);
    }
  }

  @override
  Future<void> delete(String key) async {
    if (!_isAndroid) {
      await _fallback.delete(key);
      return;
    }
    try {
      await _channel.invokeMethod('delete', {'key': key});
    } catch (_) {}
    await _fallback.delete(key);
  }

  @override
  Future<void> deleteAll() async {
    if (!_isAndroid) {
      await _fallback.deleteAll();
      return;
    }
    try {
      await _channel.invokeMethod('deleteAll');
    } catch (_) {}
    await _fallback.deleteAll();
  }
}
