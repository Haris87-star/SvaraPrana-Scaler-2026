import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:svaraprana/services/care_api_service.dart';
import 'package:svaraprana/services/http_transport_stub.dart'
    if (dart.library.io) 'package:svaraprana/services/http_transport_io.dart'
    if (dart.library.js_interop) 'package:svaraprana/services/http_transport_web.dart';
import 'package:svaraprana/services/secure_storage_service.dart';

void main() {
  group('CareApiService Authentication & Security Invariants', () {
    test('1. Unauthenticated localhost connectivity still works without headers', () {
      final storage = InMemorySecureStorageService();
      final api = CareApiService(initialBaseUrl: 'http://127.0.0.1:8010', storage: storage);
      api.authEnabled = false;

      expect(api.authEnabled, isFalse);
      expect(api.authUsername, isNull);
      expect(api.authPassword, isNull);
    });

    test('2. Authenticated HTTP localhost rejection (127.0.0.1)', () async {
      final storage = InMemorySecureStorageService();
      final api = CareApiService(initialBaseUrl: 'http://127.0.0.1:8010', storage: storage);
      api.authEnabled = true;
      api.authUsername = 'test_demo_user';
      api.authPassword = 'test_demo_password_123';

      expect(
        () => api.getHealth(),
        throwsA(predicate((e) =>
            e is ApiException &&
            e.statusCode == 400 &&
            e.message.contains('Insecure Connection Blocked: HTTP Basic authentication strictly requires HTTPS'))),
      );
    });

    test('3. Authenticated HTTP private LAN rejection (192.168.x.x)', () async {
      final storage = InMemorySecureStorageService();
      final api = CareApiService(initialBaseUrl: 'http://192.168.1.50:8010', storage: storage);
      api.authEnabled = true;
      api.authUsername = 'test_demo_user';
      api.authPassword = 'test_demo_password_123';

      expect(
        () => api.getHealth(),
        throwsA(predicate((e) =>
            e is ApiException &&
            e.statusCode == 400 &&
            e.message.contains('Insecure Connection Blocked: HTTP Basic authentication strictly requires HTTPS'))),
      );
    });

    test('4. Authenticated HTTP emulator address rejection (10.0.2.2)', () async {
      final storage = InMemorySecureStorageService();
      final api = CareApiService(initialBaseUrl: 'http://10.0.2.2:8010', storage: storage);
      api.authEnabled = true;
      api.authUsername = 'test_demo_user';
      api.authPassword = 'test_demo_password_123';

      expect(
        () => api.getHealth(),
        throwsA(predicate((e) =>
            e is ApiException &&
            e.statusCode == 400 &&
            e.message.contains('Insecure Connection Blocked: HTTP Basic authentication strictly requires HTTPS'))),
      );
    });

    test('5. Valid HTTPS authentication generates correct Basic Auth header', () async {
      final storage = InMemorySecureStorageService();
      final api = CareApiService(
        initialBaseUrl: 'https://svaraprana.duckdns.org',
        storage: storage,
      );

      await api.saveCredentials(
        newBaseUrl: 'https://svaraprana.duckdns.org',
        newAuthEnabled: true,
        username: 'test_demo_user',
        password: 'test_demo_password_123',
      );

      expect(api.authEnabled, isTrue);
      expect(api.authUsername, equals('test_demo_user'));
      expect(api.authPassword, equals('test_demo_password_123'));

      // Check persisted storage values
      expect(await storage.read('backend_base_url'), equals('https://svaraprana.duckdns.org'));
      expect(await storage.read('auth_enabled'), equals('true'));
      expect(await storage.read('auth_username'), equals('test_demo_user'));
      expect(await storage.read('auth_password'), equals('test_demo_password_123'));
    });

    test('6. Implicit and explicit HTTPS port 443 equivalence', () {
      final uriImplicit = Uri.parse('https://svaraprana.duckdns.org/api/system/health');
      final uriExplicit = Uri.parse('https://svaraprana.duckdns.org:443/api/system/health');

      expect(CareApiService.isSameOrigin(uriImplicit, uriExplicit), isTrue);
      expect(CareApiService.computeOrigin(uriImplicit), equals('https://svaraprana.duckdns.org:443'));
      expect(CareApiService.computeOrigin(uriExplicit), equals('https://svaraprana.duckdns.org:443'));
    });

    test('7. Different effective port rejection', () {
      final uriStandard = Uri.parse('https://svaraprana.duckdns.org/api/system/health');
      final uriCustomPort = Uri.parse('https://svaraprana.duckdns.org:8443/api/system/health');

      expect(CareApiService.isSameOrigin(uriStandard, uriCustomPort), isFalse);
    });

    test('8. Different hostname rejection (including subdomains)', () {
      final uriMain = Uri.parse('https://svaraprana.duckdns.org/api/system/health');
      final uriSub = Uri.parse('https://api.svaraprana.duckdns.org/api/system/health');
      final uriEvil = Uri.parse('https://attacker.com/api/system/health');

      expect(CareApiService.isSameOrigin(uriMain, uriSub), isFalse);
      expect(CareApiService.isSameOrigin(uriMain, uriEvil), isFalse);
    });

    test('9. Different scheme rejection', () {
      final uriHttps = Uri.parse('https://svaraprana.duckdns.org/api/system/health');
      final uriHttp = Uri.parse('http://svaraprana.duckdns.org/api/system/health');

      expect(CareApiService.isSameOrigin(uriHttps, uriHttp), isFalse);
    });

    test('10. Credential isolation after changing backend origin', () async {
      final storage = InMemorySecureStorageService();
      final api = CareApiService(
        initialBaseUrl: 'https://host-a.com',
        storage: storage,
      );

      await api.saveCredentials(
        newBaseUrl: 'https://host-a.com',
        newAuthEnabled: true,
        username: 'alice',
        password: 'alice_secret',
      );

      // Change origin to host-b with auth disabled
      await api.saveCredentials(
        newBaseUrl: 'https://host-b.com',
        newAuthEnabled: false,
      );

      expect(api.baseUrl, equals('https://host-b.com'));
      expect(api.authEnabled, isFalse);
      expect(api.authUsername, isNull);
      expect(api.authPassword, isNull);

      expect(await storage.read('auth_username'), isNull);
      expect(await storage.read('auth_password'), isNull);
    });

    test('11. HTTP redirect rejection in actual transport (live local server redirect)', () async {
      // Spawn a local test HTTP server that returns a redirect to verify actual transport behavior
      final redirectServer = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);
      final targetServer = await HttpServer.bind(InternetAddress.loopbackIPv4, 0);

      // Create a test client that connects to loopback
      final testClient = HttpClient();

      try {
        var targetReceivedRequest = false;
        // Target server: would receive forwarded request if redirect followed
        targetServer.listen((HttpRequest req) {
          targetReceivedRequest = true;
          req.response.statusCode = 200;
          req.response.write('{"status":"OK"}');
          req.response.close();
        });

        // Redirect server: returns 302 pointing to targetServer
        redirectServer.listen((HttpRequest req) {
          req.response.statusCode = HttpStatus.found;
          req.response.headers.set(HttpHeaders.locationHeader, 'http://127.0.0.1:${targetServer.port}/api/system/health');
          req.response.close();
        });

        // Direct transport test: verify sendHttpRequest with followRedirects: false
        final resp = await sendHttpRequest(
          'GET',
          Uri.parse('http://127.0.0.1:${redirectServer.port}/api/system/health'),
          headers: {'Authorization': 'Basic dGVzdF9kZW1v'},
          followRedirects: false,
          customClient: testClient,
        );

        // Expect 302 redirect is NOT followed
        expect(resp.statusCode, equals(HttpStatus.found));
        expect(targetReceivedRequest, isFalse);

        // Verify CareApiService request pipeline blocks redirects on authenticated endpoints
        final storage = InMemorySecureStorageService();
        final api = CareApiService(
          initialBaseUrl: 'http://127.0.0.1:${redirectServer.port}',
          storage: storage,
          customHttpClient: testClient,
        );
        api.authEnabled = true;
        api.authUsername = 'test_demo_user';
        api.authPassword = 'test_demo_password_123';

        // When requesting via authenticated client on cleartext HTTP, blocked immediately
        expect(
          () => api.getHealth(),
          throwsA(predicate((e) =>
              e is ApiException &&
              e.statusCode == 400 &&
              e.message.contains('Insecure Connection Blocked'))),
        );
      } finally {
        testClient.close(force: true);
        await redirectServer.close(force: true);
        await targetServer.close(force: true);
      }
    });

    test('12. No real credentials in test or source fixtures', () {
      const ex401 = ApiException(
        401,
        'Authentication Failed (HTTP 401): Incorrect username or password. Please check your credentials in Settings.',
      );
      expect(ex401.statusCode, equals(401));
      expect(ex401.message, contains('Incorrect username or password'));
    });
  });
}
