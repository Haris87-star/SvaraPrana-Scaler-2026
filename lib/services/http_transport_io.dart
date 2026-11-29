import 'dart:convert';
import 'dart:io';

class HttpResponseData {
  final int statusCode;
  final String body;
  final Map<String, String>? headers;
  const HttpResponseData(this.statusCode, this.body, {this.headers});
}

HttpClient? _sharedHttpClient;

HttpClient _getSharedClient() {
  return _sharedHttpClient ??=
      HttpClient()
        ..connectionTimeout = const Duration(seconds: 8)
        ..idleTimeout = const Duration(seconds: 30)
        ..maxConnectionsPerHost = 6;
}

/// Persistent keep-alive HTTP transport using dart:io HttpClient.
/// Supports custom headers (including Authorization for Basic Auth).
Future<HttpResponseData> sendHttpRequest(
  String method,
  Uri uri, {
  String? jsonBody,
  Map<String, String>? headers,
  bool followRedirects = true,
  HttpClient? customClient,
  Duration timeout = const Duration(seconds: 8),
}) async {
  final client = customClient ?? _getSharedClient();
  final req = await client.openUrl(method, uri).timeout(timeout);
  req.followRedirects = followRedirects;
  req.maxRedirects = followRedirects ? 5 : 0;
  req.persistentConnection = true;
  req.headers.set(HttpHeaders.connectionHeader, 'keep-alive');
  req.headers.set(HttpHeaders.acceptHeader, 'application/json');
  req.headers.set(HttpHeaders.contentTypeHeader, 'application/json; charset=utf-8');

  if (headers != null) {
    headers.forEach((name, value) {
      req.headers.set(name, value);
    });
  }

  if (jsonBody != null) {
    req.add(utf8.encode(jsonBody));
  }
  final resp = await req.close().timeout(timeout);
  final text = await resp.transform(utf8.decoder).join();

  final respHeaders = <String, String>{};
  resp.headers.forEach((name, values) {
    respHeaders[name] = values.join(', ');
  });

  return HttpResponseData(resp.statusCode, text, headers: respHeaders);
}
