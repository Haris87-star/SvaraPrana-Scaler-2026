import 'dart:convert';
import 'dart:io';

class HttpResponseData {
  final int statusCode;
  final String body;
  const HttpResponseData(this.statusCode, this.body);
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
Future<HttpResponseData> sendHttpRequest(
  String method,
  Uri uri, {
  String? jsonBody,
  Duration timeout = const Duration(seconds: 8),
}) async {
  final client = _getSharedClient();
  final req = await client.openUrl(method, uri).timeout(timeout);
  req.persistentConnection = true;
  req.headers.set(HttpHeaders.connectionHeader, 'keep-alive');
  req.headers.set(HttpHeaders.acceptHeader, 'application/json');
  req.headers.set(HttpHeaders.contentTypeHeader, 'application/json; charset=utf-8');
  if (jsonBody != null) {
    req.add(utf8.encode(jsonBody));
  }
  final resp = await req.close().timeout(timeout);
  final text = await resp.transform(utf8.decoder).join();
  return HttpResponseData(resp.statusCode, text);
}
