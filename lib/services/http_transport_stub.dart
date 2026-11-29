class HttpResponseData {
  final int statusCode;
  final String body;
  final Map<String, String>? headers;
  const HttpResponseData(this.statusCode, this.body, {this.headers});
}

Future<HttpResponseData> sendHttpRequest(
  String method,
  Uri uri, {
  String? jsonBody,
  Map<String, String>? headers,
  bool followRedirects = true,
  dynamic customClient,
  Duration timeout = const Duration(seconds: 8),
}) {
  throw UnsupportedError('HTTP transport is not implemented on this platform.');
}
