class HttpResponseData {
  final int statusCode;
  final String body;
  const HttpResponseData(this.statusCode, this.body);
}

Future<HttpResponseData> sendHttpRequest(
  String method,
  Uri uri, {
  String? jsonBody,
  Duration timeout = const Duration(seconds: 8),
}) {
  throw UnsupportedError('HTTP transport is not implemented on this platform.');
}
