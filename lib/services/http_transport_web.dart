import 'dart:async';
import 'dart:js_interop';

class HttpResponseData {
  final int statusCode;
  final String body;
  final Map<String, String>? headers;
  const HttpResponseData(this.statusCode, this.body, {this.headers});
}

@JS('fetch')
external JSPromise<_JsResponse> _jsFetch(JSString url, _JsRequestInit init);

extension type _JsRequestInit._(JSObject _) implements JSObject {
  external factory _JsRequestInit({
    JSString method,
    JSAny? headers,
    JSString? body,
    JSString? redirect,
  });
}

extension type _JsResponse._(JSObject _) implements JSObject {
  external int get status;
  external JSString get type;
  external JSString get url;
  external bool get redirected;
  external JSPromise<JSString> text();
}

/// Browser HTTP transport using Fetch via dart:js_interop (zero external packages).
Future<HttpResponseData> sendHttpRequest(
  String method,
  Uri uri, {
  String? jsonBody,
  Map<String, String>? headers,
  bool followRedirects = true,
  dynamic customClient,
  Duration timeout = const Duration(seconds: 8),
}) async {
  final allHeaders = <String, String>{
    'Content-Type': 'application/json; charset=utf-8',
    'Accept': 'application/json',
  };
  if (headers != null) {
    allHeaders.addAll(headers);
  }
  final jsHeaders = allHeaders.jsify();
  final redirectMode = (followRedirects ? 'follow' : 'error').toJS;
  final init = jsonBody != null
      ? _JsRequestInit(
          method: method.toJS,
          headers: jsHeaders,
          body: jsonBody.toJS,
          redirect: redirectMode,
        )
      : _JsRequestInit(
          method: method.toJS,
          headers: jsHeaders,
          redirect: redirectMode,
        );
  final resp = await _jsFetch(uri.toString().toJS, init).toDart.timeout(timeout);
  if (!followRedirects && (resp.redirected || (resp.status >= 300 && resp.status < 400))) {
    throw StateError('REDIRECT_BLOCKED: Redirect detected on authenticated request.');
  }
  final text = (await resp.text().toDart.timeout(timeout)).toDart;
  return HttpResponseData(resp.status, text);
}
