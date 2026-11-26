import 'dart:async';
import 'dart:js_interop';

class HttpResponseData {
  final int statusCode;
  final String body;
  const HttpResponseData(this.statusCode, this.body);
}

@JS('fetch')
external JSPromise<_JsResponse> _jsFetch(JSString url, _JsRequestInit init);

extension type _JsRequestInit._(JSObject _) implements JSObject {
  external factory _JsRequestInit({
    JSString method,
    JSAny? headers,
    JSString? body,
  });
}

extension type _JsResponse._(JSObject _) implements JSObject {
  external int get status;
  external JSPromise<JSString> text();
}

/// Browser HTTP transport using Fetch via dart:js_interop (zero external packages).
Future<HttpResponseData> sendHttpRequest(
  String method,
  Uri uri, {
  String? jsonBody,
  Duration timeout = const Duration(seconds: 8),
}) async {
  final headers = <String, String>{
    'Content-Type': 'application/json; charset=utf-8',
  }.jsify();
  final init = jsonBody != null
      ? _JsRequestInit(
          method: method.toJS,
          headers: headers,
          body: jsonBody.toJS,
        )
      : _JsRequestInit(
          method: method.toJS,
          headers: headers,
        );
  final resp = await _jsFetch(uri.toString().toJS, init).toDart.timeout(timeout);
  final text = (await resp.text().toDart.timeout(timeout)).toDart;
  return HttpResponseData(resp.status, text);
}
