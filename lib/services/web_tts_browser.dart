import 'dart:async';
import 'dart:js_interop';

@JS('Audio')
extension type _JsAudio._(JSObject _) implements JSObject {
  external factory _JsAudio([JSString? src]);
  external set onended(JSFunction? fn);
  external set onerror(JSFunction? fn);
  external set src(JSString value);
  external void pause();
  external JSPromise<JSAny?> play();
}

@JS('SpeechSynthesisUtterance')
extension type _JsUtterance._(JSObject _) implements JSObject {
  external factory _JsUtterance(JSString text);
  external set lang(JSString value);
  external set rate(double value);
  external set voice(_JsVoice? value);
  external set onend(JSFunction? fn);
  external set onerror(JSFunction? fn);
}

extension type _JsVoice._(JSObject _) implements JSObject {
  external JSString get lang;
  external JSString get name;
}

@JS('speechSynthesis')
external _JsSpeechSynth? get _speechSynth;

extension type _JsSpeechSynth._(JSObject _) implements JSObject {
  external JSArray<_JsVoice> getVoices();
  external void speak(_JsUtterance utterance);
  external void cancel();
  external set onvoiceschanged(JSFunction? fn);
}

_JsAudio? _activeWebAudio;

void stopWebAudio() {
  try {
    _activeWebAudio?.pause();
    _activeWebAudio?.src = ''.toJS;
  } catch (_) {}
  _activeWebAudio = null;
  try {
    _speechSynth?.cancel();
  } catch (_) {}
}

Future<bool> playWebBase64Audio(
  String audioBase64,
  String mimeType, {
  void Function()? onDone,
  void Function()? onError,
}) async {
  if (audioBase64.isEmpty) return false;
  stopWebAudio();
  try {
    final audio = _JsAudio('data:$mimeType;base64,$audioBase64'.toJS);
    _activeWebAudio = audio;
    audio.onended = (() {
      if (identical(_activeWebAudio, audio)) _activeWebAudio = null;
      onDone?.call();
    }).toJS;
    audio.onerror = (() {
      if (identical(_activeWebAudio, audio)) _activeWebAudio = null;
      onError?.call();
    }).toJS;
    await audio.play().toDart;
    return true;
  } catch (_) {
    stopWebAudio();
    return false;
  }
}

Future<Map<String, dynamic>> speakWebMatchingLocale(
  String text,
  String langCode, {
  void Function()? onDone,
  void Function()? onError,
}) async {
  final synth = _speechSynth;
  if (synth == null) {
    return {'spoken': false, 'reason': 'WEB_SPEECH_UNSUPPORTED'};
  }
  stopWebAudio();
  var voices = synth.getVoices().toDart;
  if (voices.isEmpty) {
    final c = Completer<void>();
    synth.onvoiceschanged = (() {
      synth.onvoiceschanged = null;
      if (!c.isCompleted) c.complete();
    }).toJS;
    Timer(const Duration(milliseconds: 1100), () {
      if (!c.isCompleted) c.complete();
    });
    await c.future;
    voices = synth.getVoices().toDart;
  }

  final prefix = langCode.toLowerCase().split('-').first;
  _JsVoice? matched;
  for (final v in voices) {
    final vl = v.lang.toDart.toLowerCase();
    if (vl == prefix || vl.startsWith('$prefix-')) {
      matched = v;
      break;
    }
  }
  // Never allow English voice fallback for regional script text
  if (matched == null) {
    return {'spoken': false, 'reason': 'REGIONAL_VOICE_UNAVAILABLE', 'language': langCode};
  }

  final utter = _JsUtterance(text.toJS);
  utter.voice = matched;
  utter.lang = matched.lang;
  utter.rate = 0.92;
  utter.onend = (() => onDone?.call()).toJS;
  utter.onerror = (() => onError?.call()).toJS;
  synth.speak(utter);
  return {'spoken': true, 'provider': 'browser_matching_voice', 'voice': matched.name.toDart};
}
