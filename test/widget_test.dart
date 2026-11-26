import 'package:flutter/foundation.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:svaraprana/main.dart';
import 'package:svaraprana/services/care_api_service.dart';

void main() {
  testWidgets('SvaraPranaApp renders calm healthcare UI and navigates across tabs', (WidgetTester tester) async {
    await tester.pumpWidget(const SvaraPranaApp(autoConnectBackend: false));

    expect(find.text('SvaraPrana'), findsOneWidget);
    expect(find.text('Voice Check-In Companion'), findsOneWidget);
    expect(find.text('Start Voice Check-In'), findsOneWidget);
    expect(find.text('Elder Voice Language'), findsOneWidget);
    expect(find.text('Caregiver Dashboard Language (Independent)'), findsOneWidget);

    await tester.tap(find.text('Medications'));
    await tester.pumpAndSettle();
    expect(find.text('Daily Medication Schedule'), findsOneWidget);
    await tester.scrollUntilVisible(find.text('Jan Aushadhi Refill Tracking'), 200.0);
    expect(find.text('Jan Aushadhi Refill Tracking'), findsOneWidget);

    await tester.tap(find.text('Care & Safety'));
    await tester.pumpAndSettle();
    expect(find.text('Emergency Escalation & Caregiver Alert'), findsOneWidget);
    await tester.scrollUntilVisible(find.text('Delete All Telemetry Data for Active Elder'), 200.0);
    expect(find.text('Delete All Telemetry Data for Active Elder'), findsOneWidget);
  });

  testWidgets('Elder and Caregiver languages remain independent without overflow', (WidgetTester tester) async {
    await tester.pumpWidget(const SvaraPranaApp(autoConnectBackend: false));

    await tester.tap(find.byKey(const ValueKey('elder_lang_kn')));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Tamil (தமிழ்)').last);
    await tester.pumpAndSettle();

    expect(find.textContaining('Elder hears & speaks: Tamil (தமிழ்)'), findsOneWidget);

    await tester.tap(find.byKey(const ValueKey('caregiver_lang_en')));
    await tester.pumpAndSettle();
    await tester.tap(find.text('Hindi (हिन्दी)').last);
    await tester.pumpAndSettle();

    expect(find.textContaining('देखभालकर्ता UI भाषा: हिन्दी'), findsOneWidget);
    expect(find.textContaining('Tamil (தமிழ்)'), findsWidgets);
  });

  test('ApiException preserves backend TTS fallback metadata', () {
    final ex = ApiException(
      503,
      'SARVAM_KEY_MISSING',
      detailMap: {
        'error_code': 'SARVAM_KEY_MISSING',
        'allow_native_fallback': true,
        'silent_english_fallback': false,
      },
    );
    expect(ex.detailMap?['allow_native_fallback'], isTrue);
    expect(ex.detailMap?['silent_english_fallback'], isFalse);
  });

  testWidgets('Smart Listening Indicator & Interrupt control render cleanly', (WidgetTester tester) async {
    await tester.pumpWidget(const SvaraPranaApp(autoConnectBackend: false));
    expect(find.text('Ready to listen'), findsOneWidget);
    expect(find.text('Speak Now'), findsOneWidget);
  });
}
