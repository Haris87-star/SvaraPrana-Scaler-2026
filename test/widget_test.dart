import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:svaraprana/main.dart';
import 'package:svaraprana/services/care_api_service.dart';
import 'package:svaraprana/theme/svaraprana_theme.dart';

void main() {
  testWidgets(
    'SvaraPranaApp renders calm healthcare UI and navigates across tabs',
    (WidgetTester tester) async {
      await tester.pumpWidget(const SvaraPranaApp(autoConnectBackend: false));

      expect(find.text('SvaraPrana'), findsOneWidget);
      expect(find.text('Voice Check-In Companion'), findsOneWidget);
      expect(find.text('Start Voice Check-In'), findsOneWidget);
      expect(find.text('Elder Voice Language'), findsOneWidget);
      expect(
        find.text('Caregiver Dashboard Language (Independent)'),
        findsOneWidget,
      );

      await tester.tap(find.text('Medications'));
      await tester.pumpAndSettle();
      expect(find.text('Daily Medication Schedule'), findsOneWidget);
      await tester.scrollUntilVisible(
        find.text('Jan Aushadhi Refill Tracking'),
        200.0,
      );
      expect(find.text('Jan Aushadhi Refill Tracking'), findsOneWidget);

      await tester.tap(find.text('Care & Safety'));
      await tester.pumpAndSettle();
      expect(
        find.text('Emergency Escalation & Caregiver Alert'),
        findsOneWidget,
      );
      await tester.scrollUntilVisible(
        find.text('Delete All Telemetry Data for Active Elder'),
        200.0,
      );
      expect(
        find.text('Delete All Telemetry Data for Active Elder'),
        findsOneWidget,
      );
    },
  );

  testWidgets(
    'Elder and Caregiver languages remain independent without overflow',
    (WidgetTester tester) async {
      await tester.pumpWidget(const SvaraPranaApp(autoConnectBackend: false));

      await tester.tap(find.byKey(const ValueKey('elder_lang_kn')));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Tamil (தமிழ்)').last);
      await tester.pumpAndSettle();

      expect(
        find.textContaining('Elder hears & speaks: Tamil (தமிழ்)'),
        findsOneWidget,
      );

      await tester.tap(find.byKey(const ValueKey('caregiver_lang_en')));
      await tester.pumpAndSettle();
      await tester.tap(find.text('Hindi (हिन्दी)').last);
      await tester.pumpAndSettle();

      expect(
        find.textContaining('देखभालकर्ता UI भाषा: हिन्दी'),
        findsOneWidget,
      );
      expect(find.textContaining('Tamil (தமிழ்)'), findsWidgets);
    },
  );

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

  testWidgets('Smart Listening Indicator & Interrupt control render cleanly', (
    WidgetTester tester,
  ) async {
    await tester.pumpWidget(const SvaraPranaApp(autoConnectBackend: false));
    expect(find.text('Ready to listen'), findsOneWidget);
    expect(find.text('Speak Now'), findsOneWidget);
    expect(
      find.text('Care that listens. • Savithri Devi • Kannada (ಕನ್ನಡ)'),
      findsOneWidget,
    );
  });

  test('SvaraPranaTheme enforces Quiet Luxury Phase 5 palette tokens', () {
    expect(SvaraPranaTheme.deepForest.toARGB32(), 0xFF173C34);
    expect(SvaraPranaTheme.warmIvory.toARGB32(), 0xFFF7F4ED);
    expect(SvaraPranaTheme.champagneGold.toARGB32(), 0xFFB99A60);
    expect(SvaraPranaTheme.softSage.toARGB32(), 0xFFDCE5D8);
    expect(SvaraPranaTheme.cardPorcelain.toARGB32(), 0xFFFFFCF7);
    expect(SvaraPranaTheme.charcoalInk.toARGB32(), 0xFF222824);
    expect(SvaraPranaTheme.mutedTerracotta.toARGB32(), 0xFFAD5145);
  });

  test('CareApiService defaults cleanly to SvaraPrana port 8010', () {
    final api = CareApiService();
    expect(api.baseUrl, endsWith(':8010'));
  });

  testWidgets(
    'Daily Medication Schedule & all screens have zero RenderFlex overflow across widths and text scales',
    (WidgetTester tester) async {
      const widths = <double>[320, 360, 390, 412, 430, 900];
      const scales = <double>[1.0, 1.3, 1.5];
      final prevOnError = FlutterError.onError;
      final List<String> layoutErrors = [];
      FlutterError.onError = (FlutterErrorDetails details) {
        final msg = details.exceptionAsString();
        if (msg.contains('overflowed') || msg.contains('RenderFlex')) {
          layoutErrors.add(msg);
        } else {
          prevOnError?.call(details);
        }
      };

      try {
        for (final w in widths) {
          final h = w >= 820 ? 900.0 : 780.0;
          for (final scale in scales) {
            tester.view.physicalSize = Size(w, h);
            tester.view.devicePixelRatio = 1.0;

            await tester.pumpWidget(
              MediaQuery(
                data: MediaQueryData(
                  size: Size(w, h),
                  textScaler: TextScaler.linear(scale),
                ),
                child: SvaraPranaApp(
                  key: ValueKey('app_${w}_$scale'),
                  autoConnectBackend: false,
                ),
              ),
            );
            await tester.pumpAndSettle();

            // Tab 1: Medications — verify heading & Add Medication button never overflow
            final medNavLabel = find.text('Medications').last;
            await tester.tap(medNavLabel);
            await tester.pumpAndSettle();

            final heading = find.text('Daily Medication Schedule');
            final addBtn = find.text('Add Medication');
            expect(heading, findsOneWidget);
            expect(addBtn, findsOneWidget);

            final headRect = tester.getRect(heading);
            final btnRect = tester.getRect(addBtn);
            expect(
              btnRect.right,
              lessThanOrEqualTo(w),
              reason: 'Add Medication clipped at w=$w scale=$scale',
            );
            expect(btnRect.height, greaterThanOrEqualTo(20.0));
            final addBtnWidget = tester.widget<FilledButton>(
              find.ancestor(of: addBtn, matching: find.byType(FilledButton)),
            );
            expect(addBtnWidget, isNotNull);
            if (w < 430 && scale > 1.0) {
              expect(
                headRect.bottom,
                lessThanOrEqualTo(btnRect.top + 4.0),
                reason:
                    'Expected stacked header above button at w=$w scale=$scale',
              );
            }

            // Scroll Medications tab down cleanly
            await tester.scrollUntilVisible(
              find.text('Jan Aushadhi Refill Tracking'),
              200.0,
              scrollable: find.byType(Scrollable).last,
            );
            await tester.pumpAndSettle();

            // Tab 2: Care & Safety
            await tester.tap(find.text('Care & Safety').last);
            await tester.pumpAndSettle();
            await tester.scrollUntilVisible(
              find.text('Save Connection'),
              200.0,
              scrollable: find.byType(Scrollable).last,
            );
            await tester.pumpAndSettle();
          }
        }
        expect(
          layoutErrors,
          isEmpty,
          reason: 'RenderFlex overflows detected: $layoutErrors',
        );
      } finally {
        FlutterError.onError = prevOnError;
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      }
    },
  );

  testWidgets(
    'All 5 Caregiver Languages + Night medication dialog render cleanly at 320px width and 1.5x text scale without overflow',
    (WidgetTester tester) async {
      final prevOnError = FlutterError.onError;
      final List<String> overflowErrors = [];
      FlutterError.onError = (FlutterErrorDetails details) {
        final msg = details.exceptionAsString();
        if (msg.contains('overflowed') || msg.contains('RenderFlex')) {
          overflowErrors.add(msg);
        } else {
          prevOnError?.call(details);
        }
      };

      try {
        tester.view.physicalSize = const Size(320, 720);
        tester.view.devicePixelRatio = 1.0;

        const langs = <String>[
          'Kannada (ಕನ್ನಡ)',
          'Tamil (தமிழ்)',
          'Telugu (తెలుగు)',
          'Hindi (हिन्दी)',
          'English (India)',
        ];
        const medTabLabels = <String>[
          'ಔಷಧಿಗಳು',
          'மருந்துகள்',
          'మందులు',
          'दवाइयाँ',
          'Medications',
        ];
        const medHeadings = <String>[
          'ದೈನಂದಿನ ಔಷಧಿ ವೇಳಾಪಟ್ಟಿ',
          'தினசரி மருந்து அட்டவணை',
          'రోజువారీ మందుల పట్టిక',
          'दैनिक दवा समय-सारणी',
          'Daily Medication Schedule',
        ];

        await tester.pumpWidget(
          MediaQuery(
            data: const MediaQueryData(
              size: Size(320, 720),
              textScaler: TextScaler.linear(1.5),
            ),
            child: SvaraPranaApp(
              key: const ValueKey('app_5lang_320'),
              autoConnectBackend: false,
            ),
          ),
        );
        await tester.pumpAndSettle();

        String curCaregiverCode = 'en';
        for (int i = 0; i < langs.length; i++) {
          final ddFinder = find.byKey(
            ValueKey('caregiver_lang_$curCaregiverCode'),
          );
          await tester.ensureVisible(ddFinder);
          await tester.pumpAndSettle();
          await tester.tap(ddFinder);
          await tester.pumpAndSettle();
          final optFinder = find.text(langs[i]).last;
          await tester.ensureVisible(optFinder);
          await tester.pumpAndSettle();
          await tester.tap(optFinder);
          await tester.pumpAndSettle();
          curCaregiverCode = ['kn', 'ta', 'te', 'hi', 'en'][i];

          await tester.tap(find.text(medTabLabels[i]).last);
          await tester.pumpAndSettle();
          expect(find.text(medHeadings[i]), findsOneWidget);

          // Return to Voice Care tab for next language switch
          final voiceLabels = [
            'ಧ್ವನಿ ಆರೈಕೆ',
            'குரல் பராமரிப்பு',
            'వాయిస్ కేర్',
            'वॉइस देखभाल',
            'Voice Care',
          ];
          await tester.tap(find.text(voiceLabels[i]).last);
          await tester.pumpAndSettle();
        }

        // Open Add Medication dialog at 320px width & 1.5x scale and verify Night slot is selectable
        await tester.tap(find.text('Medications').last);
        await tester.pumpAndSettle();
        await tester.tap(find.text('Add Medication'));
        await tester.pumpAndSettle();
        await tester.tap(find.byType(DropdownButtonFormField<String>).last);
        await tester.pumpAndSettle();
        expect(find.text('Night'), findsWidgets);
        await tester.tap(find.text('Night').last);
        await tester.pumpAndSettle();
        await tester.tap(find.text('Cancel'));
        await tester.pumpAndSettle();

        expect(
          overflowErrors,
          isEmpty,
          reason: 'Localized 320px/1.5x overflows: $overflowErrors',
        );
      } finally {
        FlutterError.onError = prevOnError;
        tester.view.resetPhysicalSize();
        tester.view.resetDevicePixelRatio();
      }
    },
  );
}
