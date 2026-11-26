import 'package:flutter_test/flutter_test.dart';
import 'package:svaraprana/main.dart';

void main() {
  testWidgets('SvaraPranaApp renders calm healthcare UI and navigates across tabs', (WidgetTester tester) async {
    await tester.pumpWidget(const SvaraPranaApp(autoConnectBackend: false));

    expect(find.text('SvaraPrana'), findsOneWidget);
    expect(find.text('Voice Check-In Companion'), findsOneWidget);
    expect(find.text('Start Voice Check-In'), findsOneWidget);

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
}
