import 'package:flutter_test/flutter_test.dart';
import 'package:hooks_riverpod/hooks_riverpod.dart';
import 'package:snore/app.dart';

void main() {
  testWidgets('test_app_launch_shows_home_screen', (tester) async {
    await tester.pumpWidget(const ProviderScope(child: SnoreApp()));

    expect(find.text('SNORE'), findsOneWidget);
  });
}
