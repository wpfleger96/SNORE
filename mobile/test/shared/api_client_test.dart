import 'package:flutter_test/flutter_test.dart';
import 'package:snore_api/snore_api.dart';

void main() {
  test('test_generated_client_round_trips_a_model', () {
    final api = SnoreApi();
    final original = MessageResponse((b) => b..message = 'ok');

    final json = api.serializers.serializeWith(
      MessageResponse.serializer,
      original,
    );
    final decoded = api.serializers.deserializeWith(
      MessageResponse.serializer,
      json,
    );

    expect(json, {'message': 'ok'});
    expect(decoded, original);
    expect(api.getAuthApi(), isA<AuthApi>());
  });
}
