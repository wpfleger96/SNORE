//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'lane_completeness.g.dart';

/// LaneCompleteness
///
/// Properties:
/// * [derivedLargeLeakTruncated] - True when derived Large Leak spans were left out of the lane
/// * [derivedLargeLeakUnavailable] - True when any enabled session's leak data could not be decoded; derived Large Leak spans are then left out for the whole night, and the lane holds only device-recorded Large Leak events
@BuiltValue()
abstract class LaneCompleteness
    implements Built<LaneCompleteness, LaneCompletenessBuilder> {
  /// True when derived Large Leak spans were left out of the lane
  @BuiltValueField(wireName: r'derived_large_leak_truncated')
  bool get derivedLargeLeakTruncated;

  /// True when any enabled session's leak data could not be decoded; derived Large Leak spans are then left out for the whole night, and the lane holds only device-recorded Large Leak events
  @BuiltValueField(wireName: r'derived_large_leak_unavailable')
  bool get derivedLargeLeakUnavailable;

  LaneCompleteness._();

  factory LaneCompleteness([void updates(LaneCompletenessBuilder b)]) =
      _$LaneCompleteness;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(LaneCompletenessBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<LaneCompleteness> get serializer =>
      _$LaneCompletenessSerializer();
}

class _$LaneCompletenessSerializer
    implements PrimitiveSerializer<LaneCompleteness> {
  @override
  final Iterable<Type> types = const [LaneCompleteness, _$LaneCompleteness];

  @override
  final String wireName = r'LaneCompleteness';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    LaneCompleteness object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'derived_large_leak_truncated';
    yield serializers.serialize(
      object.derivedLargeLeakTruncated,
      specifiedType: const FullType(bool),
    );
    yield r'derived_large_leak_unavailable';
    yield serializers.serialize(
      object.derivedLargeLeakUnavailable,
      specifiedType: const FullType(bool),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    LaneCompleteness object, {
    FullType specifiedType = FullType.unspecified,
  }) {
    return _serializeProperties(serializers, object,
            specifiedType: specifiedType)
        .toList();
  }

  void _deserializeProperties(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
    required List<Object?> serializedList,
    required LaneCompletenessBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'derived_large_leak_truncated':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.derivedLargeLeakTruncated = valueDes;
          break;
        case r'derived_large_leak_unavailable':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.derivedLargeLeakUnavailable = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  LaneCompleteness deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = LaneCompletenessBuilder();
    final serializedList = (serialized as Iterable<Object?>).toList();
    final unhandled = <Object?>[];
    _deserializeProperties(
      serializers,
      serialized,
      specifiedType: specifiedType,
      serializedList: serializedList,
      unhandled: unhandled,
      result: result,
    );
    return result.build();
  }
}
