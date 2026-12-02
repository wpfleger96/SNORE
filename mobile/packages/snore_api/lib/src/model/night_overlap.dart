//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'night_overlap.g.dart';

/// One stretch where two or more enabled sessions record at once.
///
/// Properties:
/// * [durationSeconds]
/// * [offsetSeconds] - Seconds from night_start
/// * [sessionIds] - Sessions recording, ascending
@BuiltValue()
abstract class NightOverlap
    implements Built<NightOverlap, NightOverlapBuilder> {
  @BuiltValueField(wireName: r'duration_seconds')
  num get durationSeconds;

  /// Seconds from night_start
  @BuiltValueField(wireName: r'offset_seconds')
  num get offsetSeconds;

  /// Sessions recording, ascending
  @BuiltValueField(wireName: r'session_ids')
  BuiltList<int> get sessionIds;

  NightOverlap._();

  factory NightOverlap([void updates(NightOverlapBuilder b)]) = _$NightOverlap;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(NightOverlapBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<NightOverlap> get serializer => _$NightOverlapSerializer();
}

class _$NightOverlapSerializer implements PrimitiveSerializer<NightOverlap> {
  @override
  final Iterable<Type> types = const [NightOverlap, _$NightOverlap];

  @override
  final String wireName = r'NightOverlap';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    NightOverlap object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'duration_seconds';
    yield serializers.serialize(
      object.durationSeconds,
      specifiedType: const FullType(num),
    );
    yield r'offset_seconds';
    yield serializers.serialize(
      object.offsetSeconds,
      specifiedType: const FullType(num),
    );
    yield r'session_ids';
    yield serializers.serialize(
      object.sessionIds,
      specifiedType: const FullType(BuiltList, [FullType(int)]),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    NightOverlap object, {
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
    required NightOverlapBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'duration_seconds':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.durationSeconds = valueDes;
          break;
        case r'offset_seconds':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.offsetSeconds = valueDes;
          break;
        case r'session_ids':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(int)]),
          ) as BuiltList<int>;
          result.sessionIds.replace(valueDes);
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  NightOverlap deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = NightOverlapBuilder();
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
