//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'night_session.g.dart';

/// An enabled session placed on the night's axis.
///
/// Properties:
/// * [durationSeconds]
/// * [offsetSeconds] - Seconds from night_start
/// * [sessionId]
@BuiltValue()
abstract class NightSession
    implements Built<NightSession, NightSessionBuilder> {
  @BuiltValueField(wireName: r'duration_seconds')
  num get durationSeconds;

  /// Seconds from night_start
  @BuiltValueField(wireName: r'offset_seconds')
  num get offsetSeconds;

  @BuiltValueField(wireName: r'session_id')
  int get sessionId;

  NightSession._();

  factory NightSession([void updates(NightSessionBuilder b)]) = _$NightSession;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(NightSessionBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<NightSession> get serializer => _$NightSessionSerializer();
}

class _$NightSessionSerializer implements PrimitiveSerializer<NightSession> {
  @override
  final Iterable<Type> types = const [NightSession, _$NightSession];

  @override
  final String wireName = r'NightSession';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    NightSession object, {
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
    yield r'session_id';
    yield serializers.serialize(
      object.sessionId,
      specifiedType: const FullType(int),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    NightSession object, {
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
    required NightSessionBuilder result,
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
        case r'session_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionId = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  NightSession deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = NightSessionBuilder();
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
