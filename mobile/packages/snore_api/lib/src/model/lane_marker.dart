//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'lane_marker.g.dart';

/// One event on a lane.
///
/// Properties:
/// * [durationSeconds]
/// * [eventType] - The stored event code; CAA stays CAA in the CA lane
/// * [kind] - The lane's kind
/// * [offsetSeconds] - Flag: where the tick is drawn, the event's end (start plus its recorded duration, or its start when none was recorded). Span: the span's start. Seconds from night_start
/// * [sessionId]
/// * [source_] - derived: a Large Leak span from the 24 L/min leak redline
@BuiltValue()
abstract class LaneMarker implements Built<LaneMarker, LaneMarkerBuilder> {
  @BuiltValueField(wireName: r'duration_seconds')
  num? get durationSeconds;

  /// The stored event code; CAA stays CAA in the CA lane
  @BuiltValueField(wireName: r'event_type')
  String get eventType;

  /// The lane's kind
  @BuiltValueField(wireName: r'kind')
  LaneMarkerKindEnum get kind;
  // enum kindEnum {  flag,  span,  };

  /// Flag: where the tick is drawn, the event's end (start plus its recorded duration, or its start when none was recorded). Span: the span's start. Seconds from night_start
  @BuiltValueField(wireName: r'offset_seconds')
  num get offsetSeconds;

  @BuiltValueField(wireName: r'session_id')
  int get sessionId;

  /// derived: a Large Leak span from the 24 L/min leak redline
  @BuiltValueField(wireName: r'source')
  LaneMarkerSource_Enum get source_;
  // enum source_Enum {  device,  derived,  };

  LaneMarker._();

  factory LaneMarker([void updates(LaneMarkerBuilder b)]) = _$LaneMarker;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(LaneMarkerBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<LaneMarker> get serializer => _$LaneMarkerSerializer();
}

class _$LaneMarkerSerializer implements PrimitiveSerializer<LaneMarker> {
  @override
  final Iterable<Type> types = const [LaneMarker, _$LaneMarker];

  @override
  final String wireName = r'LaneMarker';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    LaneMarker object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'duration_seconds';
    yield object.durationSeconds == null
        ? null
        : serializers.serialize(
            object.durationSeconds,
            specifiedType: const FullType.nullable(num),
          );
    yield r'event_type';
    yield serializers.serialize(
      object.eventType,
      specifiedType: const FullType(String),
    );
    yield r'kind';
    yield serializers.serialize(
      object.kind,
      specifiedType: const FullType(LaneMarkerKindEnum),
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
    yield r'source';
    yield serializers.serialize(
      object.source_,
      specifiedType: const FullType(LaneMarkerSource_Enum),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    LaneMarker object, {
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
    required LaneMarkerBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'duration_seconds':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.durationSeconds = valueDes;
          break;
        case r'event_type':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.eventType = valueDes;
          break;
        case r'kind':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(LaneMarkerKindEnum),
          ) as LaneMarkerKindEnum;
          result.kind = valueDes;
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
        case r'source':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(LaneMarkerSource_Enum),
          ) as LaneMarkerSource_Enum;
          result.source_ = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  LaneMarker deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = LaneMarkerBuilder();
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

class LaneMarkerKindEnum extends EnumClass {
  /// The lane's kind
  @BuiltValueEnumConst(wireName: r'flag')
  static const LaneMarkerKindEnum flag = _$laneMarkerKindEnum_flag;

  /// The lane's kind
  @BuiltValueEnumConst(wireName: r'span')
  static const LaneMarkerKindEnum span = _$laneMarkerKindEnum_span;

  static Serializer<LaneMarkerKindEnum> get serializer =>
      _$laneMarkerKindEnumSerializer;

  const LaneMarkerKindEnum._(String name) : super(name);

  static BuiltSet<LaneMarkerKindEnum> get values => _$laneMarkerKindEnumValues;
  static LaneMarkerKindEnum valueOf(String name) =>
      _$laneMarkerKindEnumValueOf(name);
}

class LaneMarkerSource_Enum extends EnumClass {
  /// derived: a Large Leak span from the 24 L/min leak redline
  @BuiltValueEnumConst(wireName: r'device')
  static const LaneMarkerSource_Enum device = _$laneMarkerSourceEnum_device;

  /// derived: a Large Leak span from the 24 L/min leak redline
  @BuiltValueEnumConst(wireName: r'derived')
  static const LaneMarkerSource_Enum derived = _$laneMarkerSourceEnum_derived;

  static Serializer<LaneMarkerSource_Enum> get serializer =>
      _$laneMarkerSourceEnumSerializer;

  const LaneMarkerSource_Enum._(String name) : super(name);

  static BuiltSet<LaneMarkerSource_Enum> get values =>
      _$laneMarkerSourceEnumValues;
  static LaneMarkerSource_Enum valueOf(String name) =>
      _$laneMarkerSourceEnumValueOf(name);
}
