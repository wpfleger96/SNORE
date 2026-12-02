//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'event_comparison_detail.g.dart';

/// Detail of a single unmatched event in a comparison.
///
/// Properties:
/// * [confidence]
/// * [duration] - Event duration (seconds), 0 when the device recorded none; experimental for programmatic events
/// * [eventType] - Event type (OA, CA, MA, H, etc.)
/// * [flowReduction]
/// * [source_] - Event source (machine/programmatic)
/// * [startTime] - Event start time in seconds from session start
@BuiltValue()
abstract class EventComparisonDetail
    implements Built<EventComparisonDetail, EventComparisonDetailBuilder> {
  @BuiltValueField(wireName: r'confidence')
  num? get confidence;

  /// Event duration (seconds), 0 when the device recorded none; experimental for programmatic events
  @BuiltValueField(wireName: r'duration')
  num get duration;

  /// Event type (OA, CA, MA, H, etc.)
  @BuiltValueField(wireName: r'event_type')
  String get eventType;

  @BuiltValueField(wireName: r'flow_reduction')
  num? get flowReduction;

  /// Event source (machine/programmatic)
  @BuiltValueField(wireName: r'source')
  EventComparisonDetailSource_Enum get source_;
  // enum source_Enum {  machine,  programmatic,  };

  /// Event start time in seconds from session start
  @BuiltValueField(wireName: r'start_time')
  num get startTime;

  EventComparisonDetail._();

  factory EventComparisonDetail(
      [void updates(EventComparisonDetailBuilder b)]) = _$EventComparisonDetail;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(EventComparisonDetailBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<EventComparisonDetail> get serializer =>
      _$EventComparisonDetailSerializer();
}

class _$EventComparisonDetailSerializer
    implements PrimitiveSerializer<EventComparisonDetail> {
  @override
  final Iterable<Type> types = const [
    EventComparisonDetail,
    _$EventComparisonDetail
  ];

  @override
  final String wireName = r'EventComparisonDetail';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    EventComparisonDetail object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.confidence != null) {
      yield r'confidence';
      yield serializers.serialize(
        object.confidence,
        specifiedType: const FullType.nullable(num),
      );
    }
    yield r'duration';
    yield serializers.serialize(
      object.duration,
      specifiedType: const FullType(num),
    );
    yield r'event_type';
    yield serializers.serialize(
      object.eventType,
      specifiedType: const FullType(String),
    );
    if (object.flowReduction != null) {
      yield r'flow_reduction';
      yield serializers.serialize(
        object.flowReduction,
        specifiedType: const FullType.nullable(num),
      );
    }
    yield r'source';
    yield serializers.serialize(
      object.source_,
      specifiedType: const FullType(EventComparisonDetailSource_Enum),
    );
    yield r'start_time';
    yield serializers.serialize(
      object.startTime,
      specifiedType: const FullType(num),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    EventComparisonDetail object, {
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
    required EventComparisonDetailBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'confidence':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.confidence = valueDes;
          break;
        case r'duration':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.duration = valueDes;
          break;
        case r'event_type':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.eventType = valueDes;
          break;
        case r'flow_reduction':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.flowReduction = valueDes;
          break;
        case r'source':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(EventComparisonDetailSource_Enum),
          ) as EventComparisonDetailSource_Enum;
          result.source_ = valueDes;
          break;
        case r'start_time':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.startTime = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  EventComparisonDetail deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = EventComparisonDetailBuilder();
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

class EventComparisonDetailSource_Enum extends EnumClass {
  /// Event source (machine/programmatic)
  @BuiltValueEnumConst(wireName: r'machine')
  static const EventComparisonDetailSource_Enum machine =
      _$eventComparisonDetailSourceEnum_machine;

  /// Event source (machine/programmatic)
  @BuiltValueEnumConst(wireName: r'programmatic')
  static const EventComparisonDetailSource_Enum programmatic =
      _$eventComparisonDetailSourceEnum_programmatic;

  static Serializer<EventComparisonDetailSource_Enum> get serializer =>
      _$eventComparisonDetailSourceEnumSerializer;

  const EventComparisonDetailSource_Enum._(String name) : super(name);

  static BuiltSet<EventComparisonDetailSource_Enum> get values =>
      _$eventComparisonDetailSourceEnumValues;
  static EventComparisonDetailSource_Enum valueOf(String name) =>
      _$eventComparisonDetailSourceEnumValueOf(name);
}
