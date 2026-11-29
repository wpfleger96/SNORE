//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'event_item.g.dart';

/// EventItem
///
/// Properties:
/// * [durationSeconds]
/// * [eventType]
/// * [id]
/// * [offsetSeconds]
/// * [peakFlowLimitation]
/// * [spo2Drop]
/// * [startTime]
@BuiltValue()
abstract class EventItem implements Built<EventItem, EventItemBuilder> {
  @BuiltValueField(wireName: r'duration_seconds')
  num? get durationSeconds;

  @BuiltValueField(wireName: r'event_type')
  String get eventType;

  @BuiltValueField(wireName: r'id')
  int get id;

  @BuiltValueField(wireName: r'offset_seconds')
  num get offsetSeconds;

  @BuiltValueField(wireName: r'peak_flow_limitation')
  num? get peakFlowLimitation;

  @BuiltValueField(wireName: r'spo2_drop')
  num? get spo2Drop;

  @BuiltValueField(wireName: r'start_time')
  num get startTime;

  EventItem._();

  factory EventItem([void updates(EventItemBuilder b)]) = _$EventItem;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(EventItemBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<EventItem> get serializer => _$EventItemSerializer();
}

class _$EventItemSerializer implements PrimitiveSerializer<EventItem> {
  @override
  final Iterable<Type> types = const [EventItem, _$EventItem];

  @override
  final String wireName = r'EventItem';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    EventItem object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.durationSeconds != null) {
      yield r'duration_seconds';
      yield serializers.serialize(
        object.durationSeconds,
        specifiedType: const FullType.nullable(num),
      );
    }
    yield r'event_type';
    yield serializers.serialize(
      object.eventType,
      specifiedType: const FullType(String),
    );
    yield r'id';
    yield serializers.serialize(
      object.id,
      specifiedType: const FullType(int),
    );
    yield r'offset_seconds';
    yield serializers.serialize(
      object.offsetSeconds,
      specifiedType: const FullType(num),
    );
    if (object.peakFlowLimitation != null) {
      yield r'peak_flow_limitation';
      yield serializers.serialize(
        object.peakFlowLimitation,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.spo2Drop != null) {
      yield r'spo2_drop';
      yield serializers.serialize(
        object.spo2Drop,
        specifiedType: const FullType.nullable(num),
      );
    }
    yield r'start_time';
    yield serializers.serialize(
      object.startTime,
      specifiedType: const FullType(num),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    EventItem object, {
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
    required EventItemBuilder result,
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
        case r'id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.id = valueDes;
          break;
        case r'offset_seconds':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.offsetSeconds = valueDes;
          break;
        case r'peak_flow_limitation':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.peakFlowLimitation = valueDes;
          break;
        case r'spo2_drop':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.spo2Drop = valueDes;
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
  EventItem deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = EventItemBuilder();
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
