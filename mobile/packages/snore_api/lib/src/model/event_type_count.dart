//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'event_type_count.g.dart';

/// Event type with count and percentage.
///
/// Properties:
/// * [count] - Device-scored events of this type
/// * [eventType]
/// * [percentage] - Share of all device-scored events (%)
@BuiltValue()
abstract class EventTypeCount
    implements Built<EventTypeCount, EventTypeCountBuilder> {
  /// Device-scored events of this type
  @BuiltValueField(wireName: r'count')
  int get count;

  @BuiltValueField(wireName: r'event_type')
  String get eventType;

  /// Share of all device-scored events (%)
  @BuiltValueField(wireName: r'percentage')
  num get percentage;

  EventTypeCount._();

  factory EventTypeCount([void updates(EventTypeCountBuilder b)]) =
      _$EventTypeCount;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(EventTypeCountBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<EventTypeCount> get serializer =>
      _$EventTypeCountSerializer();
}

class _$EventTypeCountSerializer
    implements PrimitiveSerializer<EventTypeCount> {
  @override
  final Iterable<Type> types = const [EventTypeCount, _$EventTypeCount];

  @override
  final String wireName = r'EventTypeCount';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    EventTypeCount object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'count';
    yield serializers.serialize(
      object.count,
      specifiedType: const FullType(int),
    );
    yield r'event_type';
    yield serializers.serialize(
      object.eventType,
      specifiedType: const FullType(String),
    );
    yield r'percentage';
    yield serializers.serialize(
      object.percentage,
      specifiedType: const FullType(num),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    EventTypeCount object, {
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
    required EventTypeCountBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.count = valueDes;
          break;
        case r'event_type':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.eventType = valueDes;
          break;
        case r'percentage':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.percentage = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  EventTypeCount deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = EventTypeCountBuilder();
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
