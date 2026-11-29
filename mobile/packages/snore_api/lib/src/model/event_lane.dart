//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/lane_marker.dart';
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'event_lane.g.dart';

/// EventLane
///
/// Properties:
/// * [kind]
/// * [label]
/// * [lane] - Lane key, e.g. CA or LL
/// * [markers] - Ascending by offset
@BuiltValue()
abstract class EventLane implements Built<EventLane, EventLaneBuilder> {
  @BuiltValueField(wireName: r'kind')
  EventLaneKindEnum get kind;
  // enum kindEnum {  flag,  span,  };

  @BuiltValueField(wireName: r'label')
  String get label;

  /// Lane key, e.g. CA or LL
  @BuiltValueField(wireName: r'lane')
  String get lane;

  /// Ascending by offset
  @BuiltValueField(wireName: r'markers')
  BuiltList<LaneMarker> get markers;

  EventLane._();

  factory EventLane([void updates(EventLaneBuilder b)]) = _$EventLane;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(EventLaneBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<EventLane> get serializer => _$EventLaneSerializer();
}

class _$EventLaneSerializer implements PrimitiveSerializer<EventLane> {
  @override
  final Iterable<Type> types = const [EventLane, _$EventLane];

  @override
  final String wireName = r'EventLane';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    EventLane object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'kind';
    yield serializers.serialize(
      object.kind,
      specifiedType: const FullType(EventLaneKindEnum),
    );
    yield r'label';
    yield serializers.serialize(
      object.label,
      specifiedType: const FullType(String),
    );
    yield r'lane';
    yield serializers.serialize(
      object.lane,
      specifiedType: const FullType(String),
    );
    yield r'markers';
    yield serializers.serialize(
      object.markers,
      specifiedType: const FullType(BuiltList, [FullType(LaneMarker)]),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    EventLane object, {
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
    required EventLaneBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'kind':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(EventLaneKindEnum),
          ) as EventLaneKindEnum;
          result.kind = valueDes;
          break;
        case r'label':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.label = valueDes;
          break;
        case r'lane':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.lane = valueDes;
          break;
        case r'markers':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(LaneMarker)]),
          ) as BuiltList<LaneMarker>;
          result.markers.replace(valueDes);
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  EventLane deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = EventLaneBuilder();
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

class EventLaneKindEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'flag')
  static const EventLaneKindEnum flag = _$eventLaneKindEnum_flag;
  @BuiltValueEnumConst(wireName: r'span')
  static const EventLaneKindEnum span = _$eventLaneKindEnum_span;

  static Serializer<EventLaneKindEnum> get serializer =>
      _$eventLaneKindEnumSerializer;

  const EventLaneKindEnum._(String name) : super(name);

  static BuiltSet<EventLaneKindEnum> get values => _$eventLaneKindEnumValues;
  static EventLaneKindEnum valueOf(String name) =>
      _$eventLaneKindEnumValueOf(name);
}
