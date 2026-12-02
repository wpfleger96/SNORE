//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/date.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'session_list_item.g.dart';

/// Single session item in a list view.
///
/// Properties:
/// * [ahi]
/// * [durationHours] - Session duration in hours
/// * [enabled] - Whether session is enabled for stats
/// * [id] - Session database ID
/// * [manufacturer] - Device manufacturer
/// * [model] - Device model
/// * [serialNumber] - Device serial number
/// * [startTime] - Session start timestamp
/// * [therapyDay] - Therapy day (noon-cutoff date): sessions before 12:00 belong to the previous calendar day
@BuiltValue()
abstract class SessionListItem
    implements Built<SessionListItem, SessionListItemBuilder> {
  @BuiltValueField(wireName: r'ahi')
  num? get ahi;

  /// Session duration in hours
  @BuiltValueField(wireName: r'duration_hours')
  num get durationHours;

  /// Whether session is enabled for stats
  @BuiltValueField(wireName: r'enabled')
  bool get enabled;

  /// Session database ID
  @BuiltValueField(wireName: r'id')
  int get id;

  /// Device manufacturer
  @BuiltValueField(wireName: r'manufacturer')
  String get manufacturer;

  /// Device model
  @BuiltValueField(wireName: r'model')
  String get model;

  /// Device serial number
  @BuiltValueField(wireName: r'serial_number')
  String get serialNumber;

  /// Session start timestamp
  @BuiltValueField(wireName: r'start_time')
  DateTime get startTime;

  /// Therapy day (noon-cutoff date): sessions before 12:00 belong to the previous calendar day
  @BuiltValueField(wireName: r'therapy_day')
  Date get therapyDay;

  SessionListItem._();

  factory SessionListItem([void updates(SessionListItemBuilder b)]) =
      _$SessionListItem;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(SessionListItemBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<SessionListItem> get serializer =>
      _$SessionListItemSerializer();
}

class _$SessionListItemSerializer
    implements PrimitiveSerializer<SessionListItem> {
  @override
  final Iterable<Type> types = const [SessionListItem, _$SessionListItem];

  @override
  final String wireName = r'SessionListItem';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    SessionListItem object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.ahi != null) {
      yield r'ahi';
      yield serializers.serialize(
        object.ahi,
        specifiedType: const FullType.nullable(num),
      );
    }
    yield r'duration_hours';
    yield serializers.serialize(
      object.durationHours,
      specifiedType: const FullType(num),
    );
    yield r'enabled';
    yield serializers.serialize(
      object.enabled,
      specifiedType: const FullType(bool),
    );
    yield r'id';
    yield serializers.serialize(
      object.id,
      specifiedType: const FullType(int),
    );
    yield r'manufacturer';
    yield serializers.serialize(
      object.manufacturer,
      specifiedType: const FullType(String),
    );
    yield r'model';
    yield serializers.serialize(
      object.model,
      specifiedType: const FullType(String),
    );
    yield r'serial_number';
    yield serializers.serialize(
      object.serialNumber,
      specifiedType: const FullType(String),
    );
    yield r'start_time';
    yield serializers.serialize(
      object.startTime,
      specifiedType: const FullType(DateTime),
    );
    yield r'therapy_day';
    yield serializers.serialize(
      object.therapyDay,
      specifiedType: const FullType(Date),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    SessionListItem object, {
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
    required SessionListItemBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'ahi':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.ahi = valueDes;
          break;
        case r'duration_hours':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.durationHours = valueDes;
          break;
        case r'enabled':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.enabled = valueDes;
          break;
        case r'id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.id = valueDes;
          break;
        case r'manufacturer':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.manufacturer = valueDes;
          break;
        case r'model':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.model = valueDes;
          break;
        case r'serial_number':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.serialNumber = valueDes;
          break;
        case r'start_time':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(DateTime),
          ) as DateTime;
          result.startTime = valueDes;
          break;
        case r'therapy_day':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(Date),
          ) as Date;
          result.therapyDay = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  SessionListItem deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = SessionListItemBuilder();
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
