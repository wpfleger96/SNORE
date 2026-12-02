//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/date.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'device_usage_summary.g.dart';

/// Aggregated usage statistics for a device.
///
/// Properties:
/// * [firstSessionDate]
/// * [lastSessionDate]
/// * [sessionCount]
/// * [therapyModes]
/// * [totalTherapyHours] - Total therapy hours from enabled sessions, summed over the device's days (mask-on time, falling back to session span)
@BuiltValue()
abstract class DeviceUsageSummary
    implements Built<DeviceUsageSummary, DeviceUsageSummaryBuilder> {
  @BuiltValueField(wireName: r'first_session_date')
  Date? get firstSessionDate;

  @BuiltValueField(wireName: r'last_session_date')
  Date? get lastSessionDate;

  @BuiltValueField(wireName: r'session_count')
  int get sessionCount;

  @BuiltValueField(wireName: r'therapy_modes')
  BuiltList<String> get therapyModes;

  /// Total therapy hours from enabled sessions, summed over the device's days (mask-on time, falling back to session span)
  @BuiltValueField(wireName: r'total_therapy_hours')
  num get totalTherapyHours;

  DeviceUsageSummary._();

  factory DeviceUsageSummary([void updates(DeviceUsageSummaryBuilder b)]) =
      _$DeviceUsageSummary;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(DeviceUsageSummaryBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<DeviceUsageSummary> get serializer =>
      _$DeviceUsageSummarySerializer();
}

class _$DeviceUsageSummarySerializer
    implements PrimitiveSerializer<DeviceUsageSummary> {
  @override
  final Iterable<Type> types = const [DeviceUsageSummary, _$DeviceUsageSummary];

  @override
  final String wireName = r'DeviceUsageSummary';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    DeviceUsageSummary object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'first_session_date';
    yield object.firstSessionDate == null
        ? null
        : serializers.serialize(
            object.firstSessionDate,
            specifiedType: const FullType.nullable(Date),
          );
    yield r'last_session_date';
    yield object.lastSessionDate == null
        ? null
        : serializers.serialize(
            object.lastSessionDate,
            specifiedType: const FullType.nullable(Date),
          );
    yield r'session_count';
    yield serializers.serialize(
      object.sessionCount,
      specifiedType: const FullType(int),
    );
    yield r'therapy_modes';
    yield serializers.serialize(
      object.therapyModes,
      specifiedType: const FullType(BuiltList, [FullType(String)]),
    );
    yield r'total_therapy_hours';
    yield serializers.serialize(
      object.totalTherapyHours,
      specifiedType: const FullType(num),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    DeviceUsageSummary object, {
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
    required DeviceUsageSummaryBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'first_session_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(Date),
          ) as Date?;
          if (valueDes == null) continue;
          result.firstSessionDate = valueDes;
          break;
        case r'last_session_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(Date),
          ) as Date?;
          if (valueDes == null) continue;
          result.lastSessionDate = valueDes;
          break;
        case r'session_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionCount = valueDes;
          break;
        case r'therapy_modes':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(String)]),
          ) as BuiltList<String>;
          result.therapyModes.replace(valueDes);
          break;
        case r'total_therapy_hours':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.totalTherapyHours = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  DeviceUsageSummary deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = DeviceUsageSummaryBuilder();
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
