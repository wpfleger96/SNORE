//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'health_kit_quantity_sample.g.dart';

/// HealthKitQuantitySample
///
/// Properties:
/// * [deviceInfo]
/// * [endTime] - Local wall-clock time with no offset, YYYY-MM-DDTHH:MM:SS. From 1970-01-01 up to, not including, 2100-01-01. Fractional seconds are truncated. A sample spans at most 2 days.
/// * [recordType]
/// * [sourceName]
/// * [sourceVersion]
/// * [startTime] - Local wall-clock time with no offset, YYYY-MM-DDTHH:MM:SS. From 1970-01-01 up to, not including, 2100-01-01. Fractional seconds are truncated. A sample spans at most 2 days.
/// * [utcOffsetSeconds]
/// * [uuid]
/// * [valueNum]
@BuiltValue()
abstract class HealthKitQuantitySample
    implements Built<HealthKitQuantitySample, HealthKitQuantitySampleBuilder> {
  @BuiltValueField(wireName: r'device_info')
  String? get deviceInfo;

  /// Local wall-clock time with no offset, YYYY-MM-DDTHH:MM:SS. From 1970-01-01 up to, not including, 2100-01-01. Fractional seconds are truncated. A sample spans at most 2 days.
  @BuiltValueField(wireName: r'end_time')
  String get endTime;

  @BuiltValueField(wireName: r'record_type')
  HealthKitQuantitySampleRecordTypeEnum get recordType;
  // enum recordTypeEnum {  HKQuantityTypeIdentifierBodyMass,  HKQuantityTypeIdentifierHeight,  HKQuantityTypeIdentifierOxygenSaturation,  HKQuantityTypeIdentifierRespiratoryRate,  HKQuantityTypeIdentifierAppleSleepingBreathingDisturbances,  };

  @BuiltValueField(wireName: r'source_name')
  String get sourceName;

  @BuiltValueField(wireName: r'source_version')
  String? get sourceVersion;

  /// Local wall-clock time with no offset, YYYY-MM-DDTHH:MM:SS. From 1970-01-01 up to, not including, 2100-01-01. Fractional seconds are truncated. A sample spans at most 2 days.
  @BuiltValueField(wireName: r'start_time')
  String get startTime;

  @BuiltValueField(wireName: r'utc_offset_seconds')
  int get utcOffsetSeconds;

  @BuiltValueField(wireName: r'uuid')
  String get uuid;

  @BuiltValueField(wireName: r'value_num')
  num get valueNum;

  HealthKitQuantitySample._();

  factory HealthKitQuantitySample(
          [void updates(HealthKitQuantitySampleBuilder b)]) =
      _$HealthKitQuantitySample;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(HealthKitQuantitySampleBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<HealthKitQuantitySample> get serializer =>
      _$HealthKitQuantitySampleSerializer();
}

class _$HealthKitQuantitySampleSerializer
    implements PrimitiveSerializer<HealthKitQuantitySample> {
  @override
  final Iterable<Type> types = const [
    HealthKitQuantitySample,
    _$HealthKitQuantitySample
  ];

  @override
  final String wireName = r'HealthKitQuantitySample';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    HealthKitQuantitySample object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.deviceInfo != null) {
      yield r'device_info';
      yield serializers.serialize(
        object.deviceInfo,
        specifiedType: const FullType.nullable(String),
      );
    }
    yield r'end_time';
    yield serializers.serialize(
      object.endTime,
      specifiedType: const FullType(String),
    );
    yield r'record_type';
    yield serializers.serialize(
      object.recordType,
      specifiedType: const FullType(HealthKitQuantitySampleRecordTypeEnum),
    );
    yield r'source_name';
    yield serializers.serialize(
      object.sourceName,
      specifiedType: const FullType(String),
    );
    if (object.sourceVersion != null) {
      yield r'source_version';
      yield serializers.serialize(
        object.sourceVersion,
        specifiedType: const FullType.nullable(String),
      );
    }
    yield r'start_time';
    yield serializers.serialize(
      object.startTime,
      specifiedType: const FullType(String),
    );
    yield r'utc_offset_seconds';
    yield serializers.serialize(
      object.utcOffsetSeconds,
      specifiedType: const FullType(int),
    );
    yield r'uuid';
    yield serializers.serialize(
      object.uuid,
      specifiedType: const FullType(String),
    );
    yield r'value_num';
    yield serializers.serialize(
      object.valueNum,
      specifiedType: const FullType(num),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    HealthKitQuantitySample object, {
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
    required HealthKitQuantitySampleBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'device_info':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.deviceInfo = valueDes;
          break;
        case r'end_time':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.endTime = valueDes;
          break;
        case r'record_type':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType(HealthKitQuantitySampleRecordTypeEnum),
          ) as HealthKitQuantitySampleRecordTypeEnum;
          result.recordType = valueDes;
          break;
        case r'source_name':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.sourceName = valueDes;
          break;
        case r'source_version':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.sourceVersion = valueDes;
          break;
        case r'start_time':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.startTime = valueDes;
          break;
        case r'utc_offset_seconds':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.utcOffsetSeconds = valueDes;
          break;
        case r'uuid':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.uuid = valueDes;
          break;
        case r'value_num':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.valueNum = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  HealthKitQuantitySample deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = HealthKitQuantitySampleBuilder();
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

class HealthKitQuantitySampleRecordTypeEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'HKQuantityTypeIdentifierBodyMass')
  static const HealthKitQuantitySampleRecordTypeEnum
      hKQuantityTypeIdentifierBodyMass =
      _$healthKitQuantitySampleRecordTypeEnum_hKQuantityTypeIdentifierBodyMass;
  @BuiltValueEnumConst(wireName: r'HKQuantityTypeIdentifierHeight')
  static const HealthKitQuantitySampleRecordTypeEnum
      hKQuantityTypeIdentifierHeight =
      _$healthKitQuantitySampleRecordTypeEnum_hKQuantityTypeIdentifierHeight;
  @BuiltValueEnumConst(wireName: r'HKQuantityTypeIdentifierOxygenSaturation')
  static const HealthKitQuantitySampleRecordTypeEnum
      hKQuantityTypeIdentifierOxygenSaturation =
      _$healthKitQuantitySampleRecordTypeEnum_hKQuantityTypeIdentifierOxygenSaturation;
  @BuiltValueEnumConst(wireName: r'HKQuantityTypeIdentifierRespiratoryRate')
  static const HealthKitQuantitySampleRecordTypeEnum
      hKQuantityTypeIdentifierRespiratoryRate =
      _$healthKitQuantitySampleRecordTypeEnum_hKQuantityTypeIdentifierRespiratoryRate;
  @BuiltValueEnumConst(
      wireName: r'HKQuantityTypeIdentifierAppleSleepingBreathingDisturbances')
  static const HealthKitQuantitySampleRecordTypeEnum
      hKQuantityTypeIdentifierAppleSleepingBreathingDisturbances =
      _$healthKitQuantitySampleRecordTypeEnum_hKQuantityTypeIdentifierAppleSleepingBreathingDisturbances;

  static Serializer<HealthKitQuantitySampleRecordTypeEnum> get serializer =>
      _$healthKitQuantitySampleRecordTypeEnumSerializer;

  const HealthKitQuantitySampleRecordTypeEnum._(String name) : super(name);

  static BuiltSet<HealthKitQuantitySampleRecordTypeEnum> get values =>
      _$healthKitQuantitySampleRecordTypeEnumValues;
  static HealthKitQuantitySampleRecordTypeEnum valueOf(String name) =>
      _$healthKitQuantitySampleRecordTypeEnumValueOf(name);
}
