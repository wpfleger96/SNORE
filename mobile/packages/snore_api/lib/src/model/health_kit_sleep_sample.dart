//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'health_kit_sleep_sample.g.dart';

/// HealthKitSleepSample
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
/// * [valueText]
@BuiltValue()
abstract class HealthKitSleepSample
    implements Built<HealthKitSleepSample, HealthKitSleepSampleBuilder> {
  @BuiltValueField(wireName: r'device_info')
  String? get deviceInfo;

  /// Local wall-clock time with no offset, YYYY-MM-DDTHH:MM:SS. From 1970-01-01 up to, not including, 2100-01-01. Fractional seconds are truncated. A sample spans at most 2 days.
  @BuiltValueField(wireName: r'end_time')
  String get endTime;

  @BuiltValueField(wireName: r'record_type')
  HealthKitSleepSampleRecordTypeEnum get recordType;
  // enum recordTypeEnum {  HKCategoryTypeIdentifierSleepAnalysis,  };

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

  @BuiltValueField(wireName: r'value_text')
  HealthKitSleepSampleValueTextEnum get valueText;
  // enum valueTextEnum {  InBed,  AsleepUnspecified,  Awake,  AsleepCore,  AsleepDeep,  AsleepREM,  };

  HealthKitSleepSample._();

  factory HealthKitSleepSample([void updates(HealthKitSleepSampleBuilder b)]) =
      _$HealthKitSleepSample;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(HealthKitSleepSampleBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<HealthKitSleepSample> get serializer =>
      _$HealthKitSleepSampleSerializer();
}

class _$HealthKitSleepSampleSerializer
    implements PrimitiveSerializer<HealthKitSleepSample> {
  @override
  final Iterable<Type> types = const [
    HealthKitSleepSample,
    _$HealthKitSleepSample
  ];

  @override
  final String wireName = r'HealthKitSleepSample';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    HealthKitSleepSample object, {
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
      specifiedType: const FullType(HealthKitSleepSampleRecordTypeEnum),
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
    yield r'value_text';
    yield serializers.serialize(
      object.valueText,
      specifiedType: const FullType(HealthKitSleepSampleValueTextEnum),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    HealthKitSleepSample object, {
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
    required HealthKitSleepSampleBuilder result,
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
            specifiedType: const FullType(HealthKitSleepSampleRecordTypeEnum),
          ) as HealthKitSleepSampleRecordTypeEnum;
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
        case r'value_text':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(HealthKitSleepSampleValueTextEnum),
          ) as HealthKitSleepSampleValueTextEnum;
          result.valueText = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  HealthKitSleepSample deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = HealthKitSleepSampleBuilder();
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

class HealthKitSleepSampleRecordTypeEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'HKCategoryTypeIdentifierSleepAnalysis')
  static const HealthKitSleepSampleRecordTypeEnum
      hKCategoryTypeIdentifierSleepAnalysis =
      _$healthKitSleepSampleRecordTypeEnum_hKCategoryTypeIdentifierSleepAnalysis;

  static Serializer<HealthKitSleepSampleRecordTypeEnum> get serializer =>
      _$healthKitSleepSampleRecordTypeEnumSerializer;

  const HealthKitSleepSampleRecordTypeEnum._(String name) : super(name);

  static BuiltSet<HealthKitSleepSampleRecordTypeEnum> get values =>
      _$healthKitSleepSampleRecordTypeEnumValues;
  static HealthKitSleepSampleRecordTypeEnum valueOf(String name) =>
      _$healthKitSleepSampleRecordTypeEnumValueOf(name);
}

class HealthKitSleepSampleValueTextEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'InBed')
  static const HealthKitSleepSampleValueTextEnum inBed =
      _$healthKitSleepSampleValueTextEnum_inBed;
  @BuiltValueEnumConst(wireName: r'AsleepUnspecified')
  static const HealthKitSleepSampleValueTextEnum asleepUnspecified =
      _$healthKitSleepSampleValueTextEnum_asleepUnspecified;
  @BuiltValueEnumConst(wireName: r'Awake')
  static const HealthKitSleepSampleValueTextEnum awake =
      _$healthKitSleepSampleValueTextEnum_awake;
  @BuiltValueEnumConst(wireName: r'AsleepCore')
  static const HealthKitSleepSampleValueTextEnum asleepCore =
      _$healthKitSleepSampleValueTextEnum_asleepCore;
  @BuiltValueEnumConst(wireName: r'AsleepDeep')
  static const HealthKitSleepSampleValueTextEnum asleepDeep =
      _$healthKitSleepSampleValueTextEnum_asleepDeep;
  @BuiltValueEnumConst(wireName: r'AsleepREM')
  static const HealthKitSleepSampleValueTextEnum asleepREM =
      _$healthKitSleepSampleValueTextEnum_asleepREM;

  static Serializer<HealthKitSleepSampleValueTextEnum> get serializer =>
      _$healthKitSleepSampleValueTextEnumSerializer;

  const HealthKitSleepSampleValueTextEnum._(String name) : super(name);

  static BuiltSet<HealthKitSleepSampleValueTextEnum> get values =>
      _$healthKitSleepSampleValueTextEnumValues;
  static HealthKitSleepSampleValueTextEnum valueOf(String name) =>
      _$healthKitSleepSampleValueTextEnumValueOf(name);
}
