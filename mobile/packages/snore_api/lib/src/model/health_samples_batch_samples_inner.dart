//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/health_kit_quantity_sample.dart';
import 'package:snore_api/src/model/health_kit_sleep_sample.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';
import 'package:one_of/one_of.dart';

part 'health_samples_batch_samples_inner.g.dart';

/// HealthSamplesBatchSamplesInner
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
/// * [valueNum]
@BuiltValue()
abstract class HealthSamplesBatchSamplesInner
    implements
        Built<HealthSamplesBatchSamplesInner,
            HealthSamplesBatchSamplesInnerBuilder> {
  /// One Of [HealthKitQuantitySample], [HealthKitSleepSample]
  OneOf get oneOf;

  static const String discriminatorFieldName = r'record_type';

  static const Map<String, Type> discriminatorMapping = {
    r'HKCategoryTypeIdentifierSleepAnalysis': HealthKitSleepSample,
    r'HKQuantityTypeIdentifierAppleSleepingBreathingDisturbances':
        HealthKitQuantitySample,
    r'HKQuantityTypeIdentifierBodyMass': HealthKitQuantitySample,
    r'HKQuantityTypeIdentifierHeight': HealthKitQuantitySample,
    r'HKQuantityTypeIdentifierOxygenSaturation': HealthKitQuantitySample,
    r'HKQuantityTypeIdentifierRespiratoryRate': HealthKitQuantitySample,
  };

  HealthSamplesBatchSamplesInner._();

  factory HealthSamplesBatchSamplesInner(
          [void updates(HealthSamplesBatchSamplesInnerBuilder b)]) =
      _$HealthSamplesBatchSamplesInner;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(HealthSamplesBatchSamplesInnerBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<HealthSamplesBatchSamplesInner> get serializer =>
      _$HealthSamplesBatchSamplesInnerSerializer();
}

extension HealthSamplesBatchSamplesInnerDiscriminatorExt
    on HealthSamplesBatchSamplesInner {
  String? get discriminatorValue {
    if (this is HealthKitSleepSample) {
      return r'HKCategoryTypeIdentifierSleepAnalysis';
    }
    if (this is HealthKitQuantitySample) {
      return r'HKQuantityTypeIdentifierAppleSleepingBreathingDisturbances';
    }
    if (this is HealthKitQuantitySample) {
      return r'HKQuantityTypeIdentifierBodyMass';
    }
    if (this is HealthKitQuantitySample) {
      return r'HKQuantityTypeIdentifierHeight';
    }
    if (this is HealthKitQuantitySample) {
      return r'HKQuantityTypeIdentifierOxygenSaturation';
    }
    if (this is HealthKitQuantitySample) {
      return r'HKQuantityTypeIdentifierRespiratoryRate';
    }
    return null;
  }
}

extension HealthSamplesBatchSamplesInnerBuilderDiscriminatorExt
    on HealthSamplesBatchSamplesInnerBuilder {
  String? get discriminatorValue {
    if (this is HealthKitSleepSampleBuilder) {
      return r'HKCategoryTypeIdentifierSleepAnalysis';
    }
    if (this is HealthKitQuantitySampleBuilder) {
      return r'HKQuantityTypeIdentifierAppleSleepingBreathingDisturbances';
    }
    if (this is HealthKitQuantitySampleBuilder) {
      return r'HKQuantityTypeIdentifierBodyMass';
    }
    if (this is HealthKitQuantitySampleBuilder) {
      return r'HKQuantityTypeIdentifierHeight';
    }
    if (this is HealthKitQuantitySampleBuilder) {
      return r'HKQuantityTypeIdentifierOxygenSaturation';
    }
    if (this is HealthKitQuantitySampleBuilder) {
      return r'HKQuantityTypeIdentifierRespiratoryRate';
    }
    return null;
  }
}

class _$HealthSamplesBatchSamplesInnerSerializer
    implements PrimitiveSerializer<HealthSamplesBatchSamplesInner> {
  @override
  final Iterable<Type> types = const [
    HealthSamplesBatchSamplesInner,
    _$HealthSamplesBatchSamplesInner
  ];

  @override
  final String wireName = r'HealthSamplesBatchSamplesInner';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    HealthSamplesBatchSamplesInner object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {}

  @override
  Object serialize(
    Serializers serializers,
    HealthSamplesBatchSamplesInner object, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final oneOf = object.oneOf;
    return serializers.serialize(oneOf.value,
        specifiedType: FullType(oneOf.valueType))!;
  }

  @override
  HealthSamplesBatchSamplesInner deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = HealthSamplesBatchSamplesInnerBuilder();
    Object? oneOfDataSrc;
    final serializedList = (serialized as Iterable<Object?>).toList();
    final discIndex = serializedList
            .indexOf(HealthSamplesBatchSamplesInner.discriminatorFieldName) +
        1;
    final discValue = serializers.deserialize(serializedList[discIndex],
        specifiedType: FullType(String)) as String;
    oneOfDataSrc = serialized;
    final oneOfTypes = [
      HealthKitSleepSample,
      HealthKitQuantitySample,
      HealthKitQuantitySample,
      HealthKitQuantitySample,
      HealthKitQuantitySample,
      HealthKitQuantitySample,
    ];
    Object oneOfResult;
    Type oneOfType;
    switch (discValue) {
      case r'HKCategoryTypeIdentifierSleepAnalysis':
        oneOfResult = serializers.deserialize(
          oneOfDataSrc,
          specifiedType: FullType(HealthKitSleepSample),
        ) as HealthKitSleepSample;
        oneOfType = HealthKitSleepSample;
        break;
      case r'HKQuantityTypeIdentifierAppleSleepingBreathingDisturbances':
        oneOfResult = serializers.deserialize(
          oneOfDataSrc,
          specifiedType: FullType(HealthKitQuantitySample),
        ) as HealthKitQuantitySample;
        oneOfType = HealthKitQuantitySample;
        break;
      case r'HKQuantityTypeIdentifierBodyMass':
        oneOfResult = serializers.deserialize(
          oneOfDataSrc,
          specifiedType: FullType(HealthKitQuantitySample),
        ) as HealthKitQuantitySample;
        oneOfType = HealthKitQuantitySample;
        break;
      case r'HKQuantityTypeIdentifierHeight':
        oneOfResult = serializers.deserialize(
          oneOfDataSrc,
          specifiedType: FullType(HealthKitQuantitySample),
        ) as HealthKitQuantitySample;
        oneOfType = HealthKitQuantitySample;
        break;
      case r'HKQuantityTypeIdentifierOxygenSaturation':
        oneOfResult = serializers.deserialize(
          oneOfDataSrc,
          specifiedType: FullType(HealthKitQuantitySample),
        ) as HealthKitQuantitySample;
        oneOfType = HealthKitQuantitySample;
        break;
      case r'HKQuantityTypeIdentifierRespiratoryRate':
        oneOfResult = serializers.deserialize(
          oneOfDataSrc,
          specifiedType: FullType(HealthKitQuantitySample),
        ) as HealthKitQuantitySample;
        oneOfType = HealthKitQuantitySample;
        break;
      default:
        throw UnsupportedError(
            "Couldn't deserialize oneOf for the discriminator value: ${discValue}");
    }
    result.oneOf = OneOfDynamic(
        typeIndex: oneOfTypes.indexOf(oneOfType),
        types: oneOfTypes,
        value: oneOfResult);
    return result.build();
  }
}

class HealthSamplesBatchSamplesInnerRecordTypeEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'HKQuantityTypeIdentifierBodyMass')
  static const HealthSamplesBatchSamplesInnerRecordTypeEnum
      hKQuantityTypeIdentifierBodyMass =
      _$healthSamplesBatchSamplesInnerRecordTypeEnum_hKQuantityTypeIdentifierBodyMass;
  @BuiltValueEnumConst(wireName: r'HKQuantityTypeIdentifierHeight')
  static const HealthSamplesBatchSamplesInnerRecordTypeEnum
      hKQuantityTypeIdentifierHeight =
      _$healthSamplesBatchSamplesInnerRecordTypeEnum_hKQuantityTypeIdentifierHeight;
  @BuiltValueEnumConst(wireName: r'HKQuantityTypeIdentifierOxygenSaturation')
  static const HealthSamplesBatchSamplesInnerRecordTypeEnum
      hKQuantityTypeIdentifierOxygenSaturation =
      _$healthSamplesBatchSamplesInnerRecordTypeEnum_hKQuantityTypeIdentifierOxygenSaturation;
  @BuiltValueEnumConst(wireName: r'HKQuantityTypeIdentifierRespiratoryRate')
  static const HealthSamplesBatchSamplesInnerRecordTypeEnum
      hKQuantityTypeIdentifierRespiratoryRate =
      _$healthSamplesBatchSamplesInnerRecordTypeEnum_hKQuantityTypeIdentifierRespiratoryRate;
  @BuiltValueEnumConst(
      wireName: r'HKQuantityTypeIdentifierAppleSleepingBreathingDisturbances')
  static const HealthSamplesBatchSamplesInnerRecordTypeEnum
      hKQuantityTypeIdentifierAppleSleepingBreathingDisturbances =
      _$healthSamplesBatchSamplesInnerRecordTypeEnum_hKQuantityTypeIdentifierAppleSleepingBreathingDisturbances;

  static Serializer<HealthSamplesBatchSamplesInnerRecordTypeEnum>
      get serializer =>
          _$healthSamplesBatchSamplesInnerRecordTypeEnumSerializer;

  const HealthSamplesBatchSamplesInnerRecordTypeEnum._(String name)
      : super(name);

  static BuiltSet<HealthSamplesBatchSamplesInnerRecordTypeEnum> get values =>
      _$healthSamplesBatchSamplesInnerRecordTypeEnumValues;
  static HealthSamplesBatchSamplesInnerRecordTypeEnum valueOf(String name) =>
      _$healthSamplesBatchSamplesInnerRecordTypeEnumValueOf(name);
}

class HealthSamplesBatchSamplesInnerValueTextEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'InBed')
  static const HealthSamplesBatchSamplesInnerValueTextEnum inBed =
      _$healthSamplesBatchSamplesInnerValueTextEnum_inBed;
  @BuiltValueEnumConst(wireName: r'AsleepUnspecified')
  static const HealthSamplesBatchSamplesInnerValueTextEnum asleepUnspecified =
      _$healthSamplesBatchSamplesInnerValueTextEnum_asleepUnspecified;
  @BuiltValueEnumConst(wireName: r'Awake')
  static const HealthSamplesBatchSamplesInnerValueTextEnum awake =
      _$healthSamplesBatchSamplesInnerValueTextEnum_awake;
  @BuiltValueEnumConst(wireName: r'AsleepCore')
  static const HealthSamplesBatchSamplesInnerValueTextEnum asleepCore =
      _$healthSamplesBatchSamplesInnerValueTextEnum_asleepCore;
  @BuiltValueEnumConst(wireName: r'AsleepDeep')
  static const HealthSamplesBatchSamplesInnerValueTextEnum asleepDeep =
      _$healthSamplesBatchSamplesInnerValueTextEnum_asleepDeep;
  @BuiltValueEnumConst(wireName: r'AsleepREM')
  static const HealthSamplesBatchSamplesInnerValueTextEnum asleepREM =
      _$healthSamplesBatchSamplesInnerValueTextEnum_asleepREM;

  static Serializer<HealthSamplesBatchSamplesInnerValueTextEnum>
      get serializer => _$healthSamplesBatchSamplesInnerValueTextEnumSerializer;

  const HealthSamplesBatchSamplesInnerValueTextEnum._(String name)
      : super(name);

  static BuiltSet<HealthSamplesBatchSamplesInnerValueTextEnum> get values =>
      _$healthSamplesBatchSamplesInnerValueTextEnumValues;
  static HealthSamplesBatchSamplesInnerValueTextEnum valueOf(String name) =>
      _$healthSamplesBatchSamplesInnerValueTextEnumValueOf(name);
}
