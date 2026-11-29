//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/date.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'health_night_detail_read.g.dart';

/// Nightly sleep summary with oximetry, respiratory rate and breathing disturbances.
///
/// Properties:
/// * [avgRr]
/// * [avgSpo2Pct]
/// * [awakeSeconds]
/// * [breathingDisturbances]
/// * [computedAt]
/// * [coreSeconds]
/// * [deepSeconds]
/// * [minSpo2Pct]
/// * [nightDate]
/// * [preferredSource]
/// * [remSeconds]
/// * [sleepEfficiencyPct]
/// * [stageCoveragePct]
/// * [timeInBedSeconds]
/// * [totalSleepSeconds]
/// * [unspecifiedSeconds]
@BuiltValue()
abstract class HealthNightDetailRead
    implements Built<HealthNightDetailRead, HealthNightDetailReadBuilder> {
  @BuiltValueField(wireName: r'avg_rr')
  num? get avgRr;

  @BuiltValueField(wireName: r'avg_spo2_pct')
  num? get avgSpo2Pct;

  @BuiltValueField(wireName: r'awake_seconds')
  num? get awakeSeconds;

  @BuiltValueField(wireName: r'breathing_disturbances')
  num? get breathingDisturbances;

  @BuiltValueField(wireName: r'computed_at')
  DateTime get computedAt;

  @BuiltValueField(wireName: r'core_seconds')
  num? get coreSeconds;

  @BuiltValueField(wireName: r'deep_seconds')
  num? get deepSeconds;

  @BuiltValueField(wireName: r'min_spo2_pct')
  num? get minSpo2Pct;

  @BuiltValueField(wireName: r'night_date')
  Date get nightDate;

  @BuiltValueField(wireName: r'preferred_source')
  String? get preferredSource;

  @BuiltValueField(wireName: r'rem_seconds')
  num? get remSeconds;

  @BuiltValueField(wireName: r'sleep_efficiency_pct')
  num? get sleepEfficiencyPct;

  @BuiltValueField(wireName: r'stage_coverage_pct')
  num? get stageCoveragePct;

  @BuiltValueField(wireName: r'time_in_bed_seconds')
  num? get timeInBedSeconds;

  @BuiltValueField(wireName: r'total_sleep_seconds')
  num? get totalSleepSeconds;

  @BuiltValueField(wireName: r'unspecified_seconds')
  num? get unspecifiedSeconds;

  HealthNightDetailRead._();

  factory HealthNightDetailRead(
      [void updates(HealthNightDetailReadBuilder b)]) = _$HealthNightDetailRead;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(HealthNightDetailReadBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<HealthNightDetailRead> get serializer =>
      _$HealthNightDetailReadSerializer();
}

class _$HealthNightDetailReadSerializer
    implements PrimitiveSerializer<HealthNightDetailRead> {
  @override
  final Iterable<Type> types = const [
    HealthNightDetailRead,
    _$HealthNightDetailRead
  ];

  @override
  final String wireName = r'HealthNightDetailRead';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    HealthNightDetailRead object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.avgRr != null) {
      yield r'avg_rr';
      yield serializers.serialize(
        object.avgRr,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.avgSpo2Pct != null) {
      yield r'avg_spo2_pct';
      yield serializers.serialize(
        object.avgSpo2Pct,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.awakeSeconds != null) {
      yield r'awake_seconds';
      yield serializers.serialize(
        object.awakeSeconds,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.breathingDisturbances != null) {
      yield r'breathing_disturbances';
      yield serializers.serialize(
        object.breathingDisturbances,
        specifiedType: const FullType.nullable(num),
      );
    }
    yield r'computed_at';
    yield serializers.serialize(
      object.computedAt,
      specifiedType: const FullType(DateTime),
    );
    if (object.coreSeconds != null) {
      yield r'core_seconds';
      yield serializers.serialize(
        object.coreSeconds,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.deepSeconds != null) {
      yield r'deep_seconds';
      yield serializers.serialize(
        object.deepSeconds,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.minSpo2Pct != null) {
      yield r'min_spo2_pct';
      yield serializers.serialize(
        object.minSpo2Pct,
        specifiedType: const FullType.nullable(num),
      );
    }
    yield r'night_date';
    yield serializers.serialize(
      object.nightDate,
      specifiedType: const FullType(Date),
    );
    if (object.preferredSource != null) {
      yield r'preferred_source';
      yield serializers.serialize(
        object.preferredSource,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.remSeconds != null) {
      yield r'rem_seconds';
      yield serializers.serialize(
        object.remSeconds,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.sleepEfficiencyPct != null) {
      yield r'sleep_efficiency_pct';
      yield serializers.serialize(
        object.sleepEfficiencyPct,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.stageCoveragePct != null) {
      yield r'stage_coverage_pct';
      yield serializers.serialize(
        object.stageCoveragePct,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.timeInBedSeconds != null) {
      yield r'time_in_bed_seconds';
      yield serializers.serialize(
        object.timeInBedSeconds,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.totalSleepSeconds != null) {
      yield r'total_sleep_seconds';
      yield serializers.serialize(
        object.totalSleepSeconds,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.unspecifiedSeconds != null) {
      yield r'unspecified_seconds';
      yield serializers.serialize(
        object.unspecifiedSeconds,
        specifiedType: const FullType.nullable(num),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    HealthNightDetailRead object, {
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
    required HealthNightDetailReadBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'avg_rr':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgRr = valueDes;
          break;
        case r'avg_spo2_pct':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgSpo2Pct = valueDes;
          break;
        case r'awake_seconds':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.awakeSeconds = valueDes;
          break;
        case r'breathing_disturbances':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.breathingDisturbances = valueDes;
          break;
        case r'computed_at':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(DateTime),
          ) as DateTime;
          result.computedAt = valueDes;
          break;
        case r'core_seconds':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.coreSeconds = valueDes;
          break;
        case r'deep_seconds':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.deepSeconds = valueDes;
          break;
        case r'min_spo2_pct':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.minSpo2Pct = valueDes;
          break;
        case r'night_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(Date),
          ) as Date;
          result.nightDate = valueDes;
          break;
        case r'preferred_source':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.preferredSource = valueDes;
          break;
        case r'rem_seconds':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.remSeconds = valueDes;
          break;
        case r'sleep_efficiency_pct':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.sleepEfficiencyPct = valueDes;
          break;
        case r'stage_coverage_pct':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.stageCoveragePct = valueDes;
          break;
        case r'time_in_bed_seconds':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.timeInBedSeconds = valueDes;
          break;
        case r'total_sleep_seconds':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.totalSleepSeconds = valueDes;
          break;
        case r'unspecified_seconds':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.unspecifiedSeconds = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  HealthNightDetailRead deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = HealthNightDetailReadBuilder();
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
