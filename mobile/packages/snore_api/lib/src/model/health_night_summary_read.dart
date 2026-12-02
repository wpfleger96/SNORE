//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/date.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'health_night_summary_read.g.dart';

/// Derived nightly sleep summary from Apple Health data.
///
/// Properties:
/// * [awakeSeconds]
/// * [computedAt]
/// * [coreSeconds]
/// * [deepSeconds]
/// * [nightDate]
/// * [preferredSource]
/// * [remSeconds]
/// * [sleepEfficiencyPct]
/// * [stageCoveragePct]
/// * [timeInBedSeconds]
/// * [totalSleepSeconds]
/// * [unspecifiedSeconds]
@BuiltValue()
abstract class HealthNightSummaryRead
    implements Built<HealthNightSummaryRead, HealthNightSummaryReadBuilder> {
  @BuiltValueField(wireName: r'awake_seconds')
  num? get awakeSeconds;

  @BuiltValueField(wireName: r'computed_at')
  DateTime get computedAt;

  @BuiltValueField(wireName: r'core_seconds')
  num? get coreSeconds;

  @BuiltValueField(wireName: r'deep_seconds')
  num? get deepSeconds;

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

  HealthNightSummaryRead._();

  factory HealthNightSummaryRead(
          [void updates(HealthNightSummaryReadBuilder b)]) =
      _$HealthNightSummaryRead;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(HealthNightSummaryReadBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<HealthNightSummaryRead> get serializer =>
      _$HealthNightSummaryReadSerializer();
}

class _$HealthNightSummaryReadSerializer
    implements PrimitiveSerializer<HealthNightSummaryRead> {
  @override
  final Iterable<Type> types = const [
    HealthNightSummaryRead,
    _$HealthNightSummaryRead
  ];

  @override
  final String wireName = r'HealthNightSummaryRead';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    HealthNightSummaryRead object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.awakeSeconds != null) {
      yield r'awake_seconds';
      yield serializers.serialize(
        object.awakeSeconds,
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
    HealthNightSummaryRead object, {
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
    required HealthNightSummaryReadBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'awake_seconds':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.awakeSeconds = valueDes;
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
  HealthNightSummaryRead deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = HealthNightSummaryReadBuilder();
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
