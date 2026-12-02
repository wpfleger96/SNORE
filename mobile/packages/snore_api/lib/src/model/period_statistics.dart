//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/date.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'period_statistics.g.dart';

/// Statistics for a time period (week, month, year).
///
/// Properties:
/// * [avgAhi]
/// * [avgBedtimeHours]
/// * [avgCai]
/// * [avgHi]
/// * [avgHoursPerDay]
/// * [avgLeak]
/// * [avgOai]
/// * [avgPressure]
/// * [avgRera]
/// * [avgSleepEfficiencyPct]
/// * [avgSpo2]
/// * [avgTidalVolumeMl]
/// * [avgTimeInApneaMinutes]
/// * [avgTotalSleepHours]
/// * [avgUai]
/// * [avgWakeTimeHours]
/// * [compliancePct]
/// * [daysCompliant] - Nights with at least 4 mask-on hours from enabled sessions, summed across devices
/// * [daysInPeriod] - Total days in period
/// * [daysUsed] - Number of days with therapy
/// * [deviceFlg95th]
/// * [medianAhi]
/// * [minSpo2]
/// * [periodEnd]
/// * [periodStart]
/// * [periodType] - Type: daily, weekly, monthly, yearly
/// * [snore95th]
@BuiltValue()
abstract class PeriodStatistics
    implements Built<PeriodStatistics, PeriodStatisticsBuilder> {
  @BuiltValueField(wireName: r'avg_ahi')
  num? get avgAhi;

  @BuiltValueField(wireName: r'avg_bedtime_hours')
  num? get avgBedtimeHours;

  @BuiltValueField(wireName: r'avg_cai')
  num? get avgCai;

  @BuiltValueField(wireName: r'avg_hi')
  num? get avgHi;

  @BuiltValueField(wireName: r'avg_hours_per_day')
  num? get avgHoursPerDay;

  @BuiltValueField(wireName: r'avg_leak')
  num? get avgLeak;

  @BuiltValueField(wireName: r'avg_oai')
  num? get avgOai;

  @BuiltValueField(wireName: r'avg_pressure')
  num? get avgPressure;

  @BuiltValueField(wireName: r'avg_rera')
  num? get avgRera;

  @BuiltValueField(wireName: r'avg_sleep_efficiency_pct')
  num? get avgSleepEfficiencyPct;

  @BuiltValueField(wireName: r'avg_spo2')
  num? get avgSpo2;

  @BuiltValueField(wireName: r'avg_tidal_volume_ml')
  num? get avgTidalVolumeMl;

  @BuiltValueField(wireName: r'avg_time_in_apnea_minutes')
  num? get avgTimeInApneaMinutes;

  @BuiltValueField(wireName: r'avg_total_sleep_hours')
  num? get avgTotalSleepHours;

  @BuiltValueField(wireName: r'avg_uai')
  num? get avgUai;

  @BuiltValueField(wireName: r'avg_wake_time_hours')
  num? get avgWakeTimeHours;

  @BuiltValueField(wireName: r'compliance_pct')
  num? get compliancePct;

  /// Nights with at least 4 mask-on hours from enabled sessions, summed across devices
  @BuiltValueField(wireName: r'days_compliant')
  int? get daysCompliant;

  /// Total days in period
  @BuiltValueField(wireName: r'days_in_period')
  int? get daysInPeriod;

  /// Number of days with therapy
  @BuiltValueField(wireName: r'days_used')
  int? get daysUsed;

  @BuiltValueField(wireName: r'device_flg_95th')
  num? get deviceFlg95th;

  @BuiltValueField(wireName: r'median_ahi')
  num? get medianAhi;

  @BuiltValueField(wireName: r'min_spo2')
  num? get minSpo2;

  @BuiltValueField(wireName: r'period_end')
  Date get periodEnd;

  @BuiltValueField(wireName: r'period_start')
  Date get periodStart;

  /// Type: daily, weekly, monthly, yearly
  @BuiltValueField(wireName: r'period_type')
  String get periodType;

  @BuiltValueField(wireName: r'snore_95th')
  num? get snore95th;

  PeriodStatistics._();

  factory PeriodStatistics([void updates(PeriodStatisticsBuilder b)]) =
      _$PeriodStatistics;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(PeriodStatisticsBuilder b) => b
    ..daysCompliant = 0
    ..daysInPeriod = 0
    ..daysUsed = 0;

  @BuiltValueSerializer(custom: true)
  static Serializer<PeriodStatistics> get serializer =>
      _$PeriodStatisticsSerializer();
}

class _$PeriodStatisticsSerializer
    implements PrimitiveSerializer<PeriodStatistics> {
  @override
  final Iterable<Type> types = const [PeriodStatistics, _$PeriodStatistics];

  @override
  final String wireName = r'PeriodStatistics';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    PeriodStatistics object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.avgAhi != null) {
      yield r'avg_ahi';
      yield serializers.serialize(
        object.avgAhi,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.avgBedtimeHours != null) {
      yield r'avg_bedtime_hours';
      yield serializers.serialize(
        object.avgBedtimeHours,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.avgCai != null) {
      yield r'avg_cai';
      yield serializers.serialize(
        object.avgCai,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.avgHi != null) {
      yield r'avg_hi';
      yield serializers.serialize(
        object.avgHi,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.avgHoursPerDay != null) {
      yield r'avg_hours_per_day';
      yield serializers.serialize(
        object.avgHoursPerDay,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.avgLeak != null) {
      yield r'avg_leak';
      yield serializers.serialize(
        object.avgLeak,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.avgOai != null) {
      yield r'avg_oai';
      yield serializers.serialize(
        object.avgOai,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.avgPressure != null) {
      yield r'avg_pressure';
      yield serializers.serialize(
        object.avgPressure,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.avgRera != null) {
      yield r'avg_rera';
      yield serializers.serialize(
        object.avgRera,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.avgSleepEfficiencyPct != null) {
      yield r'avg_sleep_efficiency_pct';
      yield serializers.serialize(
        object.avgSleepEfficiencyPct,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.avgSpo2 != null) {
      yield r'avg_spo2';
      yield serializers.serialize(
        object.avgSpo2,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.avgTidalVolumeMl != null) {
      yield r'avg_tidal_volume_ml';
      yield serializers.serialize(
        object.avgTidalVolumeMl,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.avgTimeInApneaMinutes != null) {
      yield r'avg_time_in_apnea_minutes';
      yield serializers.serialize(
        object.avgTimeInApneaMinutes,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.avgTotalSleepHours != null) {
      yield r'avg_total_sleep_hours';
      yield serializers.serialize(
        object.avgTotalSleepHours,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.avgUai != null) {
      yield r'avg_uai';
      yield serializers.serialize(
        object.avgUai,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.avgWakeTimeHours != null) {
      yield r'avg_wake_time_hours';
      yield serializers.serialize(
        object.avgWakeTimeHours,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.compliancePct != null) {
      yield r'compliance_pct';
      yield serializers.serialize(
        object.compliancePct,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.daysCompliant != null) {
      yield r'days_compliant';
      yield serializers.serialize(
        object.daysCompliant,
        specifiedType: const FullType(int),
      );
    }
    if (object.daysInPeriod != null) {
      yield r'days_in_period';
      yield serializers.serialize(
        object.daysInPeriod,
        specifiedType: const FullType(int),
      );
    }
    if (object.daysUsed != null) {
      yield r'days_used';
      yield serializers.serialize(
        object.daysUsed,
        specifiedType: const FullType(int),
      );
    }
    if (object.deviceFlg95th != null) {
      yield r'device_flg_95th';
      yield serializers.serialize(
        object.deviceFlg95th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.medianAhi != null) {
      yield r'median_ahi';
      yield serializers.serialize(
        object.medianAhi,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.minSpo2 != null) {
      yield r'min_spo2';
      yield serializers.serialize(
        object.minSpo2,
        specifiedType: const FullType.nullable(num),
      );
    }
    yield r'period_end';
    yield serializers.serialize(
      object.periodEnd,
      specifiedType: const FullType(Date),
    );
    yield r'period_start';
    yield serializers.serialize(
      object.periodStart,
      specifiedType: const FullType(Date),
    );
    yield r'period_type';
    yield serializers.serialize(
      object.periodType,
      specifiedType: const FullType(String),
    );
    if (object.snore95th != null) {
      yield r'snore_95th';
      yield serializers.serialize(
        object.snore95th,
        specifiedType: const FullType.nullable(num),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    PeriodStatistics object, {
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
    required PeriodStatisticsBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'avg_ahi':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgAhi = valueDes;
          break;
        case r'avg_bedtime_hours':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgBedtimeHours = valueDes;
          break;
        case r'avg_cai':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgCai = valueDes;
          break;
        case r'avg_hi':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgHi = valueDes;
          break;
        case r'avg_hours_per_day':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgHoursPerDay = valueDes;
          break;
        case r'avg_leak':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgLeak = valueDes;
          break;
        case r'avg_oai':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgOai = valueDes;
          break;
        case r'avg_pressure':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgPressure = valueDes;
          break;
        case r'avg_rera':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgRera = valueDes;
          break;
        case r'avg_sleep_efficiency_pct':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgSleepEfficiencyPct = valueDes;
          break;
        case r'avg_spo2':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgSpo2 = valueDes;
          break;
        case r'avg_tidal_volume_ml':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgTidalVolumeMl = valueDes;
          break;
        case r'avg_time_in_apnea_minutes':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgTimeInApneaMinutes = valueDes;
          break;
        case r'avg_total_sleep_hours':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgTotalSleepHours = valueDes;
          break;
        case r'avg_uai':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgUai = valueDes;
          break;
        case r'avg_wake_time_hours':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgWakeTimeHours = valueDes;
          break;
        case r'compliance_pct':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.compliancePct = valueDes;
          break;
        case r'days_compliant':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.daysCompliant = valueDes;
          break;
        case r'days_in_period':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.daysInPeriod = valueDes;
          break;
        case r'days_used':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.daysUsed = valueDes;
          break;
        case r'device_flg_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.deviceFlg95th = valueDes;
          break;
        case r'median_ahi':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.medianAhi = valueDes;
          break;
        case r'min_spo2':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.minSpo2 = valueDes;
          break;
        case r'period_end':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(Date),
          ) as Date;
          result.periodEnd = valueDes;
          break;
        case r'period_start':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(Date),
          ) as Date;
          result.periodStart = valueDes;
          break;
        case r'period_type':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.periodType = valueDes;
          break;
        case r'snore_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.snore95th = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  PeriodStatistics deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = PeriodStatisticsBuilder();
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
