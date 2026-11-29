//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/date.dart';
import 'package:snore_api/src/model/event_type_count.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'therapy_summary.g.dart';

/// Aggregated therapy statistics summary.
///
/// Properties:
/// * [avgAhi]
/// * [avgEpap]
/// * [avgHours] - Average therapy hours per day with usage
/// * [avgLeak]
/// * [avgMinuteVentilation]
/// * [avgPressure]
/// * [avgPulse]
/// * [avgRei]
/// * [avgRespiratoryRate]
/// * [avgSpo2]
/// * [avgTidalVolume]
/// * [compliancePct] - days_compliant as a percent of the calendar days from first_date to last_date (to 0.1)
/// * [daysCompliant] - Nights with at least 4 mask-on hours from enabled sessions, summed across devices
/// * [daysSinceLast] - Days since the last therapy day
/// * [daysWithData] - Days with therapy hours from enabled sessions
/// * [eventCounts] - Device-scored events of the enabled sessions, by type
/// * [firstDate] - First day with therapy hours (first day in range if none)
/// * [lastDate] - Last day with therapy hours (last day in range if none)
/// * [maxPressure]
/// * [minPressure]
/// * [minSpo2]
/// * [totalHours] - Total therapy hours
/// * [totalSpo2TimeBelow90] - Total seconds with SpO2 below 90% in enabled sessions
@BuiltValue()
abstract class TherapySummary
    implements Built<TherapySummary, TherapySummaryBuilder> {
  @BuiltValueField(wireName: r'avg_ahi')
  num? get avgAhi;

  @BuiltValueField(wireName: r'avg_epap')
  num? get avgEpap;

  /// Average therapy hours per day with usage
  @BuiltValueField(wireName: r'avg_hours')
  num get avgHours;

  @BuiltValueField(wireName: r'avg_leak')
  num? get avgLeak;

  @BuiltValueField(wireName: r'avg_minute_ventilation')
  num? get avgMinuteVentilation;

  @BuiltValueField(wireName: r'avg_pressure')
  num? get avgPressure;

  @BuiltValueField(wireName: r'avg_pulse')
  num? get avgPulse;

  @BuiltValueField(wireName: r'avg_rei')
  num? get avgRei;

  @BuiltValueField(wireName: r'avg_respiratory_rate')
  num? get avgRespiratoryRate;

  @BuiltValueField(wireName: r'avg_spo2')
  num? get avgSpo2;

  @BuiltValueField(wireName: r'avg_tidal_volume')
  num? get avgTidalVolume;

  /// days_compliant as a percent of the calendar days from first_date to last_date (to 0.1)
  @BuiltValueField(wireName: r'compliance_pct')
  num? get compliancePct;

  /// Nights with at least 4 mask-on hours from enabled sessions, summed across devices
  @BuiltValueField(wireName: r'days_compliant')
  int? get daysCompliant;

  /// Days since the last therapy day
  @BuiltValueField(wireName: r'days_since_last')
  int get daysSinceLast;

  /// Days with therapy hours from enabled sessions
  @BuiltValueField(wireName: r'days_with_data')
  int get daysWithData;

  /// Device-scored events of the enabled sessions, by type
  @BuiltValueField(wireName: r'event_counts')
  BuiltList<EventTypeCount>? get eventCounts;

  /// First day with therapy hours (first day in range if none)
  @BuiltValueField(wireName: r'first_date')
  Date get firstDate;

  /// Last day with therapy hours (last day in range if none)
  @BuiltValueField(wireName: r'last_date')
  Date get lastDate;

  @BuiltValueField(wireName: r'max_pressure')
  num? get maxPressure;

  @BuiltValueField(wireName: r'min_pressure')
  num? get minPressure;

  @BuiltValueField(wireName: r'min_spo2')
  num? get minSpo2;

  /// Total therapy hours
  @BuiltValueField(wireName: r'total_hours')
  num get totalHours;

  /// Total seconds with SpO2 below 90% in enabled sessions
  @BuiltValueField(wireName: r'total_spo2_time_below_90')
  int? get totalSpo2TimeBelow90;

  TherapySummary._();

  factory TherapySummary([void updates(TherapySummaryBuilder b)]) =
      _$TherapySummary;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(TherapySummaryBuilder b) => b
    ..compliancePct = 0.0
    ..daysCompliant = 0
    ..totalSpo2TimeBelow90 = 0;

  @BuiltValueSerializer(custom: true)
  static Serializer<TherapySummary> get serializer =>
      _$TherapySummarySerializer();
}

class _$TherapySummarySerializer
    implements PrimitiveSerializer<TherapySummary> {
  @override
  final Iterable<Type> types = const [TherapySummary, _$TherapySummary];

  @override
  final String wireName = r'TherapySummary';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    TherapySummary object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.avgAhi != null) {
      yield r'avg_ahi';
      yield serializers.serialize(
        object.avgAhi,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.avgEpap != null) {
      yield r'avg_epap';
      yield serializers.serialize(
        object.avgEpap,
        specifiedType: const FullType.nullable(num),
      );
    }
    yield r'avg_hours';
    yield serializers.serialize(
      object.avgHours,
      specifiedType: const FullType(num),
    );
    if (object.avgLeak != null) {
      yield r'avg_leak';
      yield serializers.serialize(
        object.avgLeak,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.avgMinuteVentilation != null) {
      yield r'avg_minute_ventilation';
      yield serializers.serialize(
        object.avgMinuteVentilation,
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
    if (object.avgPulse != null) {
      yield r'avg_pulse';
      yield serializers.serialize(
        object.avgPulse,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.avgRei != null) {
      yield r'avg_rei';
      yield serializers.serialize(
        object.avgRei,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.avgRespiratoryRate != null) {
      yield r'avg_respiratory_rate';
      yield serializers.serialize(
        object.avgRespiratoryRate,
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
    if (object.avgTidalVolume != null) {
      yield r'avg_tidal_volume';
      yield serializers.serialize(
        object.avgTidalVolume,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.compliancePct != null) {
      yield r'compliance_pct';
      yield serializers.serialize(
        object.compliancePct,
        specifiedType: const FullType(num),
      );
    }
    if (object.daysCompliant != null) {
      yield r'days_compliant';
      yield serializers.serialize(
        object.daysCompliant,
        specifiedType: const FullType(int),
      );
    }
    yield r'days_since_last';
    yield serializers.serialize(
      object.daysSinceLast,
      specifiedType: const FullType(int),
    );
    yield r'days_with_data';
    yield serializers.serialize(
      object.daysWithData,
      specifiedType: const FullType(int),
    );
    if (object.eventCounts != null) {
      yield r'event_counts';
      yield serializers.serialize(
        object.eventCounts,
        specifiedType: const FullType(BuiltList, [FullType(EventTypeCount)]),
      );
    }
    yield r'first_date';
    yield serializers.serialize(
      object.firstDate,
      specifiedType: const FullType(Date),
    );
    yield r'last_date';
    yield serializers.serialize(
      object.lastDate,
      specifiedType: const FullType(Date),
    );
    if (object.maxPressure != null) {
      yield r'max_pressure';
      yield serializers.serialize(
        object.maxPressure,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.minPressure != null) {
      yield r'min_pressure';
      yield serializers.serialize(
        object.minPressure,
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
    yield r'total_hours';
    yield serializers.serialize(
      object.totalHours,
      specifiedType: const FullType(num),
    );
    if (object.totalSpo2TimeBelow90 != null) {
      yield r'total_spo2_time_below_90';
      yield serializers.serialize(
        object.totalSpo2TimeBelow90,
        specifiedType: const FullType(int),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    TherapySummary object, {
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
    required TherapySummaryBuilder result,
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
        case r'avg_epap':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgEpap = valueDes;
          break;
        case r'avg_hours':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.avgHours = valueDes;
          break;
        case r'avg_leak':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgLeak = valueDes;
          break;
        case r'avg_minute_ventilation':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgMinuteVentilation = valueDes;
          break;
        case r'avg_pressure':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgPressure = valueDes;
          break;
        case r'avg_pulse':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgPulse = valueDes;
          break;
        case r'avg_rei':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgRei = valueDes;
          break;
        case r'avg_respiratory_rate':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgRespiratoryRate = valueDes;
          break;
        case r'avg_spo2':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgSpo2 = valueDes;
          break;
        case r'avg_tidal_volume':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgTidalVolume = valueDes;
          break;
        case r'compliance_pct':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.compliancePct = valueDes;
          break;
        case r'days_compliant':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.daysCompliant = valueDes;
          break;
        case r'days_since_last':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.daysSinceLast = valueDes;
          break;
        case r'days_with_data':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.daysWithData = valueDes;
          break;
        case r'event_counts':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType(BuiltList, [FullType(EventTypeCount)]),
          ) as BuiltList<EventTypeCount>;
          result.eventCounts.replace(valueDes);
          break;
        case r'first_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(Date),
          ) as Date;
          result.firstDate = valueDes;
          break;
        case r'last_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(Date),
          ) as Date;
          result.lastDate = valueDes;
          break;
        case r'max_pressure':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.maxPressure = valueDes;
          break;
        case r'min_pressure':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.minPressure = valueDes;
          break;
        case r'min_spo2':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.minSpo2 = valueDes;
          break;
        case r'total_hours':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.totalHours = valueDes;
          break;
        case r'total_spo2_time_below_90':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.totalSpo2TimeBelow90 = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  TherapySummary deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = TherapySummaryBuilder();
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
