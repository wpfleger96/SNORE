//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'session_statistics.g.dart';

/// Statistics for a single session (from Statistics table).
///
/// Properties:
/// * [ahi]
/// * [ahiDevice]
/// * [ai]
/// * [ambHumidityMedian]
/// * [blowFlowMedian]
/// * [blowPress5th]
/// * [blowPress95th]
/// * [cai]
/// * [caiDevice]
/// * [centralApneas]
/// * [csrPct]
/// * [epap95th]
/// * [epapMax]
/// * [epapMean]
/// * [epapMedian]
/// * [epapMin]
/// * [flow5th]
/// * [flow95th]
/// * [flowLimitations]
/// * [hi]
/// * [hiDevice]
/// * [htubePowMedian]
/// * [htubeTempMedian]
/// * [humPowMedian]
/// * [humTempMedian]
/// * [hypopneas]
/// * [ieRatio95th]
/// * [ieRatioMax]
/// * [ieRatioMedian]
/// * [ipap95th]
/// * [ipapMax]
/// * [ipapMedian]
/// * [leak95th]
/// * [leakMax]
/// * [leakMean]
/// * [leakMedian]
/// * [leakMin]
/// * [leakPercentile70]
/// * [maskEvents]
/// * [minuteVentilation95th]
/// * [minuteVentilationMax]
/// * [minuteVentilationMean]
/// * [minuteVentilationMin]
/// * [mixedApneas]
/// * [oai]
/// * [oaiDevice]
/// * [obstructiveApneas]
/// * [pressure95th]
/// * [pressureMax]
/// * [pressureMean]
/// * [pressureMedian]
/// * [pressureMin]
/// * [pulseMax]
/// * [pulseMean]
/// * [pulseMin]
/// * [rei]
/// * [reras]
/// * [respiratoryRate95th]
/// * [respiratoryRateMax]
/// * [respiratoryRateMean]
/// * [respiratoryRateMin]
/// * [rin]
/// * [spo295th]
/// * [spo2Max]
/// * [spo2Mean]
/// * [spo2Median]
/// * [spo2Min]
/// * [spo2TimeBelow90]
/// * [spontCycPct]
/// * [ti95th]
/// * [tiMax]
/// * [tiMedian]
/// * [tidalVolume95th]
/// * [tidalVolumeMax]
/// * [tidalVolumeMean]
/// * [tidalVolumeMin]
/// * [uai]
/// * [unclassifiedApneas]
/// * [usageHours]
/// * [usageHoursDevice]
@BuiltValue()
abstract class SessionStatistics
    implements Built<SessionStatistics, SessionStatisticsBuilder> {
  @BuiltValueField(wireName: r'ahi')
  num? get ahi;

  @BuiltValueField(wireName: r'ahi_device')
  num? get ahiDevice;

  @BuiltValueField(wireName: r'ai')
  num? get ai;

  @BuiltValueField(wireName: r'amb_humidity_median')
  num? get ambHumidityMedian;

  @BuiltValueField(wireName: r'blow_flow_median')
  num? get blowFlowMedian;

  @BuiltValueField(wireName: r'blow_press_5th')
  num? get blowPress5th;

  @BuiltValueField(wireName: r'blow_press_95th')
  num? get blowPress95th;

  @BuiltValueField(wireName: r'cai')
  num? get cai;

  @BuiltValueField(wireName: r'cai_device')
  num? get caiDevice;

  @BuiltValueField(wireName: r'central_apneas')
  int? get centralApneas;

  @BuiltValueField(wireName: r'csr_pct')
  num? get csrPct;

  @BuiltValueField(wireName: r'epap_95th')
  num? get epap95th;

  @BuiltValueField(wireName: r'epap_max')
  num? get epapMax;

  @BuiltValueField(wireName: r'epap_mean')
  num? get epapMean;

  @BuiltValueField(wireName: r'epap_median')
  num? get epapMedian;

  @BuiltValueField(wireName: r'epap_min')
  num? get epapMin;

  @BuiltValueField(wireName: r'flow_5th')
  num? get flow5th;

  @BuiltValueField(wireName: r'flow_95th')
  num? get flow95th;

  @BuiltValueField(wireName: r'flow_limitations')
  int? get flowLimitations;

  @BuiltValueField(wireName: r'hi')
  num? get hi;

  @BuiltValueField(wireName: r'hi_device')
  num? get hiDevice;

  @BuiltValueField(wireName: r'htube_pow_median')
  num? get htubePowMedian;

  @BuiltValueField(wireName: r'htube_temp_median')
  num? get htubeTempMedian;

  @BuiltValueField(wireName: r'hum_pow_median')
  num? get humPowMedian;

  @BuiltValueField(wireName: r'hum_temp_median')
  num? get humTempMedian;

  @BuiltValueField(wireName: r'hypopneas')
  int? get hypopneas;

  @BuiltValueField(wireName: r'ie_ratio_95th')
  num? get ieRatio95th;

  @BuiltValueField(wireName: r'ie_ratio_max')
  num? get ieRatioMax;

  @BuiltValueField(wireName: r'ie_ratio_median')
  num? get ieRatioMedian;

  @BuiltValueField(wireName: r'ipap_95th')
  num? get ipap95th;

  @BuiltValueField(wireName: r'ipap_max')
  num? get ipapMax;

  @BuiltValueField(wireName: r'ipap_median')
  num? get ipapMedian;

  @BuiltValueField(wireName: r'leak_95th')
  num? get leak95th;

  @BuiltValueField(wireName: r'leak_max')
  num? get leakMax;

  @BuiltValueField(wireName: r'leak_mean')
  num? get leakMean;

  @BuiltValueField(wireName: r'leak_median')
  num? get leakMedian;

  @BuiltValueField(wireName: r'leak_min')
  num? get leakMin;

  @BuiltValueField(wireName: r'leak_percentile_70')
  num? get leakPercentile70;

  @BuiltValueField(wireName: r'mask_events')
  num? get maskEvents;

  @BuiltValueField(wireName: r'minute_ventilation_95th')
  num? get minuteVentilation95th;

  @BuiltValueField(wireName: r'minute_ventilation_max')
  num? get minuteVentilationMax;

  @BuiltValueField(wireName: r'minute_ventilation_mean')
  num? get minuteVentilationMean;

  @BuiltValueField(wireName: r'minute_ventilation_min')
  num? get minuteVentilationMin;

  @BuiltValueField(wireName: r'mixed_apneas')
  int? get mixedApneas;

  @BuiltValueField(wireName: r'oai')
  num? get oai;

  @BuiltValueField(wireName: r'oai_device')
  num? get oaiDevice;

  @BuiltValueField(wireName: r'obstructive_apneas')
  int? get obstructiveApneas;

  @BuiltValueField(wireName: r'pressure_95th')
  num? get pressure95th;

  @BuiltValueField(wireName: r'pressure_max')
  num? get pressureMax;

  @BuiltValueField(wireName: r'pressure_mean')
  num? get pressureMean;

  @BuiltValueField(wireName: r'pressure_median')
  num? get pressureMedian;

  @BuiltValueField(wireName: r'pressure_min')
  num? get pressureMin;

  @BuiltValueField(wireName: r'pulse_max')
  num? get pulseMax;

  @BuiltValueField(wireName: r'pulse_mean')
  num? get pulseMean;

  @BuiltValueField(wireName: r'pulse_min')
  num? get pulseMin;

  @BuiltValueField(wireName: r'rei')
  num? get rei;

  @BuiltValueField(wireName: r'reras')
  int? get reras;

  @BuiltValueField(wireName: r'respiratory_rate_95th')
  num? get respiratoryRate95th;

  @BuiltValueField(wireName: r'respiratory_rate_max')
  num? get respiratoryRateMax;

  @BuiltValueField(wireName: r'respiratory_rate_mean')
  num? get respiratoryRateMean;

  @BuiltValueField(wireName: r'respiratory_rate_min')
  num? get respiratoryRateMin;

  @BuiltValueField(wireName: r'rin')
  num? get rin;

  @BuiltValueField(wireName: r'spo2_95th')
  num? get spo295th;

  @BuiltValueField(wireName: r'spo2_max')
  num? get spo2Max;

  @BuiltValueField(wireName: r'spo2_mean')
  num? get spo2Mean;

  @BuiltValueField(wireName: r'spo2_median')
  num? get spo2Median;

  @BuiltValueField(wireName: r'spo2_min')
  num? get spo2Min;

  @BuiltValueField(wireName: r'spo2_time_below_90')
  int? get spo2TimeBelow90;

  @BuiltValueField(wireName: r'spont_cyc_pct')
  num? get spontCycPct;

  @BuiltValueField(wireName: r'ti_95th')
  num? get ti95th;

  @BuiltValueField(wireName: r'ti_max')
  num? get tiMax;

  @BuiltValueField(wireName: r'ti_median')
  num? get tiMedian;

  @BuiltValueField(wireName: r'tidal_volume_95th')
  num? get tidalVolume95th;

  @BuiltValueField(wireName: r'tidal_volume_max')
  num? get tidalVolumeMax;

  @BuiltValueField(wireName: r'tidal_volume_mean')
  num? get tidalVolumeMean;

  @BuiltValueField(wireName: r'tidal_volume_min')
  num? get tidalVolumeMin;

  @BuiltValueField(wireName: r'uai')
  num? get uai;

  @BuiltValueField(wireName: r'unclassified_apneas')
  int? get unclassifiedApneas;

  @BuiltValueField(wireName: r'usage_hours')
  num? get usageHours;

  @BuiltValueField(wireName: r'usage_hours_device')
  num? get usageHoursDevice;

  SessionStatistics._();

  factory SessionStatistics([void updates(SessionStatisticsBuilder b)]) =
      _$SessionStatistics;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(SessionStatisticsBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<SessionStatistics> get serializer =>
      _$SessionStatisticsSerializer();
}

class _$SessionStatisticsSerializer
    implements PrimitiveSerializer<SessionStatistics> {
  @override
  final Iterable<Type> types = const [SessionStatistics, _$SessionStatistics];

  @override
  final String wireName = r'SessionStatistics';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    SessionStatistics object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.ahi != null) {
      yield r'ahi';
      yield serializers.serialize(
        object.ahi,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.ahiDevice != null) {
      yield r'ahi_device';
      yield serializers.serialize(
        object.ahiDevice,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.ai != null) {
      yield r'ai';
      yield serializers.serialize(
        object.ai,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.ambHumidityMedian != null) {
      yield r'amb_humidity_median';
      yield serializers.serialize(
        object.ambHumidityMedian,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.blowFlowMedian != null) {
      yield r'blow_flow_median';
      yield serializers.serialize(
        object.blowFlowMedian,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.blowPress5th != null) {
      yield r'blow_press_5th';
      yield serializers.serialize(
        object.blowPress5th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.blowPress95th != null) {
      yield r'blow_press_95th';
      yield serializers.serialize(
        object.blowPress95th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.cai != null) {
      yield r'cai';
      yield serializers.serialize(
        object.cai,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.caiDevice != null) {
      yield r'cai_device';
      yield serializers.serialize(
        object.caiDevice,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.centralApneas != null) {
      yield r'central_apneas';
      yield serializers.serialize(
        object.centralApneas,
        specifiedType: const FullType.nullable(int),
      );
    }
    if (object.csrPct != null) {
      yield r'csr_pct';
      yield serializers.serialize(
        object.csrPct,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.epap95th != null) {
      yield r'epap_95th';
      yield serializers.serialize(
        object.epap95th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.epapMax != null) {
      yield r'epap_max';
      yield serializers.serialize(
        object.epapMax,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.epapMean != null) {
      yield r'epap_mean';
      yield serializers.serialize(
        object.epapMean,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.epapMedian != null) {
      yield r'epap_median';
      yield serializers.serialize(
        object.epapMedian,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.epapMin != null) {
      yield r'epap_min';
      yield serializers.serialize(
        object.epapMin,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.flow5th != null) {
      yield r'flow_5th';
      yield serializers.serialize(
        object.flow5th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.flow95th != null) {
      yield r'flow_95th';
      yield serializers.serialize(
        object.flow95th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.flowLimitations != null) {
      yield r'flow_limitations';
      yield serializers.serialize(
        object.flowLimitations,
        specifiedType: const FullType.nullable(int),
      );
    }
    if (object.hi != null) {
      yield r'hi';
      yield serializers.serialize(
        object.hi,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.hiDevice != null) {
      yield r'hi_device';
      yield serializers.serialize(
        object.hiDevice,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.htubePowMedian != null) {
      yield r'htube_pow_median';
      yield serializers.serialize(
        object.htubePowMedian,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.htubeTempMedian != null) {
      yield r'htube_temp_median';
      yield serializers.serialize(
        object.htubeTempMedian,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.humPowMedian != null) {
      yield r'hum_pow_median';
      yield serializers.serialize(
        object.humPowMedian,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.humTempMedian != null) {
      yield r'hum_temp_median';
      yield serializers.serialize(
        object.humTempMedian,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.hypopneas != null) {
      yield r'hypopneas';
      yield serializers.serialize(
        object.hypopneas,
        specifiedType: const FullType.nullable(int),
      );
    }
    if (object.ieRatio95th != null) {
      yield r'ie_ratio_95th';
      yield serializers.serialize(
        object.ieRatio95th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.ieRatioMax != null) {
      yield r'ie_ratio_max';
      yield serializers.serialize(
        object.ieRatioMax,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.ieRatioMedian != null) {
      yield r'ie_ratio_median';
      yield serializers.serialize(
        object.ieRatioMedian,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.ipap95th != null) {
      yield r'ipap_95th';
      yield serializers.serialize(
        object.ipap95th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.ipapMax != null) {
      yield r'ipap_max';
      yield serializers.serialize(
        object.ipapMax,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.ipapMedian != null) {
      yield r'ipap_median';
      yield serializers.serialize(
        object.ipapMedian,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.leak95th != null) {
      yield r'leak_95th';
      yield serializers.serialize(
        object.leak95th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.leakMax != null) {
      yield r'leak_max';
      yield serializers.serialize(
        object.leakMax,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.leakMean != null) {
      yield r'leak_mean';
      yield serializers.serialize(
        object.leakMean,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.leakMedian != null) {
      yield r'leak_median';
      yield serializers.serialize(
        object.leakMedian,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.leakMin != null) {
      yield r'leak_min';
      yield serializers.serialize(
        object.leakMin,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.leakPercentile70 != null) {
      yield r'leak_percentile_70';
      yield serializers.serialize(
        object.leakPercentile70,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.maskEvents != null) {
      yield r'mask_events';
      yield serializers.serialize(
        object.maskEvents,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.minuteVentilation95th != null) {
      yield r'minute_ventilation_95th';
      yield serializers.serialize(
        object.minuteVentilation95th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.minuteVentilationMax != null) {
      yield r'minute_ventilation_max';
      yield serializers.serialize(
        object.minuteVentilationMax,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.minuteVentilationMean != null) {
      yield r'minute_ventilation_mean';
      yield serializers.serialize(
        object.minuteVentilationMean,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.minuteVentilationMin != null) {
      yield r'minute_ventilation_min';
      yield serializers.serialize(
        object.minuteVentilationMin,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.mixedApneas != null) {
      yield r'mixed_apneas';
      yield serializers.serialize(
        object.mixedApneas,
        specifiedType: const FullType.nullable(int),
      );
    }
    if (object.oai != null) {
      yield r'oai';
      yield serializers.serialize(
        object.oai,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.oaiDevice != null) {
      yield r'oai_device';
      yield serializers.serialize(
        object.oaiDevice,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.obstructiveApneas != null) {
      yield r'obstructive_apneas';
      yield serializers.serialize(
        object.obstructiveApneas,
        specifiedType: const FullType.nullable(int),
      );
    }
    if (object.pressure95th != null) {
      yield r'pressure_95th';
      yield serializers.serialize(
        object.pressure95th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.pressureMax != null) {
      yield r'pressure_max';
      yield serializers.serialize(
        object.pressureMax,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.pressureMean != null) {
      yield r'pressure_mean';
      yield serializers.serialize(
        object.pressureMean,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.pressureMedian != null) {
      yield r'pressure_median';
      yield serializers.serialize(
        object.pressureMedian,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.pressureMin != null) {
      yield r'pressure_min';
      yield serializers.serialize(
        object.pressureMin,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.pulseMax != null) {
      yield r'pulse_max';
      yield serializers.serialize(
        object.pulseMax,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.pulseMean != null) {
      yield r'pulse_mean';
      yield serializers.serialize(
        object.pulseMean,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.pulseMin != null) {
      yield r'pulse_min';
      yield serializers.serialize(
        object.pulseMin,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.rei != null) {
      yield r'rei';
      yield serializers.serialize(
        object.rei,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.reras != null) {
      yield r'reras';
      yield serializers.serialize(
        object.reras,
        specifiedType: const FullType.nullable(int),
      );
    }
    if (object.respiratoryRate95th != null) {
      yield r'respiratory_rate_95th';
      yield serializers.serialize(
        object.respiratoryRate95th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.respiratoryRateMax != null) {
      yield r'respiratory_rate_max';
      yield serializers.serialize(
        object.respiratoryRateMax,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.respiratoryRateMean != null) {
      yield r'respiratory_rate_mean';
      yield serializers.serialize(
        object.respiratoryRateMean,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.respiratoryRateMin != null) {
      yield r'respiratory_rate_min';
      yield serializers.serialize(
        object.respiratoryRateMin,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.rin != null) {
      yield r'rin';
      yield serializers.serialize(
        object.rin,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.spo295th != null) {
      yield r'spo2_95th';
      yield serializers.serialize(
        object.spo295th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.spo2Max != null) {
      yield r'spo2_max';
      yield serializers.serialize(
        object.spo2Max,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.spo2Mean != null) {
      yield r'spo2_mean';
      yield serializers.serialize(
        object.spo2Mean,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.spo2Median != null) {
      yield r'spo2_median';
      yield serializers.serialize(
        object.spo2Median,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.spo2Min != null) {
      yield r'spo2_min';
      yield serializers.serialize(
        object.spo2Min,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.spo2TimeBelow90 != null) {
      yield r'spo2_time_below_90';
      yield serializers.serialize(
        object.spo2TimeBelow90,
        specifiedType: const FullType.nullable(int),
      );
    }
    if (object.spontCycPct != null) {
      yield r'spont_cyc_pct';
      yield serializers.serialize(
        object.spontCycPct,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.ti95th != null) {
      yield r'ti_95th';
      yield serializers.serialize(
        object.ti95th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.tiMax != null) {
      yield r'ti_max';
      yield serializers.serialize(
        object.tiMax,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.tiMedian != null) {
      yield r'ti_median';
      yield serializers.serialize(
        object.tiMedian,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.tidalVolume95th != null) {
      yield r'tidal_volume_95th';
      yield serializers.serialize(
        object.tidalVolume95th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.tidalVolumeMax != null) {
      yield r'tidal_volume_max';
      yield serializers.serialize(
        object.tidalVolumeMax,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.tidalVolumeMean != null) {
      yield r'tidal_volume_mean';
      yield serializers.serialize(
        object.tidalVolumeMean,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.tidalVolumeMin != null) {
      yield r'tidal_volume_min';
      yield serializers.serialize(
        object.tidalVolumeMin,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.uai != null) {
      yield r'uai';
      yield serializers.serialize(
        object.uai,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.unclassifiedApneas != null) {
      yield r'unclassified_apneas';
      yield serializers.serialize(
        object.unclassifiedApneas,
        specifiedType: const FullType.nullable(int),
      );
    }
    if (object.usageHours != null) {
      yield r'usage_hours';
      yield serializers.serialize(
        object.usageHours,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.usageHoursDevice != null) {
      yield r'usage_hours_device';
      yield serializers.serialize(
        object.usageHoursDevice,
        specifiedType: const FullType.nullable(num),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    SessionStatistics object, {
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
    required SessionStatisticsBuilder result,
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
        case r'ahi_device':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.ahiDevice = valueDes;
          break;
        case r'ai':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.ai = valueDes;
          break;
        case r'amb_humidity_median':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.ambHumidityMedian = valueDes;
          break;
        case r'blow_flow_median':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.blowFlowMedian = valueDes;
          break;
        case r'blow_press_5th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.blowPress5th = valueDes;
          break;
        case r'blow_press_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.blowPress95th = valueDes;
          break;
        case r'cai':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.cai = valueDes;
          break;
        case r'cai_device':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.caiDevice = valueDes;
          break;
        case r'central_apneas':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.centralApneas = valueDes;
          break;
        case r'csr_pct':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.csrPct = valueDes;
          break;
        case r'epap_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.epap95th = valueDes;
          break;
        case r'epap_max':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.epapMax = valueDes;
          break;
        case r'epap_mean':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.epapMean = valueDes;
          break;
        case r'epap_median':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.epapMedian = valueDes;
          break;
        case r'epap_min':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.epapMin = valueDes;
          break;
        case r'flow_5th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.flow5th = valueDes;
          break;
        case r'flow_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.flow95th = valueDes;
          break;
        case r'flow_limitations':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.flowLimitations = valueDes;
          break;
        case r'hi':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.hi = valueDes;
          break;
        case r'hi_device':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.hiDevice = valueDes;
          break;
        case r'htube_pow_median':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.htubePowMedian = valueDes;
          break;
        case r'htube_temp_median':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.htubeTempMedian = valueDes;
          break;
        case r'hum_pow_median':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.humPowMedian = valueDes;
          break;
        case r'hum_temp_median':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.humTempMedian = valueDes;
          break;
        case r'hypopneas':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.hypopneas = valueDes;
          break;
        case r'ie_ratio_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.ieRatio95th = valueDes;
          break;
        case r'ie_ratio_max':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.ieRatioMax = valueDes;
          break;
        case r'ie_ratio_median':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.ieRatioMedian = valueDes;
          break;
        case r'ipap_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.ipap95th = valueDes;
          break;
        case r'ipap_max':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.ipapMax = valueDes;
          break;
        case r'ipap_median':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.ipapMedian = valueDes;
          break;
        case r'leak_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.leak95th = valueDes;
          break;
        case r'leak_max':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.leakMax = valueDes;
          break;
        case r'leak_mean':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.leakMean = valueDes;
          break;
        case r'leak_median':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.leakMedian = valueDes;
          break;
        case r'leak_min':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.leakMin = valueDes;
          break;
        case r'leak_percentile_70':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.leakPercentile70 = valueDes;
          break;
        case r'mask_events':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.maskEvents = valueDes;
          break;
        case r'minute_ventilation_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.minuteVentilation95th = valueDes;
          break;
        case r'minute_ventilation_max':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.minuteVentilationMax = valueDes;
          break;
        case r'minute_ventilation_mean':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.minuteVentilationMean = valueDes;
          break;
        case r'minute_ventilation_min':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.minuteVentilationMin = valueDes;
          break;
        case r'mixed_apneas':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.mixedApneas = valueDes;
          break;
        case r'oai':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.oai = valueDes;
          break;
        case r'oai_device':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.oaiDevice = valueDes;
          break;
        case r'obstructive_apneas':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.obstructiveApneas = valueDes;
          break;
        case r'pressure_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.pressure95th = valueDes;
          break;
        case r'pressure_max':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.pressureMax = valueDes;
          break;
        case r'pressure_mean':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.pressureMean = valueDes;
          break;
        case r'pressure_median':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.pressureMedian = valueDes;
          break;
        case r'pressure_min':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.pressureMin = valueDes;
          break;
        case r'pulse_max':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.pulseMax = valueDes;
          break;
        case r'pulse_mean':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.pulseMean = valueDes;
          break;
        case r'pulse_min':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.pulseMin = valueDes;
          break;
        case r'rei':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.rei = valueDes;
          break;
        case r'reras':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.reras = valueDes;
          break;
        case r'respiratory_rate_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.respiratoryRate95th = valueDes;
          break;
        case r'respiratory_rate_max':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.respiratoryRateMax = valueDes;
          break;
        case r'respiratory_rate_mean':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.respiratoryRateMean = valueDes;
          break;
        case r'respiratory_rate_min':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.respiratoryRateMin = valueDes;
          break;
        case r'rin':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.rin = valueDes;
          break;
        case r'spo2_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.spo295th = valueDes;
          break;
        case r'spo2_max':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.spo2Max = valueDes;
          break;
        case r'spo2_mean':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.spo2Mean = valueDes;
          break;
        case r'spo2_median':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.spo2Median = valueDes;
          break;
        case r'spo2_min':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.spo2Min = valueDes;
          break;
        case r'spo2_time_below_90':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.spo2TimeBelow90 = valueDes;
          break;
        case r'spont_cyc_pct':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.spontCycPct = valueDes;
          break;
        case r'ti_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.ti95th = valueDes;
          break;
        case r'ti_max':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.tiMax = valueDes;
          break;
        case r'ti_median':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.tiMedian = valueDes;
          break;
        case r'tidal_volume_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.tidalVolume95th = valueDes;
          break;
        case r'tidal_volume_max':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.tidalVolumeMax = valueDes;
          break;
        case r'tidal_volume_mean':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.tidalVolumeMean = valueDes;
          break;
        case r'tidal_volume_min':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.tidalVolumeMin = valueDes;
          break;
        case r'uai':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.uai = valueDes;
          break;
        case r'unclassified_apneas':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.unclassifiedApneas = valueDes;
          break;
        case r'usage_hours':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.usageHours = valueDes;
          break;
        case r'usage_hours_device':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.usageHoursDevice = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  SessionStatistics deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = SessionStatisticsBuilder();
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
