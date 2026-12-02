//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'device_channel_stats.g.dart';

/// Distribution of the stored FL, snore, respiratory and pulse waveforms.  Each statistic is taken over the samples pooled across the sessions of the parent response; a channel none of them has reads null.
///
/// Properties:
/// * [deviceFlg95th]
/// * [deviceFlg995th]
/// * [deviceFlgMax]
/// * [deviceFlgMedian]
/// * [deviceFlgMin]
/// * [ieRatio95th]
/// * [ieRatio995th]
/// * [ieRatioMax]
/// * [ieRatioMedian]
/// * [ieRatioMin]
/// * [minuteVentilation95th]
/// * [minuteVentilation995th]
/// * [minuteVentilationMax]
/// * [minuteVentilationMedian]
/// * [minuteVentilationMin]
/// * [pulse95th]
/// * [pulse995th]
/// * [pulseMax]
/// * [pulseMedian]
/// * [pulseMin]
/// * [respiratoryRate95th]
/// * [respiratoryRate995th]
/// * [respiratoryRateMax]
/// * [respiratoryRateMedian]
/// * [respiratoryRateMin]
/// * [snore95th]
/// * [snore995th]
/// * [snoreMax]
/// * [snoreMedian]
/// * [snoreMin]
/// * [ti95th]
/// * [ti995th]
/// * [tiMax]
/// * [tiMedian]
/// * [tiMin]
/// * [tidalVolume95th]
/// * [tidalVolume995th]
/// * [tidalVolumeMax]
/// * [tidalVolumeMedian]
/// * [tidalVolumeMin]
@BuiltValue()
abstract class DeviceChannelStats
    implements Built<DeviceChannelStats, DeviceChannelStatsBuilder> {
  @BuiltValueField(wireName: r'device_flg_95th')
  num? get deviceFlg95th;

  @BuiltValueField(wireName: r'device_flg_99_5th')
  num? get deviceFlg995th;

  @BuiltValueField(wireName: r'device_flg_max')
  num? get deviceFlgMax;

  @BuiltValueField(wireName: r'device_flg_median')
  num? get deviceFlgMedian;

  @BuiltValueField(wireName: r'device_flg_min')
  num? get deviceFlgMin;

  @BuiltValueField(wireName: r'ie_ratio_95th')
  num? get ieRatio95th;

  @BuiltValueField(wireName: r'ie_ratio_99_5th')
  num? get ieRatio995th;

  @BuiltValueField(wireName: r'ie_ratio_max')
  num? get ieRatioMax;

  @BuiltValueField(wireName: r'ie_ratio_median')
  num? get ieRatioMedian;

  @BuiltValueField(wireName: r'ie_ratio_min')
  num? get ieRatioMin;

  @BuiltValueField(wireName: r'minute_ventilation_95th')
  num? get minuteVentilation95th;

  @BuiltValueField(wireName: r'minute_ventilation_99_5th')
  num? get minuteVentilation995th;

  @BuiltValueField(wireName: r'minute_ventilation_max')
  num? get minuteVentilationMax;

  @BuiltValueField(wireName: r'minute_ventilation_median')
  num? get minuteVentilationMedian;

  @BuiltValueField(wireName: r'minute_ventilation_min')
  num? get minuteVentilationMin;

  @BuiltValueField(wireName: r'pulse_95th')
  num? get pulse95th;

  @BuiltValueField(wireName: r'pulse_99_5th')
  num? get pulse995th;

  @BuiltValueField(wireName: r'pulse_max')
  num? get pulseMax;

  @BuiltValueField(wireName: r'pulse_median')
  num? get pulseMedian;

  @BuiltValueField(wireName: r'pulse_min')
  num? get pulseMin;

  @BuiltValueField(wireName: r'respiratory_rate_95th')
  num? get respiratoryRate95th;

  @BuiltValueField(wireName: r'respiratory_rate_99_5th')
  num? get respiratoryRate995th;

  @BuiltValueField(wireName: r'respiratory_rate_max')
  num? get respiratoryRateMax;

  @BuiltValueField(wireName: r'respiratory_rate_median')
  num? get respiratoryRateMedian;

  @BuiltValueField(wireName: r'respiratory_rate_min')
  num? get respiratoryRateMin;

  @BuiltValueField(wireName: r'snore_95th')
  num? get snore95th;

  @BuiltValueField(wireName: r'snore_99_5th')
  num? get snore995th;

  @BuiltValueField(wireName: r'snore_max')
  num? get snoreMax;

  @BuiltValueField(wireName: r'snore_median')
  num? get snoreMedian;

  @BuiltValueField(wireName: r'snore_min')
  num? get snoreMin;

  @BuiltValueField(wireName: r'ti_95th')
  num? get ti95th;

  @BuiltValueField(wireName: r'ti_99_5th')
  num? get ti995th;

  @BuiltValueField(wireName: r'ti_max')
  num? get tiMax;

  @BuiltValueField(wireName: r'ti_median')
  num? get tiMedian;

  @BuiltValueField(wireName: r'ti_min')
  num? get tiMin;

  @BuiltValueField(wireName: r'tidal_volume_95th')
  num? get tidalVolume95th;

  @BuiltValueField(wireName: r'tidal_volume_99_5th')
  num? get tidalVolume995th;

  @BuiltValueField(wireName: r'tidal_volume_max')
  num? get tidalVolumeMax;

  @BuiltValueField(wireName: r'tidal_volume_median')
  num? get tidalVolumeMedian;

  @BuiltValueField(wireName: r'tidal_volume_min')
  num? get tidalVolumeMin;

  DeviceChannelStats._();

  factory DeviceChannelStats([void updates(DeviceChannelStatsBuilder b)]) =
      _$DeviceChannelStats;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(DeviceChannelStatsBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<DeviceChannelStats> get serializer =>
      _$DeviceChannelStatsSerializer();
}

class _$DeviceChannelStatsSerializer
    implements PrimitiveSerializer<DeviceChannelStats> {
  @override
  final Iterable<Type> types = const [DeviceChannelStats, _$DeviceChannelStats];

  @override
  final String wireName = r'DeviceChannelStats';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    DeviceChannelStats object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.deviceFlg95th != null) {
      yield r'device_flg_95th';
      yield serializers.serialize(
        object.deviceFlg95th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.deviceFlg995th != null) {
      yield r'device_flg_99_5th';
      yield serializers.serialize(
        object.deviceFlg995th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.deviceFlgMax != null) {
      yield r'device_flg_max';
      yield serializers.serialize(
        object.deviceFlgMax,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.deviceFlgMedian != null) {
      yield r'device_flg_median';
      yield serializers.serialize(
        object.deviceFlgMedian,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.deviceFlgMin != null) {
      yield r'device_flg_min';
      yield serializers.serialize(
        object.deviceFlgMin,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.ieRatio95th != null) {
      yield r'ie_ratio_95th';
      yield serializers.serialize(
        object.ieRatio95th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.ieRatio995th != null) {
      yield r'ie_ratio_99_5th';
      yield serializers.serialize(
        object.ieRatio995th,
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
    if (object.ieRatioMin != null) {
      yield r'ie_ratio_min';
      yield serializers.serialize(
        object.ieRatioMin,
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
    if (object.minuteVentilation995th != null) {
      yield r'minute_ventilation_99_5th';
      yield serializers.serialize(
        object.minuteVentilation995th,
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
    if (object.minuteVentilationMedian != null) {
      yield r'minute_ventilation_median';
      yield serializers.serialize(
        object.minuteVentilationMedian,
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
    if (object.pulse95th != null) {
      yield r'pulse_95th';
      yield serializers.serialize(
        object.pulse95th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.pulse995th != null) {
      yield r'pulse_99_5th';
      yield serializers.serialize(
        object.pulse995th,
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
    if (object.pulseMedian != null) {
      yield r'pulse_median';
      yield serializers.serialize(
        object.pulseMedian,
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
    if (object.respiratoryRate95th != null) {
      yield r'respiratory_rate_95th';
      yield serializers.serialize(
        object.respiratoryRate95th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.respiratoryRate995th != null) {
      yield r'respiratory_rate_99_5th';
      yield serializers.serialize(
        object.respiratoryRate995th,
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
    if (object.respiratoryRateMedian != null) {
      yield r'respiratory_rate_median';
      yield serializers.serialize(
        object.respiratoryRateMedian,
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
    if (object.snore95th != null) {
      yield r'snore_95th';
      yield serializers.serialize(
        object.snore95th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.snore995th != null) {
      yield r'snore_99_5th';
      yield serializers.serialize(
        object.snore995th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.snoreMax != null) {
      yield r'snore_max';
      yield serializers.serialize(
        object.snoreMax,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.snoreMedian != null) {
      yield r'snore_median';
      yield serializers.serialize(
        object.snoreMedian,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.snoreMin != null) {
      yield r'snore_min';
      yield serializers.serialize(
        object.snoreMin,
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
    if (object.ti995th != null) {
      yield r'ti_99_5th';
      yield serializers.serialize(
        object.ti995th,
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
    if (object.tiMin != null) {
      yield r'ti_min';
      yield serializers.serialize(
        object.tiMin,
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
    if (object.tidalVolume995th != null) {
      yield r'tidal_volume_99_5th';
      yield serializers.serialize(
        object.tidalVolume995th,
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
    if (object.tidalVolumeMedian != null) {
      yield r'tidal_volume_median';
      yield serializers.serialize(
        object.tidalVolumeMedian,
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
  }

  @override
  Object serialize(
    Serializers serializers,
    DeviceChannelStats object, {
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
    required DeviceChannelStatsBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'device_flg_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.deviceFlg95th = valueDes;
          break;
        case r'device_flg_99_5th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.deviceFlg995th = valueDes;
          break;
        case r'device_flg_max':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.deviceFlgMax = valueDes;
          break;
        case r'device_flg_median':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.deviceFlgMedian = valueDes;
          break;
        case r'device_flg_min':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.deviceFlgMin = valueDes;
          break;
        case r'ie_ratio_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.ieRatio95th = valueDes;
          break;
        case r'ie_ratio_99_5th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.ieRatio995th = valueDes;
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
        case r'ie_ratio_min':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.ieRatioMin = valueDes;
          break;
        case r'minute_ventilation_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.minuteVentilation95th = valueDes;
          break;
        case r'minute_ventilation_99_5th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.minuteVentilation995th = valueDes;
          break;
        case r'minute_ventilation_max':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.minuteVentilationMax = valueDes;
          break;
        case r'minute_ventilation_median':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.minuteVentilationMedian = valueDes;
          break;
        case r'minute_ventilation_min':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.minuteVentilationMin = valueDes;
          break;
        case r'pulse_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.pulse95th = valueDes;
          break;
        case r'pulse_99_5th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.pulse995th = valueDes;
          break;
        case r'pulse_max':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.pulseMax = valueDes;
          break;
        case r'pulse_median':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.pulseMedian = valueDes;
          break;
        case r'pulse_min':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.pulseMin = valueDes;
          break;
        case r'respiratory_rate_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.respiratoryRate95th = valueDes;
          break;
        case r'respiratory_rate_99_5th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.respiratoryRate995th = valueDes;
          break;
        case r'respiratory_rate_max':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.respiratoryRateMax = valueDes;
          break;
        case r'respiratory_rate_median':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.respiratoryRateMedian = valueDes;
          break;
        case r'respiratory_rate_min':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.respiratoryRateMin = valueDes;
          break;
        case r'snore_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.snore95th = valueDes;
          break;
        case r'snore_99_5th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.snore995th = valueDes;
          break;
        case r'snore_max':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.snoreMax = valueDes;
          break;
        case r'snore_median':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.snoreMedian = valueDes;
          break;
        case r'snore_min':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.snoreMin = valueDes;
          break;
        case r'ti_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.ti95th = valueDes;
          break;
        case r'ti_99_5th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.ti995th = valueDes;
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
        case r'ti_min':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.tiMin = valueDes;
          break;
        case r'tidal_volume_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.tidalVolume95th = valueDes;
          break;
        case r'tidal_volume_99_5th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.tidalVolume995th = valueDes;
          break;
        case r'tidal_volume_max':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.tidalVolumeMax = valueDes;
          break;
        case r'tidal_volume_median':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.tidalVolumeMedian = valueDes;
          break;
        case r'tidal_volume_min':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.tidalVolumeMin = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  DeviceChannelStats deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = DeviceChannelStatsBuilder();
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
