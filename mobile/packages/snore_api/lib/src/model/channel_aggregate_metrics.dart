//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'channel_aggregate_metrics.g.dart';

/// Per-channel aggregate metrics across the validated date range.
///
/// Properties:
/// * [meanBias]
/// * [meanMedianAbsError]
/// * [meanSpearmanR]
/// * [sessionsWithData] - Sessions where this channel has at least one aligned pair
@BuiltValue()
abstract class ChannelAggregateMetrics
    implements Built<ChannelAggregateMetrics, ChannelAggregateMetricsBuilder> {
  @BuiltValueField(wireName: r'mean_bias')
  num? get meanBias;

  @BuiltValueField(wireName: r'mean_median_abs_error')
  num? get meanMedianAbsError;

  @BuiltValueField(wireName: r'mean_spearman_r')
  num? get meanSpearmanR;

  /// Sessions where this channel has at least one aligned pair
  @BuiltValueField(wireName: r'sessions_with_data')
  int get sessionsWithData;

  ChannelAggregateMetrics._();

  factory ChannelAggregateMetrics(
          [void updates(ChannelAggregateMetricsBuilder b)]) =
      _$ChannelAggregateMetrics;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(ChannelAggregateMetricsBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<ChannelAggregateMetrics> get serializer =>
      _$ChannelAggregateMetricsSerializer();
}

class _$ChannelAggregateMetricsSerializer
    implements PrimitiveSerializer<ChannelAggregateMetrics> {
  @override
  final Iterable<Type> types = const [
    ChannelAggregateMetrics,
    _$ChannelAggregateMetrics
  ];

  @override
  final String wireName = r'ChannelAggregateMetrics';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    ChannelAggregateMetrics object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.meanBias != null) {
      yield r'mean_bias';
      yield serializers.serialize(
        object.meanBias,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.meanMedianAbsError != null) {
      yield r'mean_median_abs_error';
      yield serializers.serialize(
        object.meanMedianAbsError,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.meanSpearmanR != null) {
      yield r'mean_spearman_r';
      yield serializers.serialize(
        object.meanSpearmanR,
        specifiedType: const FullType.nullable(num),
      );
    }
    yield r'sessions_with_data';
    yield serializers.serialize(
      object.sessionsWithData,
      specifiedType: const FullType(int),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    ChannelAggregateMetrics object, {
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
    required ChannelAggregateMetricsBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'mean_bias':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.meanBias = valueDes;
          break;
        case r'mean_median_abs_error':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.meanMedianAbsError = valueDes;
          break;
        case r'mean_spearman_r':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.meanSpearmanR = valueDes;
          break;
        case r'sessions_with_data':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionsWithData = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  ChannelAggregateMetrics deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = ChannelAggregateMetricsBuilder();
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
