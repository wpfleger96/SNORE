//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/channel_aggregate_metrics.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'breath_trends_aggregate_metrics.g.dart';

/// Aggregate breath-trends validation metrics across multiple sessions.
///
/// Properties:
/// * [ieRatio] - Aggregate for the I:E ratio channel
/// * [rr] - Aggregate for the RR channel
/// * [sessionsCompared] - Sessions with analysis and valid breaths (skipped_reason is None)
/// * [sessionsSkippedNoAnalysis] - Sessions skipped: no completed analysis result
/// * [sessionsSkippedNoValidBreaths] - Sessions skipped: no leak-valid breaths with timing columns
/// * [ti] - Aggregate for the Ti channel
/// * [totalSessions] - Sessions in the requested date range
/// * [tv] - Aggregate for the TV channel
@BuiltValue()
abstract class BreathTrendsAggregateMetrics
    implements
        Built<BreathTrendsAggregateMetrics,
            BreathTrendsAggregateMetricsBuilder> {
  /// Aggregate for the I:E ratio channel
  @BuiltValueField(wireName: r'ie_ratio')
  ChannelAggregateMetrics get ieRatio;

  /// Aggregate for the RR channel
  @BuiltValueField(wireName: r'rr')
  ChannelAggregateMetrics get rr;

  /// Sessions with analysis and valid breaths (skipped_reason is None)
  @BuiltValueField(wireName: r'sessions_compared')
  int get sessionsCompared;

  /// Sessions skipped: no completed analysis result
  @BuiltValueField(wireName: r'sessions_skipped_no_analysis')
  int get sessionsSkippedNoAnalysis;

  /// Sessions skipped: no leak-valid breaths with timing columns
  @BuiltValueField(wireName: r'sessions_skipped_no_valid_breaths')
  int get sessionsSkippedNoValidBreaths;

  /// Aggregate for the Ti channel
  @BuiltValueField(wireName: r'ti')
  ChannelAggregateMetrics get ti;

  /// Sessions in the requested date range
  @BuiltValueField(wireName: r'total_sessions')
  int get totalSessions;

  /// Aggregate for the TV channel
  @BuiltValueField(wireName: r'tv')
  ChannelAggregateMetrics get tv;

  BreathTrendsAggregateMetrics._();

  factory BreathTrendsAggregateMetrics(
          [void updates(BreathTrendsAggregateMetricsBuilder b)]) =
      _$BreathTrendsAggregateMetrics;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(BreathTrendsAggregateMetricsBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<BreathTrendsAggregateMetrics> get serializer =>
      _$BreathTrendsAggregateMetricsSerializer();
}

class _$BreathTrendsAggregateMetricsSerializer
    implements PrimitiveSerializer<BreathTrendsAggregateMetrics> {
  @override
  final Iterable<Type> types = const [
    BreathTrendsAggregateMetrics,
    _$BreathTrendsAggregateMetrics
  ];

  @override
  final String wireName = r'BreathTrendsAggregateMetrics';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    BreathTrendsAggregateMetrics object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'ie_ratio';
    yield serializers.serialize(
      object.ieRatio,
      specifiedType: const FullType(ChannelAggregateMetrics),
    );
    yield r'rr';
    yield serializers.serialize(
      object.rr,
      specifiedType: const FullType(ChannelAggregateMetrics),
    );
    yield r'sessions_compared';
    yield serializers.serialize(
      object.sessionsCompared,
      specifiedType: const FullType(int),
    );
    yield r'sessions_skipped_no_analysis';
    yield serializers.serialize(
      object.sessionsSkippedNoAnalysis,
      specifiedType: const FullType(int),
    );
    yield r'sessions_skipped_no_valid_breaths';
    yield serializers.serialize(
      object.sessionsSkippedNoValidBreaths,
      specifiedType: const FullType(int),
    );
    yield r'ti';
    yield serializers.serialize(
      object.ti,
      specifiedType: const FullType(ChannelAggregateMetrics),
    );
    yield r'total_sessions';
    yield serializers.serialize(
      object.totalSessions,
      specifiedType: const FullType(int),
    );
    yield r'tv';
    yield serializers.serialize(
      object.tv,
      specifiedType: const FullType(ChannelAggregateMetrics),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    BreathTrendsAggregateMetrics object, {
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
    required BreathTrendsAggregateMetricsBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'ie_ratio':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(ChannelAggregateMetrics),
          ) as ChannelAggregateMetrics;
          result.ieRatio.replace(valueDes);
          break;
        case r'rr':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(ChannelAggregateMetrics),
          ) as ChannelAggregateMetrics;
          result.rr.replace(valueDes);
          break;
        case r'sessions_compared':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionsCompared = valueDes;
          break;
        case r'sessions_skipped_no_analysis':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionsSkippedNoAnalysis = valueDes;
          break;
        case r'sessions_skipped_no_valid_breaths':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionsSkippedNoValidBreaths = valueDes;
          break;
        case r'ti':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(ChannelAggregateMetrics),
          ) as ChannelAggregateMetrics;
          result.ti.replace(valueDes);
          break;
        case r'total_sessions':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.totalSessions = valueDes;
          break;
        case r'tv':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(ChannelAggregateMetrics),
          ) as ChannelAggregateMetrics;
          result.tv.replace(valueDes);
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  BreathTrendsAggregateMetrics deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = BreathTrendsAggregateMetricsBuilder();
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
