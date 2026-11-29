//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'fl_aggregate_metrics.g.dart';

/// Aggregate FL validation metrics across multiple sessions.
///
/// Properties:
/// * [crossNightSpearmanP]
/// * [crossNightSpearmanR]
/// * [meanAucClassT25]
/// * [meanAucClassT50]
/// * [meanAucT25]
/// * [meanAucT50]
/// * [meanSpearmanClassWeightR]
/// * [meanSpearmanFlatnessR]
/// * [meanSpearmanFlatteningR]
/// * [sessionsCompared] - Sessions with metrics computed
/// * [sessionsSkippedNoAnalysis] - Sessions skipped: no completed analysis result
/// * [sessionsSkippedNoFlg] - Sessions skipped: no FLG waveform row
/// * [sessionsSkippedNoValidBreaths] - Sessions skipped: no leak-valid breaths with required fields
/// * [totalSessions] - Sessions in the requested date range
@BuiltValue()
abstract class FlAggregateMetrics
    implements Built<FlAggregateMetrics, FlAggregateMetricsBuilder> {
  @BuiltValueField(wireName: r'cross_night_spearman_p')
  num? get crossNightSpearmanP;

  @BuiltValueField(wireName: r'cross_night_spearman_r')
  num? get crossNightSpearmanR;

  @BuiltValueField(wireName: r'mean_auc_class_t25')
  num? get meanAucClassT25;

  @BuiltValueField(wireName: r'mean_auc_class_t50')
  num? get meanAucClassT50;

  @BuiltValueField(wireName: r'mean_auc_t25')
  num? get meanAucT25;

  @BuiltValueField(wireName: r'mean_auc_t50')
  num? get meanAucT50;

  @BuiltValueField(wireName: r'mean_spearman_class_weight_r')
  num? get meanSpearmanClassWeightR;

  @BuiltValueField(wireName: r'mean_spearman_flatness_r')
  num? get meanSpearmanFlatnessR;

  @BuiltValueField(wireName: r'mean_spearman_flattening_r')
  num? get meanSpearmanFlatteningR;

  /// Sessions with metrics computed
  @BuiltValueField(wireName: r'sessions_compared')
  int get sessionsCompared;

  /// Sessions skipped: no completed analysis result
  @BuiltValueField(wireName: r'sessions_skipped_no_analysis')
  int get sessionsSkippedNoAnalysis;

  /// Sessions skipped: no FLG waveform row
  @BuiltValueField(wireName: r'sessions_skipped_no_flg')
  int get sessionsSkippedNoFlg;

  /// Sessions skipped: no leak-valid breaths with required fields
  @BuiltValueField(wireName: r'sessions_skipped_no_valid_breaths')
  int get sessionsSkippedNoValidBreaths;

  /// Sessions in the requested date range
  @BuiltValueField(wireName: r'total_sessions')
  int get totalSessions;

  FlAggregateMetrics._();

  factory FlAggregateMetrics([void updates(FlAggregateMetricsBuilder b)]) =
      _$FlAggregateMetrics;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(FlAggregateMetricsBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<FlAggregateMetrics> get serializer =>
      _$FlAggregateMetricsSerializer();
}

class _$FlAggregateMetricsSerializer
    implements PrimitiveSerializer<FlAggregateMetrics> {
  @override
  final Iterable<Type> types = const [FlAggregateMetrics, _$FlAggregateMetrics];

  @override
  final String wireName = r'FlAggregateMetrics';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    FlAggregateMetrics object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.crossNightSpearmanP != null) {
      yield r'cross_night_spearman_p';
      yield serializers.serialize(
        object.crossNightSpearmanP,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.crossNightSpearmanR != null) {
      yield r'cross_night_spearman_r';
      yield serializers.serialize(
        object.crossNightSpearmanR,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.meanAucClassT25 != null) {
      yield r'mean_auc_class_t25';
      yield serializers.serialize(
        object.meanAucClassT25,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.meanAucClassT50 != null) {
      yield r'mean_auc_class_t50';
      yield serializers.serialize(
        object.meanAucClassT50,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.meanAucT25 != null) {
      yield r'mean_auc_t25';
      yield serializers.serialize(
        object.meanAucT25,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.meanAucT50 != null) {
      yield r'mean_auc_t50';
      yield serializers.serialize(
        object.meanAucT50,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.meanSpearmanClassWeightR != null) {
      yield r'mean_spearman_class_weight_r';
      yield serializers.serialize(
        object.meanSpearmanClassWeightR,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.meanSpearmanFlatnessR != null) {
      yield r'mean_spearman_flatness_r';
      yield serializers.serialize(
        object.meanSpearmanFlatnessR,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.meanSpearmanFlatteningR != null) {
      yield r'mean_spearman_flattening_r';
      yield serializers.serialize(
        object.meanSpearmanFlatteningR,
        specifiedType: const FullType.nullable(num),
      );
    }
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
    yield r'sessions_skipped_no_flg';
    yield serializers.serialize(
      object.sessionsSkippedNoFlg,
      specifiedType: const FullType(int),
    );
    yield r'sessions_skipped_no_valid_breaths';
    yield serializers.serialize(
      object.sessionsSkippedNoValidBreaths,
      specifiedType: const FullType(int),
    );
    yield r'total_sessions';
    yield serializers.serialize(
      object.totalSessions,
      specifiedType: const FullType(int),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    FlAggregateMetrics object, {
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
    required FlAggregateMetricsBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'cross_night_spearman_p':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.crossNightSpearmanP = valueDes;
          break;
        case r'cross_night_spearman_r':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.crossNightSpearmanR = valueDes;
          break;
        case r'mean_auc_class_t25':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.meanAucClassT25 = valueDes;
          break;
        case r'mean_auc_class_t50':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.meanAucClassT50 = valueDes;
          break;
        case r'mean_auc_t25':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.meanAucT25 = valueDes;
          break;
        case r'mean_auc_t50':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.meanAucT50 = valueDes;
          break;
        case r'mean_spearman_class_weight_r':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.meanSpearmanClassWeightR = valueDes;
          break;
        case r'mean_spearman_flatness_r':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.meanSpearmanFlatnessR = valueDes;
          break;
        case r'mean_spearman_flattening_r':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.meanSpearmanFlatteningR = valueDes;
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
        case r'sessions_skipped_no_flg':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionsSkippedNoFlg = valueDes;
          break;
        case r'sessions_skipped_no_valid_breaths':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionsSkippedNoValidBreaths = valueDes;
          break;
        case r'total_sessions':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.totalSessions = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  FlAggregateMetrics deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = FlAggregateMetricsBuilder();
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
