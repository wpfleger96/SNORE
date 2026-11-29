//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'rera_aggregate_metrics.g.dart';

/// Aggregate RERA validation metrics across a date range.
///
/// Properties:
/// * [amplitudeDensity]
/// * [chancePrecisionFloor]
/// * [machineReDensity]
/// * [matchToleranceSeconds] - Start-time tolerance used for machine-RE matching
/// * [meanAmplitudeF1]
/// * [meanAmplitudePrecision]
/// * [meanAmplitudeSensitivity]
/// * [meanProxyF1]
/// * [meanProxyPrecision]
/// * [meanProxySensitivity]
/// * [pooledAmplitudePrecision]
/// * [pooledAmplitudeSensitivity]
/// * [pooledProxyPrecision]
/// * [pooledProxySensitivity]
/// * [proxyDensity]
/// * [scoredChancePrecisionFloor]
/// * [sessionsSkippedError] - Sessions skipped: unhandled error during validation
/// * [sessionsSkippedNoAnalysis] - Sessions skipped: no completed analysis result
/// * [sessionsSkippedNoMachineRe] - Sessions skipped: device flagged zero RE (dominant case)
/// * [sessionsSkippedNoValidBreaths] - Sessions skipped: analysis present but no stored breaths
/// * [sessionsWithMachineRe] - Sessions the device flagged >= 1 RE — the scored population
/// * [totalAmplitudeReras] - [EXPERIMENTAL] Total amplitude-detector RERAs
/// * [totalMachineRe] - Total machine RE across all sessions
/// * [totalProxyReras] - [EXPERIMENTAL] Total FL-run-proxy RERAs
/// * [totalSessions] - Sessions in the requested range
@BuiltValue()
abstract class ReraAggregateMetrics
    implements Built<ReraAggregateMetrics, ReraAggregateMetricsBuilder> {
  @BuiltValueField(wireName: r'amplitude_density')
  num? get amplitudeDensity;

  @BuiltValueField(wireName: r'chance_precision_floor')
  num? get chancePrecisionFloor;

  @BuiltValueField(wireName: r'machine_re_density')
  num? get machineReDensity;

  /// Start-time tolerance used for machine-RE matching
  @BuiltValueField(wireName: r'match_tolerance_seconds')
  num get matchToleranceSeconds;

  @BuiltValueField(wireName: r'mean_amplitude_f1')
  num? get meanAmplitudeF1;

  @BuiltValueField(wireName: r'mean_amplitude_precision')
  num? get meanAmplitudePrecision;

  @BuiltValueField(wireName: r'mean_amplitude_sensitivity')
  num? get meanAmplitudeSensitivity;

  @BuiltValueField(wireName: r'mean_proxy_f1')
  num? get meanProxyF1;

  @BuiltValueField(wireName: r'mean_proxy_precision')
  num? get meanProxyPrecision;

  @BuiltValueField(wireName: r'mean_proxy_sensitivity')
  num? get meanProxySensitivity;

  @BuiltValueField(wireName: r'pooled_amplitude_precision')
  num? get pooledAmplitudePrecision;

  @BuiltValueField(wireName: r'pooled_amplitude_sensitivity')
  num? get pooledAmplitudeSensitivity;

  @BuiltValueField(wireName: r'pooled_proxy_precision')
  num? get pooledProxyPrecision;

  @BuiltValueField(wireName: r'pooled_proxy_sensitivity')
  num? get pooledProxySensitivity;

  @BuiltValueField(wireName: r'proxy_density')
  num? get proxyDensity;

  @BuiltValueField(wireName: r'scored_chance_precision_floor')
  num? get scoredChancePrecisionFloor;

  /// Sessions skipped: unhandled error during validation
  @BuiltValueField(wireName: r'sessions_skipped_error')
  int get sessionsSkippedError;

  /// Sessions skipped: no completed analysis result
  @BuiltValueField(wireName: r'sessions_skipped_no_analysis')
  int get sessionsSkippedNoAnalysis;

  /// Sessions skipped: device flagged zero RE (dominant case)
  @BuiltValueField(wireName: r'sessions_skipped_no_machine_re')
  int get sessionsSkippedNoMachineRe;

  /// Sessions skipped: analysis present but no stored breaths
  @BuiltValueField(wireName: r'sessions_skipped_no_valid_breaths')
  int get sessionsSkippedNoValidBreaths;

  /// Sessions the device flagged >= 1 RE — the scored population
  @BuiltValueField(wireName: r'sessions_with_machine_re')
  int get sessionsWithMachineRe;

  /// [EXPERIMENTAL] Total amplitude-detector RERAs
  @BuiltValueField(wireName: r'total_amplitude_reras')
  int get totalAmplitudeReras;

  /// Total machine RE across all sessions
  @BuiltValueField(wireName: r'total_machine_re')
  int get totalMachineRe;

  /// [EXPERIMENTAL] Total FL-run-proxy RERAs
  @BuiltValueField(wireName: r'total_proxy_reras')
  int get totalProxyReras;

  /// Sessions in the requested range
  @BuiltValueField(wireName: r'total_sessions')
  int get totalSessions;

  ReraAggregateMetrics._();

  factory ReraAggregateMetrics([void updates(ReraAggregateMetricsBuilder b)]) =
      _$ReraAggregateMetrics;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(ReraAggregateMetricsBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<ReraAggregateMetrics> get serializer =>
      _$ReraAggregateMetricsSerializer();
}

class _$ReraAggregateMetricsSerializer
    implements PrimitiveSerializer<ReraAggregateMetrics> {
  @override
  final Iterable<Type> types = const [
    ReraAggregateMetrics,
    _$ReraAggregateMetrics
  ];

  @override
  final String wireName = r'ReraAggregateMetrics';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    ReraAggregateMetrics object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.amplitudeDensity != null) {
      yield r'amplitude_density';
      yield serializers.serialize(
        object.amplitudeDensity,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.chancePrecisionFloor != null) {
      yield r'chance_precision_floor';
      yield serializers.serialize(
        object.chancePrecisionFloor,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.machineReDensity != null) {
      yield r'machine_re_density';
      yield serializers.serialize(
        object.machineReDensity,
        specifiedType: const FullType.nullable(num),
      );
    }
    yield r'match_tolerance_seconds';
    yield serializers.serialize(
      object.matchToleranceSeconds,
      specifiedType: const FullType(num),
    );
    if (object.meanAmplitudeF1 != null) {
      yield r'mean_amplitude_f1';
      yield serializers.serialize(
        object.meanAmplitudeF1,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.meanAmplitudePrecision != null) {
      yield r'mean_amplitude_precision';
      yield serializers.serialize(
        object.meanAmplitudePrecision,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.meanAmplitudeSensitivity != null) {
      yield r'mean_amplitude_sensitivity';
      yield serializers.serialize(
        object.meanAmplitudeSensitivity,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.meanProxyF1 != null) {
      yield r'mean_proxy_f1';
      yield serializers.serialize(
        object.meanProxyF1,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.meanProxyPrecision != null) {
      yield r'mean_proxy_precision';
      yield serializers.serialize(
        object.meanProxyPrecision,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.meanProxySensitivity != null) {
      yield r'mean_proxy_sensitivity';
      yield serializers.serialize(
        object.meanProxySensitivity,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.pooledAmplitudePrecision != null) {
      yield r'pooled_amplitude_precision';
      yield serializers.serialize(
        object.pooledAmplitudePrecision,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.pooledAmplitudeSensitivity != null) {
      yield r'pooled_amplitude_sensitivity';
      yield serializers.serialize(
        object.pooledAmplitudeSensitivity,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.pooledProxyPrecision != null) {
      yield r'pooled_proxy_precision';
      yield serializers.serialize(
        object.pooledProxyPrecision,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.pooledProxySensitivity != null) {
      yield r'pooled_proxy_sensitivity';
      yield serializers.serialize(
        object.pooledProxySensitivity,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.proxyDensity != null) {
      yield r'proxy_density';
      yield serializers.serialize(
        object.proxyDensity,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.scoredChancePrecisionFloor != null) {
      yield r'scored_chance_precision_floor';
      yield serializers.serialize(
        object.scoredChancePrecisionFloor,
        specifiedType: const FullType.nullable(num),
      );
    }
    yield r'sessions_skipped_error';
    yield serializers.serialize(
      object.sessionsSkippedError,
      specifiedType: const FullType(int),
    );
    yield r'sessions_skipped_no_analysis';
    yield serializers.serialize(
      object.sessionsSkippedNoAnalysis,
      specifiedType: const FullType(int),
    );
    yield r'sessions_skipped_no_machine_re';
    yield serializers.serialize(
      object.sessionsSkippedNoMachineRe,
      specifiedType: const FullType(int),
    );
    yield r'sessions_skipped_no_valid_breaths';
    yield serializers.serialize(
      object.sessionsSkippedNoValidBreaths,
      specifiedType: const FullType(int),
    );
    yield r'sessions_with_machine_re';
    yield serializers.serialize(
      object.sessionsWithMachineRe,
      specifiedType: const FullType(int),
    );
    yield r'total_amplitude_reras';
    yield serializers.serialize(
      object.totalAmplitudeReras,
      specifiedType: const FullType(int),
    );
    yield r'total_machine_re';
    yield serializers.serialize(
      object.totalMachineRe,
      specifiedType: const FullType(int),
    );
    yield r'total_proxy_reras';
    yield serializers.serialize(
      object.totalProxyReras,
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
    ReraAggregateMetrics object, {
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
    required ReraAggregateMetricsBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'amplitude_density':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.amplitudeDensity = valueDes;
          break;
        case r'chance_precision_floor':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.chancePrecisionFloor = valueDes;
          break;
        case r'machine_re_density':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.machineReDensity = valueDes;
          break;
        case r'match_tolerance_seconds':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.matchToleranceSeconds = valueDes;
          break;
        case r'mean_amplitude_f1':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.meanAmplitudeF1 = valueDes;
          break;
        case r'mean_amplitude_precision':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.meanAmplitudePrecision = valueDes;
          break;
        case r'mean_amplitude_sensitivity':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.meanAmplitudeSensitivity = valueDes;
          break;
        case r'mean_proxy_f1':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.meanProxyF1 = valueDes;
          break;
        case r'mean_proxy_precision':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.meanProxyPrecision = valueDes;
          break;
        case r'mean_proxy_sensitivity':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.meanProxySensitivity = valueDes;
          break;
        case r'pooled_amplitude_precision':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.pooledAmplitudePrecision = valueDes;
          break;
        case r'pooled_amplitude_sensitivity':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.pooledAmplitudeSensitivity = valueDes;
          break;
        case r'pooled_proxy_precision':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.pooledProxyPrecision = valueDes;
          break;
        case r'pooled_proxy_sensitivity':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.pooledProxySensitivity = valueDes;
          break;
        case r'proxy_density':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.proxyDensity = valueDes;
          break;
        case r'scored_chance_precision_floor':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.scoredChancePrecisionFloor = valueDes;
          break;
        case r'sessions_skipped_error':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionsSkippedError = valueDes;
          break;
        case r'sessions_skipped_no_analysis':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionsSkippedNoAnalysis = valueDes;
          break;
        case r'sessions_skipped_no_machine_re':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionsSkippedNoMachineRe = valueDes;
          break;
        case r'sessions_skipped_no_valid_breaths':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionsSkippedNoValidBreaths = valueDes;
          break;
        case r'sessions_with_machine_re':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionsWithMachineRe = valueDes;
          break;
        case r'total_amplitude_reras':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.totalAmplitudeReras = valueDes;
          break;
        case r'total_machine_re':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.totalMachineRe = valueDes;
          break;
        case r'total_proxy_reras':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.totalProxyReras = valueDes;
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
  ReraAggregateMetrics deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = ReraAggregateMetricsBuilder();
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
