//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'aggregate_metrics.g.dart';

/// Aggregate validation metrics across multiple sessions.
///
/// Properties:
/// * [avgApneaF1] - [EXPERIMENTAL] Average apnea F1
/// * [avgApneaPrecision] - [EXPERIMENTAL] Average apnea precision
/// * [avgApneaSensitivity] - [EXPERIMENTAL] Average apnea sensitivity
/// * [avgHypopneaF1] - [EXPERIMENTAL] Average hypopnea F1
/// * [avgHypopneaPrecision] - [EXPERIMENTAL] Average hypopnea precision
/// * [avgHypopneaSensitivity] - [EXPERIMENTAL] Average hypopnea sensitivity
/// * [lowSensitivitySessions] - Session IDs with <60% sensitivity
/// * [totalMachineEvents] - Total machine events
/// * [totalProgrammaticEvents] - [EXPERIMENTAL] Total programmatic events
/// * [totalSessions] - Total sessions analyzed
@BuiltValue()
abstract class AggregateMetrics
    implements Built<AggregateMetrics, AggregateMetricsBuilder> {
  /// [EXPERIMENTAL] Average apnea F1
  @BuiltValueField(wireName: r'avg_apnea_f1')
  num get avgApneaF1;

  /// [EXPERIMENTAL] Average apnea precision
  @BuiltValueField(wireName: r'avg_apnea_precision')
  num get avgApneaPrecision;

  /// [EXPERIMENTAL] Average apnea sensitivity
  @BuiltValueField(wireName: r'avg_apnea_sensitivity')
  num get avgApneaSensitivity;

  /// [EXPERIMENTAL] Average hypopnea F1
  @BuiltValueField(wireName: r'avg_hypopnea_f1')
  num get avgHypopneaF1;

  /// [EXPERIMENTAL] Average hypopnea precision
  @BuiltValueField(wireName: r'avg_hypopnea_precision')
  num get avgHypopneaPrecision;

  /// [EXPERIMENTAL] Average hypopnea sensitivity
  @BuiltValueField(wireName: r'avg_hypopnea_sensitivity')
  num get avgHypopneaSensitivity;

  /// Session IDs with <60% sensitivity
  @BuiltValueField(wireName: r'low_sensitivity_sessions')
  BuiltList<int> get lowSensitivitySessions;

  /// Total machine events
  @BuiltValueField(wireName: r'total_machine_events')
  int get totalMachineEvents;

  /// [EXPERIMENTAL] Total programmatic events
  @BuiltValueField(wireName: r'total_programmatic_events')
  int get totalProgrammaticEvents;

  /// Total sessions analyzed
  @BuiltValueField(wireName: r'total_sessions')
  int get totalSessions;

  AggregateMetrics._();

  factory AggregateMetrics([void updates(AggregateMetricsBuilder b)]) =
      _$AggregateMetrics;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(AggregateMetricsBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<AggregateMetrics> get serializer =>
      _$AggregateMetricsSerializer();
}

class _$AggregateMetricsSerializer
    implements PrimitiveSerializer<AggregateMetrics> {
  @override
  final Iterable<Type> types = const [AggregateMetrics, _$AggregateMetrics];

  @override
  final String wireName = r'AggregateMetrics';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    AggregateMetrics object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'avg_apnea_f1';
    yield serializers.serialize(
      object.avgApneaF1,
      specifiedType: const FullType(num),
    );
    yield r'avg_apnea_precision';
    yield serializers.serialize(
      object.avgApneaPrecision,
      specifiedType: const FullType(num),
    );
    yield r'avg_apnea_sensitivity';
    yield serializers.serialize(
      object.avgApneaSensitivity,
      specifiedType: const FullType(num),
    );
    yield r'avg_hypopnea_f1';
    yield serializers.serialize(
      object.avgHypopneaF1,
      specifiedType: const FullType(num),
    );
    yield r'avg_hypopnea_precision';
    yield serializers.serialize(
      object.avgHypopneaPrecision,
      specifiedType: const FullType(num),
    );
    yield r'avg_hypopnea_sensitivity';
    yield serializers.serialize(
      object.avgHypopneaSensitivity,
      specifiedType: const FullType(num),
    );
    yield r'low_sensitivity_sessions';
    yield serializers.serialize(
      object.lowSensitivitySessions,
      specifiedType: const FullType(BuiltList, [FullType(int)]),
    );
    yield r'total_machine_events';
    yield serializers.serialize(
      object.totalMachineEvents,
      specifiedType: const FullType(int),
    );
    yield r'total_programmatic_events';
    yield serializers.serialize(
      object.totalProgrammaticEvents,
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
    AggregateMetrics object, {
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
    required AggregateMetricsBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'avg_apnea_f1':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.avgApneaF1 = valueDes;
          break;
        case r'avg_apnea_precision':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.avgApneaPrecision = valueDes;
          break;
        case r'avg_apnea_sensitivity':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.avgApneaSensitivity = valueDes;
          break;
        case r'avg_hypopnea_f1':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.avgHypopneaF1 = valueDes;
          break;
        case r'avg_hypopnea_precision':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.avgHypopneaPrecision = valueDes;
          break;
        case r'avg_hypopnea_sensitivity':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.avgHypopneaSensitivity = valueDes;
          break;
        case r'low_sensitivity_sessions':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(int)]),
          ) as BuiltList<int>;
          result.lowSensitivitySessions.replace(valueDes);
          break;
        case r'total_machine_events':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.totalMachineEvents = valueDes;
          break;
        case r'total_programmatic_events':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.totalProgrammaticEvents = valueDes;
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
  AggregateMetrics deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = AggregateMetricsBuilder();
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
