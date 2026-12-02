//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/flow_pattern.dart';
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'session_flow_analysis.g.dart';

/// Flow limitation analysis for an entire session.  Attributes:     total_breaths: Total number of breaths analyzed     class_distribution: Count of breaths in each class     flow_limitation_index: Overall FL index (0-1)     average_confidence: Mean confidence across all classifications     patterns: Individual breath classifications
///
/// Properties:
/// * [averageConfidence] - [EXPERIMENTAL] Mean confidence
/// * [classDistribution] - [EXPERIMENTAL] Breaths per class
/// * [flowLimitationIndex] - [EXPERIMENTAL] Overall FL index
/// * [patterns] - Individual breath classifications
/// * [totalBreaths] - [EXPERIMENTAL] Total breaths analyzed
@BuiltValue()
abstract class SessionFlowAnalysis
    implements Built<SessionFlowAnalysis, SessionFlowAnalysisBuilder> {
  /// [EXPERIMENTAL] Mean confidence
  @BuiltValueField(wireName: r'average_confidence')
  num get averageConfidence;

  /// [EXPERIMENTAL] Breaths per class
  @BuiltValueField(wireName: r'class_distribution')
  BuiltMap<String, int> get classDistribution;

  /// [EXPERIMENTAL] Overall FL index
  @BuiltValueField(wireName: r'flow_limitation_index')
  num get flowLimitationIndex;

  /// Individual breath classifications
  @BuiltValueField(wireName: r'patterns')
  BuiltList<FlowPattern> get patterns;

  /// [EXPERIMENTAL] Total breaths analyzed
  @BuiltValueField(wireName: r'total_breaths')
  int get totalBreaths;

  SessionFlowAnalysis._();

  factory SessionFlowAnalysis([void updates(SessionFlowAnalysisBuilder b)]) =
      _$SessionFlowAnalysis;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(SessionFlowAnalysisBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<SessionFlowAnalysis> get serializer =>
      _$SessionFlowAnalysisSerializer();
}

class _$SessionFlowAnalysisSerializer
    implements PrimitiveSerializer<SessionFlowAnalysis> {
  @override
  final Iterable<Type> types = const [
    SessionFlowAnalysis,
    _$SessionFlowAnalysis
  ];

  @override
  final String wireName = r'SessionFlowAnalysis';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    SessionFlowAnalysis object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'average_confidence';
    yield serializers.serialize(
      object.averageConfidence,
      specifiedType: const FullType(num),
    );
    yield r'class_distribution';
    yield serializers.serialize(
      object.classDistribution,
      specifiedType:
          const FullType(BuiltMap, [FullType(String), FullType(int)]),
    );
    yield r'flow_limitation_index';
    yield serializers.serialize(
      object.flowLimitationIndex,
      specifiedType: const FullType(num),
    );
    yield r'patterns';
    yield serializers.serialize(
      object.patterns,
      specifiedType: const FullType(BuiltList, [FullType(FlowPattern)]),
    );
    yield r'total_breaths';
    yield serializers.serialize(
      object.totalBreaths,
      specifiedType: const FullType(int),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    SessionFlowAnalysis object, {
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
    required SessionFlowAnalysisBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'average_confidence':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.averageConfidence = valueDes;
          break;
        case r'class_distribution':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType(BuiltMap, [FullType(String), FullType(int)]),
          ) as BuiltMap<String, int>;
          result.classDistribution.replace(valueDes);
          break;
        case r'flow_limitation_index':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.flowLimitationIndex = valueDes;
          break;
        case r'patterns':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(FlowPattern)]),
          ) as BuiltList<FlowPattern>;
          result.patterns.replace(valueDes);
          break;
        case r'total_breaths':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.totalBreaths = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  SessionFlowAnalysis deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = SessionFlowAnalysisBuilder();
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
