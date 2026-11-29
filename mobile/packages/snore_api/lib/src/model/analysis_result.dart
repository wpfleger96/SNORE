//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/analysis_event.dart';
import 'package:snore_api/src/model/mode_result.dart';
import 'package:snore_api/src/model/session_flow_analysis.dart';
import 'package:built_value/json_object.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'analysis_result.g.dart';

/// Results from session analysis.
///
/// Properties:
/// * [csrDetection]
/// * [csrEpisodes]
/// * [flowAnalysis]
/// * [machineAhi]
/// * [machineEvents] - Machine-flagged events
/// * [machineRdi]
/// * [modeResults] - Results by detection mode
/// * [periodicBreathing]
/// * [periodicBreathingEpisodes]
/// * [pulseChangeCount]
/// * [pulseChangeIndex]
/// * [sessionDurationHours] - Flow-waveform coverage (hours)
/// * [sessionId] - Database session ID
/// * [timestampEnd] - Offset of the last flow sample from session start (seconds)
/// * [timestampStart] - Offset of the first flow sample from session start (seconds)
/// * [totalBreaths] - [EXPERIMENTAL] Total breaths segmented
@BuiltValue()
abstract class AnalysisResult
    implements Built<AnalysisResult, AnalysisResultBuilder> {
  @BuiltValueField(wireName: r'csr_detection')
  JsonObject? get csrDetection;

  @BuiltValueField(wireName: r'csr_episodes')
  BuiltList<JsonObject?>? get csrEpisodes;

  @BuiltValueField(wireName: r'flow_analysis')
  SessionFlowAnalysis? get flowAnalysis;

  @BuiltValueField(wireName: r'machine_ahi')
  num? get machineAhi;

  /// Machine-flagged events
  @BuiltValueField(wireName: r'machine_events')
  BuiltList<AnalysisEvent> get machineEvents;

  @BuiltValueField(wireName: r'machine_rdi')
  num? get machineRdi;

  /// Results by detection mode
  @BuiltValueField(wireName: r'mode_results')
  BuiltMap<String, ModeResult> get modeResults;

  @BuiltValueField(wireName: r'periodic_breathing')
  JsonObject? get periodicBreathing;

  @BuiltValueField(wireName: r'periodic_breathing_episodes')
  BuiltList<JsonObject>? get periodicBreathingEpisodes;

  @BuiltValueField(wireName: r'pulse_change_count')
  int? get pulseChangeCount;

  @BuiltValueField(wireName: r'pulse_change_index')
  num? get pulseChangeIndex;

  /// Flow-waveform coverage (hours)
  @BuiltValueField(wireName: r'session_duration_hours')
  num get sessionDurationHours;

  /// Database session ID
  @BuiltValueField(wireName: r'session_id')
  int get sessionId;

  /// Offset of the last flow sample from session start (seconds)
  @BuiltValueField(wireName: r'timestamp_end')
  num? get timestampEnd;

  /// Offset of the first flow sample from session start (seconds)
  @BuiltValueField(wireName: r'timestamp_start')
  num? get timestampStart;

  /// [EXPERIMENTAL] Total breaths segmented
  @BuiltValueField(wireName: r'total_breaths')
  int get totalBreaths;

  AnalysisResult._();

  factory AnalysisResult([void updates(AnalysisResultBuilder b)]) =
      _$AnalysisResult;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(AnalysisResultBuilder b) => b
    ..timestampEnd = 0.0
    ..timestampStart = 0.0;

  @BuiltValueSerializer(custom: true)
  static Serializer<AnalysisResult> get serializer =>
      _$AnalysisResultSerializer();
}

class _$AnalysisResultSerializer
    implements PrimitiveSerializer<AnalysisResult> {
  @override
  final Iterable<Type> types = const [AnalysisResult, _$AnalysisResult];

  @override
  final String wireName = r'AnalysisResult';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    AnalysisResult object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.csrDetection != null) {
      yield r'csr_detection';
      yield serializers.serialize(
        object.csrDetection,
        specifiedType: const FullType.nullable(JsonObject),
      );
    }
    if (object.csrEpisodes != null) {
      yield r'csr_episodes';
      yield serializers.serialize(
        object.csrEpisodes,
        specifiedType:
            const FullType.nullable(BuiltList, [FullType.nullable(JsonObject)]),
      );
    }
    if (object.flowAnalysis != null) {
      yield r'flow_analysis';
      yield serializers.serialize(
        object.flowAnalysis,
        specifiedType: const FullType.nullable(SessionFlowAnalysis),
      );
    }
    if (object.machineAhi != null) {
      yield r'machine_ahi';
      yield serializers.serialize(
        object.machineAhi,
        specifiedType: const FullType.nullable(num),
      );
    }
    yield r'machine_events';
    yield serializers.serialize(
      object.machineEvents,
      specifiedType: const FullType(BuiltList, [FullType(AnalysisEvent)]),
    );
    if (object.machineRdi != null) {
      yield r'machine_rdi';
      yield serializers.serialize(
        object.machineRdi,
        specifiedType: const FullType.nullable(num),
      );
    }
    yield r'mode_results';
    yield serializers.serialize(
      object.modeResults,
      specifiedType:
          const FullType(BuiltMap, [FullType(String), FullType(ModeResult)]),
    );
    if (object.periodicBreathing != null) {
      yield r'periodic_breathing';
      yield serializers.serialize(
        object.periodicBreathing,
        specifiedType: const FullType.nullable(JsonObject),
      );
    }
    if (object.periodicBreathingEpisodes != null) {
      yield r'periodic_breathing_episodes';
      yield serializers.serialize(
        object.periodicBreathingEpisodes,
        specifiedType:
            const FullType.nullable(BuiltList, [FullType(JsonObject)]),
      );
    }
    if (object.pulseChangeCount != null) {
      yield r'pulse_change_count';
      yield serializers.serialize(
        object.pulseChangeCount,
        specifiedType: const FullType.nullable(int),
      );
    }
    if (object.pulseChangeIndex != null) {
      yield r'pulse_change_index';
      yield serializers.serialize(
        object.pulseChangeIndex,
        specifiedType: const FullType.nullable(num),
      );
    }
    yield r'session_duration_hours';
    yield serializers.serialize(
      object.sessionDurationHours,
      specifiedType: const FullType(num),
    );
    yield r'session_id';
    yield serializers.serialize(
      object.sessionId,
      specifiedType: const FullType(int),
    );
    if (object.timestampEnd != null) {
      yield r'timestamp_end';
      yield serializers.serialize(
        object.timestampEnd,
        specifiedType: const FullType(num),
      );
    }
    if (object.timestampStart != null) {
      yield r'timestamp_start';
      yield serializers.serialize(
        object.timestampStart,
        specifiedType: const FullType(num),
      );
    }
    yield r'total_breaths';
    yield serializers.serialize(
      object.totalBreaths,
      specifiedType: const FullType(int),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    AnalysisResult object, {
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
    required AnalysisResultBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'csr_detection':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(JsonObject),
          ) as JsonObject?;
          if (valueDes == null) continue;
          result.csrDetection = valueDes;
          break;
        case r'csr_episodes':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(
                BuiltList, [FullType.nullable(JsonObject)]),
          ) as BuiltList<JsonObject?>?;
          if (valueDes == null) continue;
          result.csrEpisodes.replace(valueDes);
          break;
        case r'flow_analysis':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(SessionFlowAnalysis),
          ) as SessionFlowAnalysis?;
          if (valueDes == null) continue;
          result.flowAnalysis.replace(valueDes);
          break;
        case r'machine_ahi':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.machineAhi = valueDes;
          break;
        case r'machine_events':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(AnalysisEvent)]),
          ) as BuiltList<AnalysisEvent>;
          result.machineEvents.replace(valueDes);
          break;
        case r'machine_rdi':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.machineRdi = valueDes;
          break;
        case r'mode_results':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(
                BuiltMap, [FullType(String), FullType(ModeResult)]),
          ) as BuiltMap<String, ModeResult>;
          result.modeResults.replace(valueDes);
          break;
        case r'periodic_breathing':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(JsonObject),
          ) as JsonObject?;
          if (valueDes == null) continue;
          result.periodicBreathing = valueDes;
          break;
        case r'periodic_breathing_episodes':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType.nullable(BuiltList, [FullType(JsonObject)]),
          ) as BuiltList<JsonObject>?;
          if (valueDes == null) continue;
          result.periodicBreathingEpisodes.replace(valueDes);
          break;
        case r'pulse_change_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.pulseChangeCount = valueDes;
          break;
        case r'pulse_change_index':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.pulseChangeIndex = valueDes;
          break;
        case r'session_duration_hours':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.sessionDurationHours = valueDes;
          break;
        case r'session_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionId = valueDes;
          break;
        case r'timestamp_end':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.timestampEnd = valueDes;
          break;
        case r'timestamp_start':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.timestampStart = valueDes;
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
  AnalysisResult deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = AnalysisResultBuilder();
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
