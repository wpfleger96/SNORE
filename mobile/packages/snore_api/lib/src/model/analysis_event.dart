//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'analysis_event.g.dart';

/// Respiratory event structure for analysis processing.  Note: This is distinct from models.unified.RespiratoryEvent which is the canonical storage format. AnalysisEvent uses float timestamps for performance and includes analysis-specific metadata (source, confidence).
///
/// Properties:
/// * [baselineFlow]
/// * [confidence]
/// * [duration] - Event duration (seconds), 0 when the device recorded none; experimental for programmatic events
/// * [eventType] - Event type
/// * [flowReduction]
/// * [hasDesaturation]
/// * [source_] - Event source (machine/programmatic)
/// * [startTime] - Session offset (seconds from session start)
@BuiltValue()
abstract class AnalysisEvent
    implements Built<AnalysisEvent, AnalysisEventBuilder> {
  @BuiltValueField(wireName: r'baseline_flow')
  num? get baselineFlow;

  @BuiltValueField(wireName: r'confidence')
  num? get confidence;

  /// Event duration (seconds), 0 when the device recorded none; experimental for programmatic events
  @BuiltValueField(wireName: r'duration')
  num get duration;

  /// Event type
  @BuiltValueField(wireName: r'event_type')
  String get eventType;

  @BuiltValueField(wireName: r'flow_reduction')
  num? get flowReduction;

  @BuiltValueField(wireName: r'has_desaturation')
  bool? get hasDesaturation;

  /// Event source (machine/programmatic)
  @BuiltValueField(wireName: r'source')
  String get source_;

  /// Session offset (seconds from session start)
  @BuiltValueField(wireName: r'start_time')
  num get startTime;

  AnalysisEvent._();

  factory AnalysisEvent([void updates(AnalysisEventBuilder b)]) =
      _$AnalysisEvent;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(AnalysisEventBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<AnalysisEvent> get serializer =>
      _$AnalysisEventSerializer();
}

class _$AnalysisEventSerializer implements PrimitiveSerializer<AnalysisEvent> {
  @override
  final Iterable<Type> types = const [AnalysisEvent, _$AnalysisEvent];

  @override
  final String wireName = r'AnalysisEvent';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    AnalysisEvent object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.baselineFlow != null) {
      yield r'baseline_flow';
      yield serializers.serialize(
        object.baselineFlow,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.confidence != null) {
      yield r'confidence';
      yield serializers.serialize(
        object.confidence,
        specifiedType: const FullType.nullable(num),
      );
    }
    yield r'duration';
    yield serializers.serialize(
      object.duration,
      specifiedType: const FullType(num),
    );
    yield r'event_type';
    yield serializers.serialize(
      object.eventType,
      specifiedType: const FullType(String),
    );
    if (object.flowReduction != null) {
      yield r'flow_reduction';
      yield serializers.serialize(
        object.flowReduction,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.hasDesaturation != null) {
      yield r'has_desaturation';
      yield serializers.serialize(
        object.hasDesaturation,
        specifiedType: const FullType.nullable(bool),
      );
    }
    yield r'source';
    yield serializers.serialize(
      object.source_,
      specifiedType: const FullType(String),
    );
    yield r'start_time';
    yield serializers.serialize(
      object.startTime,
      specifiedType: const FullType(num),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    AnalysisEvent object, {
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
    required AnalysisEventBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'baseline_flow':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.baselineFlow = valueDes;
          break;
        case r'confidence':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.confidence = valueDes;
          break;
        case r'duration':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.duration = valueDes;
          break;
        case r'event_type':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.eventType = valueDes;
          break;
        case r'flow_reduction':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.flowReduction = valueDes;
          break;
        case r'has_desaturation':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(bool),
          ) as bool?;
          if (valueDes == null) continue;
          result.hasDesaturation = valueDes;
          break;
        case r'source':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.source_ = valueDes;
          break;
        case r'start_time':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.startTime = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  AnalysisEvent deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = AnalysisEventBuilder();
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
