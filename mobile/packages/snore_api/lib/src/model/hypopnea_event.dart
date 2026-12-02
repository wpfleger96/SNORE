//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'hypopnea_event.g.dart';

/// Detected hypopnea event.  Attributes:     start_time: Event start timestamp (seconds)     end_time: Event end timestamp (seconds)     duration: Event duration (seconds)     flow_reduction: Percentage flow reduction (0-1)     confidence: Detection confidence (0-1)     baseline_flow: Baseline flow before event (L/min)     has_arousal: Whether arousal was detected (if available)     has_desaturation: Whether SpO2 desaturation occurred (if available)
///
/// Properties:
/// * [baselineFlow] - [EXPERIMENTAL] Baseline flow before event (L/min)
/// * [confidence] - [EXPERIMENTAL] Detection confidence (0-1)
/// * [duration] - [EXPERIMENTAL] Event duration (seconds)
/// * [endTime] - Event end timestamp (seconds)
/// * [flowReduction] - [EXPERIMENTAL] Flow reduction (0-1)
/// * [hasArousal]
/// * [hasDesaturation]
/// * [startTime] - Event start timestamp (seconds)
@BuiltValue()
abstract class HypopneaEvent
    implements Built<HypopneaEvent, HypopneaEventBuilder> {
  /// [EXPERIMENTAL] Baseline flow before event (L/min)
  @BuiltValueField(wireName: r'baseline_flow')
  num get baselineFlow;

  /// [EXPERIMENTAL] Detection confidence (0-1)
  @BuiltValueField(wireName: r'confidence')
  num get confidence;

  /// [EXPERIMENTAL] Event duration (seconds)
  @BuiltValueField(wireName: r'duration')
  num get duration;

  /// Event end timestamp (seconds)
  @BuiltValueField(wireName: r'end_time')
  num get endTime;

  /// [EXPERIMENTAL] Flow reduction (0-1)
  @BuiltValueField(wireName: r'flow_reduction')
  num get flowReduction;

  @BuiltValueField(wireName: r'has_arousal')
  bool? get hasArousal;

  @BuiltValueField(wireName: r'has_desaturation')
  bool? get hasDesaturation;

  /// Event start timestamp (seconds)
  @BuiltValueField(wireName: r'start_time')
  num get startTime;

  HypopneaEvent._();

  factory HypopneaEvent([void updates(HypopneaEventBuilder b)]) =
      _$HypopneaEvent;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(HypopneaEventBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<HypopneaEvent> get serializer =>
      _$HypopneaEventSerializer();
}

class _$HypopneaEventSerializer implements PrimitiveSerializer<HypopneaEvent> {
  @override
  final Iterable<Type> types = const [HypopneaEvent, _$HypopneaEvent];

  @override
  final String wireName = r'HypopneaEvent';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    HypopneaEvent object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'baseline_flow';
    yield serializers.serialize(
      object.baselineFlow,
      specifiedType: const FullType(num),
    );
    yield r'confidence';
    yield serializers.serialize(
      object.confidence,
      specifiedType: const FullType(num),
    );
    yield r'duration';
    yield serializers.serialize(
      object.duration,
      specifiedType: const FullType(num),
    );
    yield r'end_time';
    yield serializers.serialize(
      object.endTime,
      specifiedType: const FullType(num),
    );
    yield r'flow_reduction';
    yield serializers.serialize(
      object.flowReduction,
      specifiedType: const FullType(num),
    );
    if (object.hasArousal != null) {
      yield r'has_arousal';
      yield serializers.serialize(
        object.hasArousal,
        specifiedType: const FullType.nullable(bool),
      );
    }
    if (object.hasDesaturation != null) {
      yield r'has_desaturation';
      yield serializers.serialize(
        object.hasDesaturation,
        specifiedType: const FullType.nullable(bool),
      );
    }
    yield r'start_time';
    yield serializers.serialize(
      object.startTime,
      specifiedType: const FullType(num),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    HypopneaEvent object, {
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
    required HypopneaEventBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'baseline_flow':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.baselineFlow = valueDes;
          break;
        case r'confidence':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.confidence = valueDes;
          break;
        case r'duration':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.duration = valueDes;
          break;
        case r'end_time':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.endTime = valueDes;
          break;
        case r'flow_reduction':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.flowReduction = valueDes;
          break;
        case r'has_arousal':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(bool),
          ) as bool?;
          if (valueDes == null) continue;
          result.hasArousal = valueDes;
          break;
        case r'has_desaturation':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(bool),
          ) as bool?;
          if (valueDes == null) continue;
          result.hasDesaturation = valueDes;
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
  HypopneaEvent deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = HypopneaEventBuilder();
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
