//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/apnea_event_type.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'apnea_event.g.dart';

/// Detected apnea event.  Attributes:     start_time: Event start timestamp (seconds)     end_time: Event end timestamp (seconds)     duration: Event duration (seconds)     event_type: OA (obstructive), CA (central), UA (unclassified), or MA (mixed)     flow_reduction: Percentage flow reduction (0-1)     confidence: Detection confidence (0-1)     classification_confidence: Confidence in OA vs CA vs MA classification (0-1)     baseline_flow: Baseline flow before event (L/min)     detection_method: Method used to detect event (amplitude, gap, near_zero_flow)
///
/// Properties:
/// * [baselineFlow] - [EXPERIMENTAL] Baseline flow before event (L/min)
/// * [classificationConfidence] - [EXPERIMENTAL] Confidence in OA/CA/MA classification (0-1)
/// * [confidence] - [EXPERIMENTAL] Detection confidence (0-1)
/// * [detectionMethod] - Detection method (amplitude, gap, near_zero_flow)
/// * [duration] - [EXPERIMENTAL] Event duration (seconds)
/// * [endTime] - Event end timestamp (seconds)
/// * [eventType] - [EXPERIMENTAL] Apnea type, classified from flow alone
/// * [flowReduction] - [EXPERIMENTAL] Flow reduction (0-1)
/// * [startTime] - Event start timestamp (seconds)
@BuiltValue()
abstract class ApneaEvent implements Built<ApneaEvent, ApneaEventBuilder> {
  /// [EXPERIMENTAL] Baseline flow before event (L/min)
  @BuiltValueField(wireName: r'baseline_flow')
  num get baselineFlow;

  /// [EXPERIMENTAL] Confidence in OA/CA/MA classification (0-1)
  @BuiltValueField(wireName: r'classification_confidence')
  num? get classificationConfidence;

  /// [EXPERIMENTAL] Detection confidence (0-1)
  @BuiltValueField(wireName: r'confidence')
  num get confidence;

  /// Detection method (amplitude, gap, near_zero_flow)
  @BuiltValueField(wireName: r'detection_method')
  String? get detectionMethod;

  /// [EXPERIMENTAL] Event duration (seconds)
  @BuiltValueField(wireName: r'duration')
  num get duration;

  /// Event end timestamp (seconds)
  @BuiltValueField(wireName: r'end_time')
  num get endTime;

  /// [EXPERIMENTAL] Apnea type, classified from flow alone
  @BuiltValueField(wireName: r'event_type')
  ApneaEventType get eventType;
  // enum eventTypeEnum {  OA,  CA,  MA,  UA,  };

  /// [EXPERIMENTAL] Flow reduction (0-1)
  @BuiltValueField(wireName: r'flow_reduction')
  num get flowReduction;

  /// Event start timestamp (seconds)
  @BuiltValueField(wireName: r'start_time')
  num get startTime;

  ApneaEvent._();

  factory ApneaEvent([void updates(ApneaEventBuilder b)]) = _$ApneaEvent;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(ApneaEventBuilder b) => b
    ..classificationConfidence = 0.5
    ..detectionMethod = 'amplitude';

  @BuiltValueSerializer(custom: true)
  static Serializer<ApneaEvent> get serializer => _$ApneaEventSerializer();
}

class _$ApneaEventSerializer implements PrimitiveSerializer<ApneaEvent> {
  @override
  final Iterable<Type> types = const [ApneaEvent, _$ApneaEvent];

  @override
  final String wireName = r'ApneaEvent';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    ApneaEvent object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'baseline_flow';
    yield serializers.serialize(
      object.baselineFlow,
      specifiedType: const FullType(num),
    );
    if (object.classificationConfidence != null) {
      yield r'classification_confidence';
      yield serializers.serialize(
        object.classificationConfidence,
        specifiedType: const FullType(num),
      );
    }
    yield r'confidence';
    yield serializers.serialize(
      object.confidence,
      specifiedType: const FullType(num),
    );
    if (object.detectionMethod != null) {
      yield r'detection_method';
      yield serializers.serialize(
        object.detectionMethod,
        specifiedType: const FullType(String),
      );
    }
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
    yield r'event_type';
    yield serializers.serialize(
      object.eventType,
      specifiedType: const FullType(ApneaEventType),
    );
    yield r'flow_reduction';
    yield serializers.serialize(
      object.flowReduction,
      specifiedType: const FullType(num),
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
    ApneaEvent object, {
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
    required ApneaEventBuilder result,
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
        case r'classification_confidence':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.classificationConfidence = valueDes;
          break;
        case r'confidence':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.confidence = valueDes;
          break;
        case r'detection_method':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.detectionMethod = valueDes;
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
        case r'event_type':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(ApneaEventType),
          ) as ApneaEventType;
          result.eventType = valueDes;
          break;
        case r'flow_reduction':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.flowReduction = valueDes;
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
  ApneaEvent deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = ApneaEventBuilder();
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
