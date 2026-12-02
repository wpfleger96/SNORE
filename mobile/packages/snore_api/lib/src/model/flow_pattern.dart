//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/flow_severity.dart';
import 'package:built_value/json_object.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'flow_pattern.g.dart';

/// Classification result for a single breath.  Attributes:     breath_number: Sequential breath number     flow_class: Class number (1-7)     class_name: Human-readable class name     confidence: Confidence score (0-1)     matched_features: Features that supported this classification     severity: Clinical severity level
///
/// Properties:
/// * [breathNumber] - Sequential breath number
/// * [className] - Human-readable class name
/// * [confidence] - [EXPERIMENTAL] Classification confidence
/// * [flowClass] - [EXPERIMENTAL] Flow limitation class (1-7)
/// * [matchedFeatures] - [EXPERIMENTAL] Supporting features
/// * [severity] - [EXPERIMENTAL] Clinical severity level
@BuiltValue()
abstract class FlowPattern implements Built<FlowPattern, FlowPatternBuilder> {
  /// Sequential breath number
  @BuiltValueField(wireName: r'breath_number')
  int get breathNumber;

  /// Human-readable class name
  @BuiltValueField(wireName: r'class_name')
  String get className;

  /// [EXPERIMENTAL] Classification confidence
  @BuiltValueField(wireName: r'confidence')
  num get confidence;

  /// [EXPERIMENTAL] Flow limitation class (1-7)
  @BuiltValueField(wireName: r'flow_class')
  int get flowClass;

  /// [EXPERIMENTAL] Supporting features
  @BuiltValueField(wireName: r'matched_features')
  JsonObject get matchedFeatures;

  /// [EXPERIMENTAL] Clinical severity level
  @BuiltValueField(wireName: r'severity')
  FlowSeverity get severity;
  // enum severityEnum {  normal,  mild,  mild-moderate,  moderate,  moderate-severe,  severe,  };

  FlowPattern._();

  factory FlowPattern([void updates(FlowPatternBuilder b)]) = _$FlowPattern;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(FlowPatternBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<FlowPattern> get serializer => _$FlowPatternSerializer();
}

class _$FlowPatternSerializer implements PrimitiveSerializer<FlowPattern> {
  @override
  final Iterable<Type> types = const [FlowPattern, _$FlowPattern];

  @override
  final String wireName = r'FlowPattern';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    FlowPattern object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'breath_number';
    yield serializers.serialize(
      object.breathNumber,
      specifiedType: const FullType(int),
    );
    yield r'class_name';
    yield serializers.serialize(
      object.className,
      specifiedType: const FullType(String),
    );
    yield r'confidence';
    yield serializers.serialize(
      object.confidence,
      specifiedType: const FullType(num),
    );
    yield r'flow_class';
    yield serializers.serialize(
      object.flowClass,
      specifiedType: const FullType(int),
    );
    yield r'matched_features';
    yield serializers.serialize(
      object.matchedFeatures,
      specifiedType: const FullType(JsonObject),
    );
    yield r'severity';
    yield serializers.serialize(
      object.severity,
      specifiedType: const FullType(FlowSeverity),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    FlowPattern object, {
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
    required FlowPatternBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'breath_number':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.breathNumber = valueDes;
          break;
        case r'class_name':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.className = valueDes;
          break;
        case r'confidence':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.confidence = valueDes;
          break;
        case r'flow_class':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.flowClass = valueDes;
          break;
        case r'matched_features':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(JsonObject),
          ) as JsonObject;
          result.matchedFeatures = valueDes;
          break;
        case r'severity':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(FlowSeverity),
          ) as FlowSeverity;
          result.severity = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  FlowPattern deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = FlowPatternBuilder();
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
