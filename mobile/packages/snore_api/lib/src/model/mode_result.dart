//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/rera_event.dart';
import 'package:snore_api/src/model/apnea_event.dart';
import 'package:snore_api/src/model/hypopnea_event.dart';
import 'package:built_collection/built_collection.dart';
import 'package:built_value/json_object.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'mode_result.g.dart';

/// Result from a single detection mode.
///
/// Properties:
/// * [ahi] - [EXPERIMENTAL] Apnea-Hypopnea Index from programmatic detection
/// * [apneaCount] - [EXPERIMENTAL] Detected apnea count
/// * [apneas] - Detected apnea events
/// * [hypopneaCount] - [EXPERIMENTAL] Detected hypopnea count
/// * [hypopneas] - Detected hypopnea events
/// * [metadata] - Mode-specific debug info
/// * [modeName] - Mode name
/// * [rdi] - [EXPERIMENTAL] Respiratory Disturbance Index (AHI + RERAs/hour). RERAs here come from the analysis-time amplitude-crescendo detector (detector.py::_detect_reras). This is a DIFFERENT RERA definition from the nightly rdi in NightlyAnalysisSummary, which uses the query-time FL-run proxy over stored breath rows; the two indices disagree by construction.
/// * [reraCount] - [EXPERIMENTAL] Detected RERA count
/// * [reras] - Detected RERA events
@BuiltValue()
abstract class ModeResult implements Built<ModeResult, ModeResultBuilder> {
  /// [EXPERIMENTAL] Apnea-Hypopnea Index from programmatic detection
  @BuiltValueField(wireName: r'ahi')
  num get ahi;

  /// [EXPERIMENTAL] Detected apnea count
  @BuiltValueField(wireName: r'apnea_count')
  int get apneaCount;

  /// Detected apnea events
  @BuiltValueField(wireName: r'apneas')
  BuiltList<ApneaEvent> get apneas;

  /// [EXPERIMENTAL] Detected hypopnea count
  @BuiltValueField(wireName: r'hypopnea_count')
  int get hypopneaCount;

  /// Detected hypopnea events
  @BuiltValueField(wireName: r'hypopneas')
  BuiltList<HypopneaEvent> get hypopneas;

  /// Mode-specific debug info
  @BuiltValueField(wireName: r'metadata')
  JsonObject? get metadata;

  /// Mode name
  @BuiltValueField(wireName: r'mode_name')
  String get modeName;

  /// [EXPERIMENTAL] Respiratory Disturbance Index (AHI + RERAs/hour). RERAs here come from the analysis-time amplitude-crescendo detector (detector.py::_detect_reras). This is a DIFFERENT RERA definition from the nightly rdi in NightlyAnalysisSummary, which uses the query-time FL-run proxy over stored breath rows; the two indices disagree by construction.
  @BuiltValueField(wireName: r'rdi')
  num get rdi;

  /// [EXPERIMENTAL] Detected RERA count
  @BuiltValueField(wireName: r'rera_count')
  int get reraCount;

  /// Detected RERA events
  @BuiltValueField(wireName: r'reras')
  BuiltList<RERAEvent>? get reras;

  ModeResult._();

  factory ModeResult([void updates(ModeResultBuilder b)]) = _$ModeResult;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(ModeResultBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<ModeResult> get serializer => _$ModeResultSerializer();
}

class _$ModeResultSerializer implements PrimitiveSerializer<ModeResult> {
  @override
  final Iterable<Type> types = const [ModeResult, _$ModeResult];

  @override
  final String wireName = r'ModeResult';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    ModeResult object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'ahi';
    yield serializers.serialize(
      object.ahi,
      specifiedType: const FullType(num),
    );
    yield r'apnea_count';
    yield serializers.serialize(
      object.apneaCount,
      specifiedType: const FullType(int),
    );
    yield r'apneas';
    yield serializers.serialize(
      object.apneas,
      specifiedType: const FullType(BuiltList, [FullType(ApneaEvent)]),
    );
    yield r'hypopnea_count';
    yield serializers.serialize(
      object.hypopneaCount,
      specifiedType: const FullType(int),
    );
    yield r'hypopneas';
    yield serializers.serialize(
      object.hypopneas,
      specifiedType: const FullType(BuiltList, [FullType(HypopneaEvent)]),
    );
    if (object.metadata != null) {
      yield r'metadata';
      yield serializers.serialize(
        object.metadata,
        specifiedType: const FullType(JsonObject),
      );
    }
    yield r'mode_name';
    yield serializers.serialize(
      object.modeName,
      specifiedType: const FullType(String),
    );
    yield r'rdi';
    yield serializers.serialize(
      object.rdi,
      specifiedType: const FullType(num),
    );
    yield r'rera_count';
    yield serializers.serialize(
      object.reraCount,
      specifiedType: const FullType(int),
    );
    if (object.reras != null) {
      yield r'reras';
      yield serializers.serialize(
        object.reras,
        specifiedType: const FullType(BuiltList, [FullType(RERAEvent)]),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    ModeResult object, {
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
    required ModeResultBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'ahi':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.ahi = valueDes;
          break;
        case r'apnea_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.apneaCount = valueDes;
          break;
        case r'apneas':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(ApneaEvent)]),
          ) as BuiltList<ApneaEvent>;
          result.apneas.replace(valueDes);
          break;
        case r'hypopnea_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.hypopneaCount = valueDes;
          break;
        case r'hypopneas':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(HypopneaEvent)]),
          ) as BuiltList<HypopneaEvent>;
          result.hypopneas.replace(valueDes);
          break;
        case r'metadata':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(JsonObject),
          ) as JsonObject;
          result.metadata = valueDes;
          break;
        case r'mode_name':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.modeName = valueDes;
          break;
        case r'rdi':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.rdi = valueDes;
          break;
        case r'rera_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.reraCount = valueDes;
          break;
        case r'reras':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(RERAEvent)]),
          ) as BuiltList<RERAEvent>;
          result.reras.replace(valueDes);
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  ModeResult deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = ModeResultBuilder();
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
