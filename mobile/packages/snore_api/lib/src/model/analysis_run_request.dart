//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'analysis_run_request.g.dart';

/// AnalysisRunRequest
///
/// Properties:
/// * [modes]
/// * [primaryMode]
/// * [storeResults]
@BuiltValue()
abstract class AnalysisRunRequest
    implements Built<AnalysisRunRequest, AnalysisRunRequestBuilder> {
  @BuiltValueField(wireName: r'modes')
  BuiltList<AnalysisRunRequestModesEnum>? get modes;
  // enum modesEnum {  aasm,  aasm_relaxed,  resmed,  };

  @BuiltValueField(wireName: r'primary_mode')
  String? get primaryMode;

  @BuiltValueField(wireName: r'store_results')
  bool? get storeResults;

  AnalysisRunRequest._();

  factory AnalysisRunRequest([void updates(AnalysisRunRequestBuilder b)]) =
      _$AnalysisRunRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(AnalysisRunRequestBuilder b) => b..storeResults = true;

  @BuiltValueSerializer(custom: true)
  static Serializer<AnalysisRunRequest> get serializer =>
      _$AnalysisRunRequestSerializer();
}

class _$AnalysisRunRequestSerializer
    implements PrimitiveSerializer<AnalysisRunRequest> {
  @override
  final Iterable<Type> types = const [AnalysisRunRequest, _$AnalysisRunRequest];

  @override
  final String wireName = r'AnalysisRunRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    AnalysisRunRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.modes != null) {
      yield r'modes';
      yield serializers.serialize(
        object.modes,
        specifiedType:
            const FullType(BuiltList, [FullType(AnalysisRunRequestModesEnum)]),
      );
    }
    if (object.primaryMode != null) {
      yield r'primary_mode';
      yield serializers.serialize(
        object.primaryMode,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.storeResults != null) {
      yield r'store_results';
      yield serializers.serialize(
        object.storeResults,
        specifiedType: const FullType(bool),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    AnalysisRunRequest object, {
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
    required AnalysisRunRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'modes':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(
                BuiltList, [FullType(AnalysisRunRequestModesEnum)]),
          ) as BuiltList<AnalysisRunRequestModesEnum>;
          result.modes.replace(valueDes);
          break;
        case r'primary_mode':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.primaryMode = valueDes;
          break;
        case r'store_results':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.storeResults = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  AnalysisRunRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = AnalysisRunRequestBuilder();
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

class AnalysisRunRequestModesEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'aasm')
  static const AnalysisRunRequestModesEnum aasm =
      _$analysisRunRequestModesEnum_aasm;
  @BuiltValueEnumConst(wireName: r'aasm_relaxed')
  static const AnalysisRunRequestModesEnum aasmRelaxed =
      _$analysisRunRequestModesEnum_aasmRelaxed;
  @BuiltValueEnumConst(wireName: r'resmed')
  static const AnalysisRunRequestModesEnum resmed =
      _$analysisRunRequestModesEnum_resmed;

  static Serializer<AnalysisRunRequestModesEnum> get serializer =>
      _$analysisRunRequestModesEnumSerializer;

  const AnalysisRunRequestModesEnum._(String name) : super(name);

  static BuiltSet<AnalysisRunRequestModesEnum> get values =>
      _$analysisRunRequestModesEnumValues;
  static AnalysisRunRequestModesEnum valueOf(String name) =>
      _$analysisRunRequestModesEnumValueOf(name);
}
