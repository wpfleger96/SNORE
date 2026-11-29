//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/date.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'batch_analysis_request.g.dart';

/// BatchAnalysisRequest
///
/// Properties:
/// * [fromDate]
/// * [modes]
/// * [only]
/// * [primaryMode]
/// * [storeResults]
/// * [toDate]
@BuiltValue()
abstract class BatchAnalysisRequest
    implements Built<BatchAnalysisRequest, BatchAnalysisRequestBuilder> {
  @BuiltValueField(wireName: r'from_date')
  Date? get fromDate;

  @BuiltValueField(wireName: r'modes')
  BuiltList<BatchAnalysisRequestModesEnum>? get modes;
  // enum modesEnum {  aasm,  aasm_relaxed,  resmed,  };

  @BuiltValueField(wireName: r'only')
  BatchAnalysisRequestOnlyEnum? get only;
  // enum onlyEnum {  missing,  stale,  };

  @BuiltValueField(wireName: r'primary_mode')
  String? get primaryMode;

  @BuiltValueField(wireName: r'store_results')
  bool? get storeResults;

  @BuiltValueField(wireName: r'to_date')
  Date? get toDate;

  BatchAnalysisRequest._();

  factory BatchAnalysisRequest([void updates(BatchAnalysisRequestBuilder b)]) =
      _$BatchAnalysisRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(BatchAnalysisRequestBuilder b) =>
      b..storeResults = true;

  @BuiltValueSerializer(custom: true)
  static Serializer<BatchAnalysisRequest> get serializer =>
      _$BatchAnalysisRequestSerializer();
}

class _$BatchAnalysisRequestSerializer
    implements PrimitiveSerializer<BatchAnalysisRequest> {
  @override
  final Iterable<Type> types = const [
    BatchAnalysisRequest,
    _$BatchAnalysisRequest
  ];

  @override
  final String wireName = r'BatchAnalysisRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    BatchAnalysisRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.fromDate != null) {
      yield r'from_date';
      yield serializers.serialize(
        object.fromDate,
        specifiedType: const FullType.nullable(Date),
      );
    }
    if (object.modes != null) {
      yield r'modes';
      yield serializers.serialize(
        object.modes,
        specifiedType: const FullType(
            BuiltList, [FullType(BatchAnalysisRequestModesEnum)]),
      );
    }
    if (object.only != null) {
      yield r'only';
      yield serializers.serialize(
        object.only,
        specifiedType: const FullType.nullable(BatchAnalysisRequestOnlyEnum),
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
    if (object.toDate != null) {
      yield r'to_date';
      yield serializers.serialize(
        object.toDate,
        specifiedType: const FullType.nullable(Date),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    BatchAnalysisRequest object, {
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
    required BatchAnalysisRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'from_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(Date),
          ) as Date?;
          if (valueDes == null) continue;
          result.fromDate = valueDes;
          break;
        case r'modes':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(
                BuiltList, [FullType(BatchAnalysisRequestModesEnum)]),
          ) as BuiltList<BatchAnalysisRequestModesEnum>;
          result.modes.replace(valueDes);
          break;
        case r'only':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType.nullable(BatchAnalysisRequestOnlyEnum),
          ) as BatchAnalysisRequestOnlyEnum?;
          if (valueDes == null) continue;
          result.only = valueDes;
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
        case r'to_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(Date),
          ) as Date?;
          if (valueDes == null) continue;
          result.toDate = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  BatchAnalysisRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = BatchAnalysisRequestBuilder();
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

class BatchAnalysisRequestModesEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'aasm')
  static const BatchAnalysisRequestModesEnum aasm =
      _$batchAnalysisRequestModesEnum_aasm;
  @BuiltValueEnumConst(wireName: r'aasm_relaxed')
  static const BatchAnalysisRequestModesEnum aasmRelaxed =
      _$batchAnalysisRequestModesEnum_aasmRelaxed;
  @BuiltValueEnumConst(wireName: r'resmed')
  static const BatchAnalysisRequestModesEnum resmed =
      _$batchAnalysisRequestModesEnum_resmed;

  static Serializer<BatchAnalysisRequestModesEnum> get serializer =>
      _$batchAnalysisRequestModesEnumSerializer;

  const BatchAnalysisRequestModesEnum._(String name) : super(name);

  static BuiltSet<BatchAnalysisRequestModesEnum> get values =>
      _$batchAnalysisRequestModesEnumValues;
  static BatchAnalysisRequestModesEnum valueOf(String name) =>
      _$batchAnalysisRequestModesEnumValueOf(name);
}

class BatchAnalysisRequestOnlyEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'missing')
  static const BatchAnalysisRequestOnlyEnum missing =
      _$batchAnalysisRequestOnlyEnum_missing;
  @BuiltValueEnumConst(wireName: r'stale')
  static const BatchAnalysisRequestOnlyEnum stale =
      _$batchAnalysisRequestOnlyEnum_stale;

  static Serializer<BatchAnalysisRequestOnlyEnum> get serializer =>
      _$batchAnalysisRequestOnlyEnumSerializer;

  const BatchAnalysisRequestOnlyEnum._(String name) : super(name);

  static BuiltSet<BatchAnalysisRequestOnlyEnum> get values =>
      _$batchAnalysisRequestOnlyEnumValues;
  static BatchAnalysisRequestOnlyEnum valueOf(String name) =>
      _$batchAnalysisRequestOnlyEnumValueOf(name);
}
