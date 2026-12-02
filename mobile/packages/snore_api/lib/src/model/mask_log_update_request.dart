//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/date.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'mask_log_update_request.g.dart';

/// PATCH body: omitted fields are unchanged; explicit null clears any field.
///
/// Properties:
/// * [brand]
/// * [model]
/// * [notes]
/// * [size]
/// * [startDate]
/// * [style]
@BuiltValue()
abstract class MaskLogUpdateRequest
    implements Built<MaskLogUpdateRequest, MaskLogUpdateRequestBuilder> {
  @BuiltValueField(wireName: r'brand')
  String? get brand;

  @BuiltValueField(wireName: r'model')
  String? get model;

  @BuiltValueField(wireName: r'notes')
  String? get notes;

  @BuiltValueField(wireName: r'size')
  String? get size;

  @BuiltValueField(wireName: r'start_date')
  Date? get startDate;

  @BuiltValueField(wireName: r'style')
  MaskLogUpdateRequestStyleEnum? get style;
  // enum styleEnum {  pillows,  nasal,  full_face,  };

  MaskLogUpdateRequest._();

  factory MaskLogUpdateRequest([void updates(MaskLogUpdateRequestBuilder b)]) =
      _$MaskLogUpdateRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(MaskLogUpdateRequestBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<MaskLogUpdateRequest> get serializer =>
      _$MaskLogUpdateRequestSerializer();
}

class _$MaskLogUpdateRequestSerializer
    implements PrimitiveSerializer<MaskLogUpdateRequest> {
  @override
  final Iterable<Type> types = const [
    MaskLogUpdateRequest,
    _$MaskLogUpdateRequest
  ];

  @override
  final String wireName = r'MaskLogUpdateRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    MaskLogUpdateRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.brand != null) {
      yield r'brand';
      yield serializers.serialize(
        object.brand,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.model != null) {
      yield r'model';
      yield serializers.serialize(
        object.model,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.notes != null) {
      yield r'notes';
      yield serializers.serialize(
        object.notes,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.size != null) {
      yield r'size';
      yield serializers.serialize(
        object.size,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.startDate != null) {
      yield r'start_date';
      yield serializers.serialize(
        object.startDate,
        specifiedType: const FullType.nullable(Date),
      );
    }
    if (object.style != null) {
      yield r'style';
      yield serializers.serialize(
        object.style,
        specifiedType: const FullType.nullable(MaskLogUpdateRequestStyleEnum),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    MaskLogUpdateRequest object, {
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
    required MaskLogUpdateRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'brand':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.brand = valueDes;
          break;
        case r'model':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.model = valueDes;
          break;
        case r'notes':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.notes = valueDes;
          break;
        case r'size':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.size = valueDes;
          break;
        case r'start_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(Date),
          ) as Date?;
          if (valueDes == null) continue;
          result.startDate = valueDes;
          break;
        case r'style':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType.nullable(MaskLogUpdateRequestStyleEnum),
          ) as MaskLogUpdateRequestStyleEnum?;
          if (valueDes == null) continue;
          result.style = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  MaskLogUpdateRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = MaskLogUpdateRequestBuilder();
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

class MaskLogUpdateRequestStyleEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'pillows')
  static const MaskLogUpdateRequestStyleEnum pillows =
      _$maskLogUpdateRequestStyleEnum_pillows;
  @BuiltValueEnumConst(wireName: r'nasal')
  static const MaskLogUpdateRequestStyleEnum nasal =
      _$maskLogUpdateRequestStyleEnum_nasal;
  @BuiltValueEnumConst(wireName: r'full_face')
  static const MaskLogUpdateRequestStyleEnum fullFace =
      _$maskLogUpdateRequestStyleEnum_fullFace;

  static Serializer<MaskLogUpdateRequestStyleEnum> get serializer =>
      _$maskLogUpdateRequestStyleEnumSerializer;

  const MaskLogUpdateRequestStyleEnum._(String name) : super(name);

  static BuiltSet<MaskLogUpdateRequestStyleEnum> get values =>
      _$maskLogUpdateRequestStyleEnumValues;
  static MaskLogUpdateRequestStyleEnum valueOf(String name) =>
      _$maskLogUpdateRequestStyleEnumValueOf(name);
}
