//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/date.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'mask_log_create_request.g.dart';

/// POST body: all fields are optional — an entirely empty create is accepted.
///
/// Properties:
/// * [brand]
/// * [model]
/// * [notes]
/// * [size]
/// * [startDate]
/// * [style]
@BuiltValue()
abstract class MaskLogCreateRequest
    implements Built<MaskLogCreateRequest, MaskLogCreateRequestBuilder> {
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
  MaskLogCreateRequestStyleEnum? get style;
  // enum styleEnum {  pillows,  nasal,  full_face,  };

  MaskLogCreateRequest._();

  factory MaskLogCreateRequest([void updates(MaskLogCreateRequestBuilder b)]) =
      _$MaskLogCreateRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(MaskLogCreateRequestBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<MaskLogCreateRequest> get serializer =>
      _$MaskLogCreateRequestSerializer();
}

class _$MaskLogCreateRequestSerializer
    implements PrimitiveSerializer<MaskLogCreateRequest> {
  @override
  final Iterable<Type> types = const [
    MaskLogCreateRequest,
    _$MaskLogCreateRequest
  ];

  @override
  final String wireName = r'MaskLogCreateRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    MaskLogCreateRequest object, {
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
        specifiedType: const FullType.nullable(MaskLogCreateRequestStyleEnum),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    MaskLogCreateRequest object, {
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
    required MaskLogCreateRequestBuilder result,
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
                const FullType.nullable(MaskLogCreateRequestStyleEnum),
          ) as MaskLogCreateRequestStyleEnum?;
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
  MaskLogCreateRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = MaskLogCreateRequestBuilder();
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

class MaskLogCreateRequestStyleEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'pillows')
  static const MaskLogCreateRequestStyleEnum pillows =
      _$maskLogCreateRequestStyleEnum_pillows;
  @BuiltValueEnumConst(wireName: r'nasal')
  static const MaskLogCreateRequestStyleEnum nasal =
      _$maskLogCreateRequestStyleEnum_nasal;
  @BuiltValueEnumConst(wireName: r'full_face')
  static const MaskLogCreateRequestStyleEnum fullFace =
      _$maskLogCreateRequestStyleEnum_fullFace;

  static Serializer<MaskLogCreateRequestStyleEnum> get serializer =>
      _$maskLogCreateRequestStyleEnumSerializer;

  const MaskLogCreateRequestStyleEnum._(String name) : super(name);

  static BuiltSet<MaskLogCreateRequestStyleEnum> get values =>
      _$maskLogCreateRequestStyleEnumValues;
  static MaskLogCreateRequestStyleEnum valueOf(String name) =>
      _$maskLogCreateRequestStyleEnumValueOf(name);
}
