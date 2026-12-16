//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'rename_profile_request.g.dart';

/// RenameProfileRequest
///
/// Properties:
/// * [default_]
/// * [heightCm]
/// * [name]
/// * [timezone]
@BuiltValue()
abstract class RenameProfileRequest
    implements Built<RenameProfileRequest, RenameProfileRequestBuilder> {
  @BuiltValueField(wireName: r'default')
  bool? get default_;

  @BuiltValueField(wireName: r'height_cm')
  num? get heightCm;

  @BuiltValueField(wireName: r'name')
  String? get name;

  @BuiltValueField(wireName: r'timezone')
  String? get timezone;

  RenameProfileRequest._();

  factory RenameProfileRequest([void updates(RenameProfileRequestBuilder b)]) =
      _$RenameProfileRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(RenameProfileRequestBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<RenameProfileRequest> get serializer =>
      _$RenameProfileRequestSerializer();
}

class _$RenameProfileRequestSerializer
    implements PrimitiveSerializer<RenameProfileRequest> {
  @override
  final Iterable<Type> types = const [
    RenameProfileRequest,
    _$RenameProfileRequest
  ];

  @override
  final String wireName = r'RenameProfileRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    RenameProfileRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.default_ != null) {
      yield r'default';
      yield serializers.serialize(
        object.default_,
        specifiedType: const FullType.nullable(bool),
      );
    }
    if (object.heightCm != null) {
      yield r'height_cm';
      yield serializers.serialize(
        object.heightCm,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.name != null) {
      yield r'name';
      yield serializers.serialize(
        object.name,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.timezone != null) {
      yield r'timezone';
      yield serializers.serialize(
        object.timezone,
        specifiedType: const FullType.nullable(String),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    RenameProfileRequest object, {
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
    required RenameProfileRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'default':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(bool),
          ) as bool?;
          if (valueDes == null) continue;
          result.default_ = valueDes;
          break;
        case r'height_cm':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.heightCm = valueDes;
          break;
        case r'name':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.name = valueDes;
          break;
        case r'timezone':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.timezone = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  RenameProfileRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = RenameProfileRequestBuilder();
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
