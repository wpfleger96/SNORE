//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'patch_user_request.g.dart';

/// Partial update for a user record.  At least one field must be provided.  display_name accepts None to clear the stored value.  role must be one of the allowed literals when provided; supplying role=null alone is treated the same as an empty body (422).
///
/// Properties:
/// * [displayName]
/// * [role]
@BuiltValue()
abstract class PatchUserRequest
    implements Built<PatchUserRequest, PatchUserRequestBuilder> {
  @BuiltValueField(wireName: r'display_name')
  String? get displayName;

  @BuiltValueField(wireName: r'role')
  PatchUserRequestRoleEnum? get role;
  // enum roleEnum {  admin,  member,  demo,  };

  PatchUserRequest._();

  factory PatchUserRequest([void updates(PatchUserRequestBuilder b)]) =
      _$PatchUserRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(PatchUserRequestBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<PatchUserRequest> get serializer =>
      _$PatchUserRequestSerializer();
}

class _$PatchUserRequestSerializer
    implements PrimitiveSerializer<PatchUserRequest> {
  @override
  final Iterable<Type> types = const [PatchUserRequest, _$PatchUserRequest];

  @override
  final String wireName = r'PatchUserRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    PatchUserRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.displayName != null) {
      yield r'display_name';
      yield serializers.serialize(
        object.displayName,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.role != null) {
      yield r'role';
      yield serializers.serialize(
        object.role,
        specifiedType: const FullType.nullable(PatchUserRequestRoleEnum),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    PatchUserRequest object, {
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
    required PatchUserRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'display_name':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.displayName = valueDes;
          break;
        case r'role':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(PatchUserRequestRoleEnum),
          ) as PatchUserRequestRoleEnum?;
          if (valueDes == null) continue;
          result.role = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  PatchUserRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = PatchUserRequestBuilder();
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

class PatchUserRequestRoleEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'admin')
  static const PatchUserRequestRoleEnum admin =
      _$patchUserRequestRoleEnum_admin;
  @BuiltValueEnumConst(wireName: r'member')
  static const PatchUserRequestRoleEnum member =
      _$patchUserRequestRoleEnum_member;
  @BuiltValueEnumConst(wireName: r'demo')
  static const PatchUserRequestRoleEnum demo = _$patchUserRequestRoleEnum_demo;

  static Serializer<PatchUserRequestRoleEnum> get serializer =>
      _$patchUserRequestRoleEnumSerializer;

  const PatchUserRequestRoleEnum._(String name) : super(name);

  static BuiltSet<PatchUserRequestRoleEnum> get values =>
      _$patchUserRequestRoleEnumValues;
  static PatchUserRequestRoleEnum valueOf(String name) =>
      _$patchUserRequestRoleEnumValueOf(name);
}
