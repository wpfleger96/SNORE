//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'create_invite_request.g.dart';

/// CreateInviteRequest
///
/// Properties:
/// * [email]
/// * [role]
/// * [ttlDays]
@BuiltValue()
abstract class CreateInviteRequest
    implements Built<CreateInviteRequest, CreateInviteRequestBuilder> {
  @BuiltValueField(wireName: r'email')
  String get email;

  @BuiltValueField(wireName: r'role')
  CreateInviteRequestRoleEnum? get role;
  // enum roleEnum {  admin,  member,  };

  @BuiltValueField(wireName: r'ttl_days')
  int? get ttlDays;

  CreateInviteRequest._();

  factory CreateInviteRequest([void updates(CreateInviteRequestBuilder b)]) =
      _$CreateInviteRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(CreateInviteRequestBuilder b) => b
    ..role = CreateInviteRequestRoleEnum.valueOf('member')
    ..ttlDays = 7;

  @BuiltValueSerializer(custom: true)
  static Serializer<CreateInviteRequest> get serializer =>
      _$CreateInviteRequestSerializer();
}

class _$CreateInviteRequestSerializer
    implements PrimitiveSerializer<CreateInviteRequest> {
  @override
  final Iterable<Type> types = const [
    CreateInviteRequest,
    _$CreateInviteRequest
  ];

  @override
  final String wireName = r'CreateInviteRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    CreateInviteRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'email';
    yield serializers.serialize(
      object.email,
      specifiedType: const FullType(String),
    );
    if (object.role != null) {
      yield r'role';
      yield serializers.serialize(
        object.role,
        specifiedType: const FullType(CreateInviteRequestRoleEnum),
      );
    }
    if (object.ttlDays != null) {
      yield r'ttl_days';
      yield serializers.serialize(
        object.ttlDays,
        specifiedType: const FullType(int),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    CreateInviteRequest object, {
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
    required CreateInviteRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'email':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.email = valueDes;
          break;
        case r'role':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(CreateInviteRequestRoleEnum),
          ) as CreateInviteRequestRoleEnum;
          result.role = valueDes;
          break;
        case r'ttl_days':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.ttlDays = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  CreateInviteRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = CreateInviteRequestBuilder();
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

class CreateInviteRequestRoleEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'admin')
  static const CreateInviteRequestRoleEnum admin =
      _$createInviteRequestRoleEnum_admin;
  @BuiltValueEnumConst(wireName: r'member')
  static const CreateInviteRequestRoleEnum member =
      _$createInviteRequestRoleEnum_member;

  static Serializer<CreateInviteRequestRoleEnum> get serializer =>
      _$createInviteRequestRoleEnumSerializer;

  const CreateInviteRequestRoleEnum._(String name) : super(name);

  static BuiltSet<CreateInviteRequestRoleEnum> get values =>
      _$createInviteRequestRoleEnumValues;
  static CreateInviteRequestRoleEnum valueOf(String name) =>
      _$createInviteRequestRoleEnumValueOf(name);
}
