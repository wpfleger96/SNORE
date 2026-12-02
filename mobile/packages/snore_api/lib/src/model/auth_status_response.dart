//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/user_info.dart';
import 'package:snore_api/src/model/profile_info.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'auth_status_response.g.dart';

/// AuthStatusResponse
///
/// Properties:
/// * [activeProfileId]
/// * [authMode]
/// * [authenticated]
/// * [demoAvailable]
/// * [profiles]
/// * [totpEnrollmentRequired]
/// * [user]
@BuiltValue()
abstract class AuthStatusResponse
    implements Built<AuthStatusResponse, AuthStatusResponseBuilder> {
  @BuiltValueField(wireName: r'active_profile_id')
  int? get activeProfileId;

  @BuiltValueField(wireName: r'auth_mode')
  String get authMode;

  @BuiltValueField(wireName: r'authenticated')
  bool get authenticated;

  @BuiltValueField(wireName: r'demo_available')
  bool? get demoAvailable;

  @BuiltValueField(wireName: r'profiles')
  BuiltList<ProfileInfo>? get profiles;

  @BuiltValueField(wireName: r'totp_enrollment_required')
  bool? get totpEnrollmentRequired;

  @BuiltValueField(wireName: r'user')
  UserInfo? get user;

  AuthStatusResponse._();

  factory AuthStatusResponse([void updates(AuthStatusResponseBuilder b)]) =
      _$AuthStatusResponse;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(AuthStatusResponseBuilder b) => b
    ..demoAvailable = false
    ..profiles = ListBuilder()
    ..totpEnrollmentRequired = false;

  @BuiltValueSerializer(custom: true)
  static Serializer<AuthStatusResponse> get serializer =>
      _$AuthStatusResponseSerializer();
}

class _$AuthStatusResponseSerializer
    implements PrimitiveSerializer<AuthStatusResponse> {
  @override
  final Iterable<Type> types = const [AuthStatusResponse, _$AuthStatusResponse];

  @override
  final String wireName = r'AuthStatusResponse';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    AuthStatusResponse object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.activeProfileId != null) {
      yield r'active_profile_id';
      yield serializers.serialize(
        object.activeProfileId,
        specifiedType: const FullType.nullable(int),
      );
    }
    yield r'auth_mode';
    yield serializers.serialize(
      object.authMode,
      specifiedType: const FullType(String),
    );
    yield r'authenticated';
    yield serializers.serialize(
      object.authenticated,
      specifiedType: const FullType(bool),
    );
    if (object.demoAvailable != null) {
      yield r'demo_available';
      yield serializers.serialize(
        object.demoAvailable,
        specifiedType: const FullType(bool),
      );
    }
    if (object.profiles != null) {
      yield r'profiles';
      yield serializers.serialize(
        object.profiles,
        specifiedType: const FullType(BuiltList, [FullType(ProfileInfo)]),
      );
    }
    if (object.totpEnrollmentRequired != null) {
      yield r'totp_enrollment_required';
      yield serializers.serialize(
        object.totpEnrollmentRequired,
        specifiedType: const FullType(bool),
      );
    }
    if (object.user != null) {
      yield r'user';
      yield serializers.serialize(
        object.user,
        specifiedType: const FullType.nullable(UserInfo),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    AuthStatusResponse object, {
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
    required AuthStatusResponseBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'active_profile_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.activeProfileId = valueDes;
          break;
        case r'auth_mode':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.authMode = valueDes;
          break;
        case r'authenticated':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.authenticated = valueDes;
          break;
        case r'demo_available':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.demoAvailable = valueDes;
          break;
        case r'profiles':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(ProfileInfo)]),
          ) as BuiltList<ProfileInfo>;
          result.profiles.replace(valueDes);
          break;
        case r'totp_enrollment_required':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.totpEnrollmentRequired = valueDes;
          break;
        case r'user':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(UserInfo),
          ) as UserInfo?;
          if (valueDes == null) continue;
          result.user.replace(valueDes);
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  AuthStatusResponse deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = AuthStatusResponseBuilder();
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
