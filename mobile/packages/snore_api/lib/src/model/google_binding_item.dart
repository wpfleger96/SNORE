//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'google_binding_item.g.dart';

/// GoogleBindingItem
///
/// Properties:
/// * [displayName]
/// * [googleEmail]
/// * [hasPassword]
/// * [linkedAt]
/// * [userEmail]
/// * [userId]
@BuiltValue()
abstract class GoogleBindingItem
    implements Built<GoogleBindingItem, GoogleBindingItemBuilder> {
  @BuiltValueField(wireName: r'display_name')
  String? get displayName;

  @BuiltValueField(wireName: r'google_email')
  String? get googleEmail;

  @BuiltValueField(wireName: r'has_password')
  bool get hasPassword;

  @BuiltValueField(wireName: r'linked_at')
  DateTime get linkedAt;

  @BuiltValueField(wireName: r'user_email')
  String get userEmail;

  @BuiltValueField(wireName: r'user_id')
  int get userId;

  GoogleBindingItem._();

  factory GoogleBindingItem([void updates(GoogleBindingItemBuilder b)]) =
      _$GoogleBindingItem;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(GoogleBindingItemBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<GoogleBindingItem> get serializer =>
      _$GoogleBindingItemSerializer();
}

class _$GoogleBindingItemSerializer
    implements PrimitiveSerializer<GoogleBindingItem> {
  @override
  final Iterable<Type> types = const [GoogleBindingItem, _$GoogleBindingItem];

  @override
  final String wireName = r'GoogleBindingItem';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    GoogleBindingItem object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'display_name';
    yield object.displayName == null
        ? null
        : serializers.serialize(
            object.displayName,
            specifiedType: const FullType.nullable(String),
          );
    yield r'google_email';
    yield object.googleEmail == null
        ? null
        : serializers.serialize(
            object.googleEmail,
            specifiedType: const FullType.nullable(String),
          );
    yield r'has_password';
    yield serializers.serialize(
      object.hasPassword,
      specifiedType: const FullType(bool),
    );
    yield r'linked_at';
    yield serializers.serialize(
      object.linkedAt,
      specifiedType: const FullType(DateTime),
    );
    yield r'user_email';
    yield serializers.serialize(
      object.userEmail,
      specifiedType: const FullType(String),
    );
    yield r'user_id';
    yield serializers.serialize(
      object.userId,
      specifiedType: const FullType(int),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    GoogleBindingItem object, {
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
    required GoogleBindingItemBuilder result,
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
        case r'google_email':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.googleEmail = valueDes;
          break;
        case r'has_password':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.hasPassword = valueDes;
          break;
        case r'linked_at':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(DateTime),
          ) as DateTime;
          result.linkedAt = valueDes;
          break;
        case r'user_email':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.userEmail = valueDes;
          break;
        case r'user_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.userId = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  GoogleBindingItem deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = GoogleBindingItemBuilder();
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
