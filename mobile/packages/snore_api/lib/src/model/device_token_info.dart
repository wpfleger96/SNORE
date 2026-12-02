//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'device_token_info.g.dart';

/// DeviceTokenInfo
///
/// Properties:
/// * [createdAt]
/// * [current]
/// * [id]
/// * [lastUsedAt]
/// * [name]
@BuiltValue()
abstract class DeviceTokenInfo
    implements Built<DeviceTokenInfo, DeviceTokenInfoBuilder> {
  @BuiltValueField(wireName: r'created_at')
  DateTime get createdAt;

  @BuiltValueField(wireName: r'current')
  bool get current;

  @BuiltValueField(wireName: r'id')
  int get id;

  @BuiltValueField(wireName: r'last_used_at')
  DateTime? get lastUsedAt;

  @BuiltValueField(wireName: r'name')
  String get name;

  DeviceTokenInfo._();

  factory DeviceTokenInfo([void updates(DeviceTokenInfoBuilder b)]) =
      _$DeviceTokenInfo;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(DeviceTokenInfoBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<DeviceTokenInfo> get serializer =>
      _$DeviceTokenInfoSerializer();
}

class _$DeviceTokenInfoSerializer
    implements PrimitiveSerializer<DeviceTokenInfo> {
  @override
  final Iterable<Type> types = const [DeviceTokenInfo, _$DeviceTokenInfo];

  @override
  final String wireName = r'DeviceTokenInfo';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    DeviceTokenInfo object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'created_at';
    yield serializers.serialize(
      object.createdAt,
      specifiedType: const FullType(DateTime),
    );
    yield r'current';
    yield serializers.serialize(
      object.current,
      specifiedType: const FullType(bool),
    );
    yield r'id';
    yield serializers.serialize(
      object.id,
      specifiedType: const FullType(int),
    );
    yield r'last_used_at';
    yield object.lastUsedAt == null
        ? null
        : serializers.serialize(
            object.lastUsedAt,
            specifiedType: const FullType.nullable(DateTime),
          );
    yield r'name';
    yield serializers.serialize(
      object.name,
      specifiedType: const FullType(String),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    DeviceTokenInfo object, {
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
    required DeviceTokenInfoBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'created_at':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(DateTime),
          ) as DateTime;
          result.createdAt = valueDes;
          break;
        case r'current':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.current = valueDes;
          break;
        case r'id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.id = valueDes;
          break;
        case r'last_used_at':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(DateTime),
          ) as DateTime?;
          if (valueDes == null) continue;
          result.lastUsedAt = valueDes;
          break;
        case r'name':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.name = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  DeviceTokenInfo deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = DeviceTokenInfoBuilder();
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
