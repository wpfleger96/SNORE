//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'mcp_status.g.dart';

/// McpStatus
///
/// Properties:
/// * [authProvider]
/// * [disabledReason]
/// * [enabled]
/// * [endpointUrl]
/// * [linkedGoogleIdentities]
/// * [transport]
@BuiltValue()
abstract class McpStatus implements Built<McpStatus, McpStatusBuilder> {
  @BuiltValueField(wireName: r'auth_provider')
  String? get authProvider;

  @BuiltValueField(wireName: r'disabled_reason')
  String? get disabledReason;

  @BuiltValueField(wireName: r'enabled')
  bool get enabled;

  @BuiltValueField(wireName: r'endpoint_url')
  String? get endpointUrl;

  @BuiltValueField(wireName: r'linked_google_identities')
  int get linkedGoogleIdentities;

  @BuiltValueField(wireName: r'transport')
  String? get transport;

  McpStatus._();

  factory McpStatus([void updates(McpStatusBuilder b)]) = _$McpStatus;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(McpStatusBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<McpStatus> get serializer => _$McpStatusSerializer();
}

class _$McpStatusSerializer implements PrimitiveSerializer<McpStatus> {
  @override
  final Iterable<Type> types = const [McpStatus, _$McpStatus];

  @override
  final String wireName = r'McpStatus';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    McpStatus object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'auth_provider';
    yield object.authProvider == null
        ? null
        : serializers.serialize(
            object.authProvider,
            specifiedType: const FullType.nullable(String),
          );
    yield r'disabled_reason';
    yield object.disabledReason == null
        ? null
        : serializers.serialize(
            object.disabledReason,
            specifiedType: const FullType.nullable(String),
          );
    yield r'enabled';
    yield serializers.serialize(
      object.enabled,
      specifiedType: const FullType(bool),
    );
    yield r'endpoint_url';
    yield object.endpointUrl == null
        ? null
        : serializers.serialize(
            object.endpointUrl,
            specifiedType: const FullType.nullable(String),
          );
    yield r'linked_google_identities';
    yield serializers.serialize(
      object.linkedGoogleIdentities,
      specifiedType: const FullType(int),
    );
    yield r'transport';
    yield object.transport == null
        ? null
        : serializers.serialize(
            object.transport,
            specifiedType: const FullType.nullable(String),
          );
  }

  @override
  Object serialize(
    Serializers serializers,
    McpStatus object, {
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
    required McpStatusBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'auth_provider':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.authProvider = valueDes;
          break;
        case r'disabled_reason':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.disabledReason = valueDes;
          break;
        case r'enabled':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.enabled = valueDes;
          break;
        case r'endpoint_url':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.endpointUrl = valueDes;
          break;
        case r'linked_google_identities':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.linkedGoogleIdentities = valueDes;
          break;
        case r'transport':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.transport = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  McpStatus deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = McpStatusBuilder();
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
