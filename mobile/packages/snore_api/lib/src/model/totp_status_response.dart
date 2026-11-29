//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'totp_status_response.g.dart';

/// TotpStatusResponse
///
/// Properties:
/// * [enabled]
/// * [enabledAt]
/// * [recoveryCodesRemaining]
@BuiltValue()
abstract class TotpStatusResponse
    implements Built<TotpStatusResponse, TotpStatusResponseBuilder> {
  @BuiltValueField(wireName: r'enabled')
  bool get enabled;

  @BuiltValueField(wireName: r'enabled_at')
  DateTime? get enabledAt;

  @BuiltValueField(wireName: r'recovery_codes_remaining')
  int? get recoveryCodesRemaining;

  TotpStatusResponse._();

  factory TotpStatusResponse([void updates(TotpStatusResponseBuilder b)]) =
      _$TotpStatusResponse;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(TotpStatusResponseBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<TotpStatusResponse> get serializer =>
      _$TotpStatusResponseSerializer();
}

class _$TotpStatusResponseSerializer
    implements PrimitiveSerializer<TotpStatusResponse> {
  @override
  final Iterable<Type> types = const [TotpStatusResponse, _$TotpStatusResponse];

  @override
  final String wireName = r'TotpStatusResponse';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    TotpStatusResponse object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'enabled';
    yield serializers.serialize(
      object.enabled,
      specifiedType: const FullType(bool),
    );
    if (object.enabledAt != null) {
      yield r'enabled_at';
      yield serializers.serialize(
        object.enabledAt,
        specifiedType: const FullType.nullable(DateTime),
      );
    }
    if (object.recoveryCodesRemaining != null) {
      yield r'recovery_codes_remaining';
      yield serializers.serialize(
        object.recoveryCodesRemaining,
        specifiedType: const FullType.nullable(int),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    TotpStatusResponse object, {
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
    required TotpStatusResponseBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'enabled':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.enabled = valueDes;
          break;
        case r'enabled_at':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(DateTime),
          ) as DateTime?;
          if (valueDes == null) continue;
          result.enabledAt = valueDes;
          break;
        case r'recovery_codes_remaining':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.recoveryCodesRemaining = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  TotpStatusResponse deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = TotpStatusResponseBuilder();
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
