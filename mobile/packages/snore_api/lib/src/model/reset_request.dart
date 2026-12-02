//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'reset_request.g.dart';

/// ResetRequest
///
/// Properties:
/// * [includeAccounts]
@BuiltValue()
abstract class ResetRequest
    implements Built<ResetRequest, ResetRequestBuilder> {
  @BuiltValueField(wireName: r'include_accounts')
  bool? get includeAccounts;

  ResetRequest._();

  factory ResetRequest([void updates(ResetRequestBuilder b)]) = _$ResetRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(ResetRequestBuilder b) => b..includeAccounts = false;

  @BuiltValueSerializer(custom: true)
  static Serializer<ResetRequest> get serializer => _$ResetRequestSerializer();
}

class _$ResetRequestSerializer implements PrimitiveSerializer<ResetRequest> {
  @override
  final Iterable<Type> types = const [ResetRequest, _$ResetRequest];

  @override
  final String wireName = r'ResetRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    ResetRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.includeAccounts != null) {
      yield r'include_accounts';
      yield serializers.serialize(
        object.includeAccounts,
        specifiedType: const FullType(bool),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    ResetRequest object, {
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
    required ResetRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'include_accounts':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.includeAccounts = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  ResetRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = ResetRequestBuilder();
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
