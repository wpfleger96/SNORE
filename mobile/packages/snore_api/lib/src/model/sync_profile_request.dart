//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'sync_profile_request.g.dart';

/// SyncProfileRequest
///
/// Properties:
/// * [profileId]
@BuiltValue()
abstract class SyncProfileRequest
    implements Built<SyncProfileRequest, SyncProfileRequestBuilder> {
  @BuiltValueField(wireName: r'profile_id')
  int? get profileId;

  SyncProfileRequest._();

  factory SyncProfileRequest([void updates(SyncProfileRequestBuilder b)]) =
      _$SyncProfileRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(SyncProfileRequestBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<SyncProfileRequest> get serializer =>
      _$SyncProfileRequestSerializer();
}

class _$SyncProfileRequestSerializer
    implements PrimitiveSerializer<SyncProfileRequest> {
  @override
  final Iterable<Type> types = const [SyncProfileRequest, _$SyncProfileRequest];

  @override
  final String wireName = r'SyncProfileRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    SyncProfileRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'profile_id';
    yield object.profileId == null
        ? null
        : serializers.serialize(
            object.profileId,
            specifiedType: const FullType.nullable(int),
          );
  }

  @override
  Object serialize(
    Serializers serializers,
    SyncProfileRequest object, {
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
    required SyncProfileRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'profile_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.profileId = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  SyncProfileRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = SyncProfileRequestBuilder();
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
