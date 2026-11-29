//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/precheck_file_entry.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'precheck_request.g.dart';

/// PrecheckRequest
///
/// Properties:
/// * [files]
/// * [profileId]
@BuiltValue()
abstract class PrecheckRequest
    implements Built<PrecheckRequest, PrecheckRequestBuilder> {
  @BuiltValueField(wireName: r'files')
  BuiltList<PrecheckFileEntry> get files;

  @BuiltValueField(wireName: r'profile_id')
  int? get profileId;

  PrecheckRequest._();

  factory PrecheckRequest([void updates(PrecheckRequestBuilder b)]) =
      _$PrecheckRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(PrecheckRequestBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<PrecheckRequest> get serializer =>
      _$PrecheckRequestSerializer();
}

class _$PrecheckRequestSerializer
    implements PrimitiveSerializer<PrecheckRequest> {
  @override
  final Iterable<Type> types = const [PrecheckRequest, _$PrecheckRequest];

  @override
  final String wireName = r'PrecheckRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    PrecheckRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'files';
    yield serializers.serialize(
      object.files,
      specifiedType: const FullType(BuiltList, [FullType(PrecheckFileEntry)]),
    );
    if (object.profileId != null) {
      yield r'profile_id';
      yield serializers.serialize(
        object.profileId,
        specifiedType: const FullType.nullable(int),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    PrecheckRequest object, {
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
    required PrecheckRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'files':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType(BuiltList, [FullType(PrecheckFileEntry)]),
          ) as BuiltList<PrecheckFileEntry>;
          result.files.replace(valueDes);
          break;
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
  PrecheckRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = PrecheckRequestBuilder();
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
