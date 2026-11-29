//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/health_samples_batch_samples_inner.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'health_samples_batch.g.dart';

/// HealthSamplesBatch
///
/// Properties:
/// * [deletedUuids]
/// * [profileId] - Must equal the device token's sync profile.
/// * [samples]
@BuiltValue()
abstract class HealthSamplesBatch
    implements Built<HealthSamplesBatch, HealthSamplesBatchBuilder> {
  @BuiltValueField(wireName: r'deleted_uuids')
  BuiltList<String>? get deletedUuids;

  /// Must equal the device token's sync profile.
  @BuiltValueField(wireName: r'profile_id')
  int get profileId;

  @BuiltValueField(wireName: r'samples')
  BuiltList<HealthSamplesBatchSamplesInner>? get samples;

  HealthSamplesBatch._();

  factory HealthSamplesBatch([void updates(HealthSamplesBatchBuilder b)]) =
      _$HealthSamplesBatch;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(HealthSamplesBatchBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<HealthSamplesBatch> get serializer =>
      _$HealthSamplesBatchSerializer();
}

class _$HealthSamplesBatchSerializer
    implements PrimitiveSerializer<HealthSamplesBatch> {
  @override
  final Iterable<Type> types = const [HealthSamplesBatch, _$HealthSamplesBatch];

  @override
  final String wireName = r'HealthSamplesBatch';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    HealthSamplesBatch object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.deletedUuids != null) {
      yield r'deleted_uuids';
      yield serializers.serialize(
        object.deletedUuids,
        specifiedType: const FullType(BuiltList, [FullType(String)]),
      );
    }
    yield r'profile_id';
    yield serializers.serialize(
      object.profileId,
      specifiedType: const FullType(int),
    );
    if (object.samples != null) {
      yield r'samples';
      yield serializers.serialize(
        object.samples,
        specifiedType: const FullType(
            BuiltList, [FullType(HealthSamplesBatchSamplesInner)]),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    HealthSamplesBatch object, {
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
    required HealthSamplesBatchBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'deleted_uuids':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(String)]),
          ) as BuiltList<String>;
          result.deletedUuids.replace(valueDes);
          break;
        case r'profile_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.profileId = valueDes;
          break;
        case r'samples':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(
                BuiltList, [FullType(HealthSamplesBatchSamplesInner)]),
          ) as BuiltList<HealthSamplesBatchSamplesInner>;
          result.samples.replace(valueDes);
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  HealthSamplesBatch deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = HealthSamplesBatchBuilder();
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
