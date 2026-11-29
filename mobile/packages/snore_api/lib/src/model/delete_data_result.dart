//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'delete_data_result.g.dart';

/// Result of a per-user delete-all-data operation.
///
/// Properties:
/// * [devicesDeleted] - Device rows deleted (cascades removed all sleep data)
/// * [importJobsDeleted] - Import job records deleted for this user
/// * [profilesProcessed] - Profiles whose raw backup dirs were purged
/// * [sizeAfterMb] - Database size in MB once the job's VACUUM finished. Equals size_before_mb when the VACUUM could not run.
/// * [sizeBeforeMb] - Database size before deletion in MB
/// * [status] - Operation status ('success')
@BuiltValue()
abstract class DeleteDataResult
    implements Built<DeleteDataResult, DeleteDataResultBuilder> {
  /// Device rows deleted (cascades removed all sleep data)
  @BuiltValueField(wireName: r'devices_deleted')
  int get devicesDeleted;

  /// Import job records deleted for this user
  @BuiltValueField(wireName: r'import_jobs_deleted')
  int get importJobsDeleted;

  /// Profiles whose raw backup dirs were purged
  @BuiltValueField(wireName: r'profiles_processed')
  int get profilesProcessed;

  /// Database size in MB once the job's VACUUM finished. Equals size_before_mb when the VACUUM could not run.
  @BuiltValueField(wireName: r'size_after_mb')
  num get sizeAfterMb;

  /// Database size before deletion in MB
  @BuiltValueField(wireName: r'size_before_mb')
  num get sizeBeforeMb;

  /// Operation status ('success')
  @BuiltValueField(wireName: r'status')
  String get status;

  DeleteDataResult._();

  factory DeleteDataResult([void updates(DeleteDataResultBuilder b)]) =
      _$DeleteDataResult;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(DeleteDataResultBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<DeleteDataResult> get serializer =>
      _$DeleteDataResultSerializer();
}

class _$DeleteDataResultSerializer
    implements PrimitiveSerializer<DeleteDataResult> {
  @override
  final Iterable<Type> types = const [DeleteDataResult, _$DeleteDataResult];

  @override
  final String wireName = r'DeleteDataResult';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    DeleteDataResult object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'devices_deleted';
    yield serializers.serialize(
      object.devicesDeleted,
      specifiedType: const FullType(int),
    );
    yield r'import_jobs_deleted';
    yield serializers.serialize(
      object.importJobsDeleted,
      specifiedType: const FullType(int),
    );
    yield r'profiles_processed';
    yield serializers.serialize(
      object.profilesProcessed,
      specifiedType: const FullType(int),
    );
    yield r'size_after_mb';
    yield serializers.serialize(
      object.sizeAfterMb,
      specifiedType: const FullType(num),
    );
    yield r'size_before_mb';
    yield serializers.serialize(
      object.sizeBeforeMb,
      specifiedType: const FullType(num),
    );
    yield r'status';
    yield serializers.serialize(
      object.status,
      specifiedType: const FullType(String),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    DeleteDataResult object, {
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
    required DeleteDataResultBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'devices_deleted':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.devicesDeleted = valueDes;
          break;
        case r'import_jobs_deleted':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.importJobsDeleted = valueDes;
          break;
        case r'profiles_processed':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.profilesProcessed = valueDes;
          break;
        case r'size_after_mb':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.sizeAfterMb = valueDes;
          break;
        case r'size_before_mb':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.sizeBeforeMb = valueDes;
          break;
        case r'status':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.status = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  DeleteDataResult deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = DeleteDataResultBuilder();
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
