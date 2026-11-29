//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'reset_result.g.dart';

/// Result of a database reset (delete all data, preserve schema) operation.
///
/// Properties:
/// * [bootstrapInviteUrl]
/// * [sizeAfterMb] - Database size in MB once the job's VACUUM finished. Equals size_before_mb when the VACUUM could not run.
/// * [sizeBeforeMb] - Database size before reset in MB
/// * [status] - Operation status ('success')
/// * [tablesCleared] - Rows deleted per table (table_name -> count)
/// * [totalRowsDeleted] - Total rows deleted across all tables
@BuiltValue()
abstract class ResetResult implements Built<ResetResult, ResetResultBuilder> {
  @BuiltValueField(wireName: r'bootstrap_invite_url')
  String? get bootstrapInviteUrl;

  /// Database size in MB once the job's VACUUM finished. Equals size_before_mb when the VACUUM could not run.
  @BuiltValueField(wireName: r'size_after_mb')
  num get sizeAfterMb;

  /// Database size before reset in MB
  @BuiltValueField(wireName: r'size_before_mb')
  num get sizeBeforeMb;

  /// Operation status ('success')
  @BuiltValueField(wireName: r'status')
  String get status;

  /// Rows deleted per table (table_name -> count)
  @BuiltValueField(wireName: r'tables_cleared')
  BuiltMap<String, int> get tablesCleared;

  /// Total rows deleted across all tables
  @BuiltValueField(wireName: r'total_rows_deleted')
  int get totalRowsDeleted;

  ResetResult._();

  factory ResetResult([void updates(ResetResultBuilder b)]) = _$ResetResult;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(ResetResultBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<ResetResult> get serializer => _$ResetResultSerializer();
}

class _$ResetResultSerializer implements PrimitiveSerializer<ResetResult> {
  @override
  final Iterable<Type> types = const [ResetResult, _$ResetResult];

  @override
  final String wireName = r'ResetResult';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    ResetResult object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.bootstrapInviteUrl != null) {
      yield r'bootstrap_invite_url';
      yield serializers.serialize(
        object.bootstrapInviteUrl,
        specifiedType: const FullType.nullable(String),
      );
    }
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
    yield r'tables_cleared';
    yield serializers.serialize(
      object.tablesCleared,
      specifiedType:
          const FullType(BuiltMap, [FullType(String), FullType(int)]),
    );
    yield r'total_rows_deleted';
    yield serializers.serialize(
      object.totalRowsDeleted,
      specifiedType: const FullType(int),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    ResetResult object, {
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
    required ResetResultBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'bootstrap_invite_url':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.bootstrapInviteUrl = valueDes;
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
        case r'tables_cleared':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType(BuiltMap, [FullType(String), FullType(int)]),
          ) as BuiltMap<String, int>;
          result.tablesCleared.replace(valueDes);
          break;
        case r'total_rows_deleted':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.totalRowsDeleted = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  ResetResult deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = ResetResultBuilder();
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
