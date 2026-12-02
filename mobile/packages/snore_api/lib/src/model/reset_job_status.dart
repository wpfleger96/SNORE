//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/reset_result.dart';
import 'package:snore_api/src/model/delete_data_result.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'reset_job_status.g.dart';

/// Snapshot of a database reset or data deletion job.  The job's kind decides which result field can be set; both stay null until the job succeeds.
///
/// Properties:
/// * [deleteDataResult]
/// * [errorMessage]
/// * [kind]
/// * [resetResult]
/// * [state]
@BuiltValue()
abstract class ResetJobStatus
    implements Built<ResetJobStatus, ResetJobStatusBuilder> {
  @BuiltValueField(wireName: r'delete_data_result')
  DeleteDataResult? get deleteDataResult;

  @BuiltValueField(wireName: r'error_message')
  String? get errorMessage;

  @BuiltValueField(wireName: r'kind')
  ResetJobStatusKindEnum get kind;
  // enum kindEnum {  reset,  delete_data,  };

  @BuiltValueField(wireName: r'reset_result')
  ResetResult? get resetResult;

  @BuiltValueField(wireName: r'state')
  ResetJobStatusStateEnum get state;
  // enum stateEnum {  queued,  running,  succeeded,  failed,  cancelled,  };

  ResetJobStatus._();

  factory ResetJobStatus([void updates(ResetJobStatusBuilder b)]) =
      _$ResetJobStatus;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(ResetJobStatusBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<ResetJobStatus> get serializer =>
      _$ResetJobStatusSerializer();
}

class _$ResetJobStatusSerializer
    implements PrimitiveSerializer<ResetJobStatus> {
  @override
  final Iterable<Type> types = const [ResetJobStatus, _$ResetJobStatus];

  @override
  final String wireName = r'ResetJobStatus';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    ResetJobStatus object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'delete_data_result';
    yield object.deleteDataResult == null
        ? null
        : serializers.serialize(
            object.deleteDataResult,
            specifiedType: const FullType.nullable(DeleteDataResult),
          );
    yield r'error_message';
    yield object.errorMessage == null
        ? null
        : serializers.serialize(
            object.errorMessage,
            specifiedType: const FullType.nullable(String),
          );
    yield r'kind';
    yield serializers.serialize(
      object.kind,
      specifiedType: const FullType(ResetJobStatusKindEnum),
    );
    yield r'reset_result';
    yield object.resetResult == null
        ? null
        : serializers.serialize(
            object.resetResult,
            specifiedType: const FullType.nullable(ResetResult),
          );
    yield r'state';
    yield serializers.serialize(
      object.state,
      specifiedType: const FullType(ResetJobStatusStateEnum),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    ResetJobStatus object, {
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
    required ResetJobStatusBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'delete_data_result':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(DeleteDataResult),
          ) as DeleteDataResult?;
          if (valueDes == null) continue;
          result.deleteDataResult.replace(valueDes);
          break;
        case r'error_message':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.errorMessage = valueDes;
          break;
        case r'kind':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(ResetJobStatusKindEnum),
          ) as ResetJobStatusKindEnum;
          result.kind = valueDes;
          break;
        case r'reset_result':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(ResetResult),
          ) as ResetResult?;
          if (valueDes == null) continue;
          result.resetResult.replace(valueDes);
          break;
        case r'state':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(ResetJobStatusStateEnum),
          ) as ResetJobStatusStateEnum;
          result.state = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  ResetJobStatus deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = ResetJobStatusBuilder();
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

class ResetJobStatusKindEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'reset')
  static const ResetJobStatusKindEnum reset = _$resetJobStatusKindEnum_reset;
  @BuiltValueEnumConst(wireName: r'delete_data')
  static const ResetJobStatusKindEnum deleteData =
      _$resetJobStatusKindEnum_deleteData;

  static Serializer<ResetJobStatusKindEnum> get serializer =>
      _$resetJobStatusKindEnumSerializer;

  const ResetJobStatusKindEnum._(String name) : super(name);

  static BuiltSet<ResetJobStatusKindEnum> get values =>
      _$resetJobStatusKindEnumValues;
  static ResetJobStatusKindEnum valueOf(String name) =>
      _$resetJobStatusKindEnumValueOf(name);
}

class ResetJobStatusStateEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'queued')
  static const ResetJobStatusStateEnum queued =
      _$resetJobStatusStateEnum_queued;
  @BuiltValueEnumConst(wireName: r'running')
  static const ResetJobStatusStateEnum running =
      _$resetJobStatusStateEnum_running;
  @BuiltValueEnumConst(wireName: r'succeeded')
  static const ResetJobStatusStateEnum succeeded =
      _$resetJobStatusStateEnum_succeeded;
  @BuiltValueEnumConst(wireName: r'failed')
  static const ResetJobStatusStateEnum failed =
      _$resetJobStatusStateEnum_failed;
  @BuiltValueEnumConst(wireName: r'cancelled')
  static const ResetJobStatusStateEnum cancelled =
      _$resetJobStatusStateEnum_cancelled;

  static Serializer<ResetJobStatusStateEnum> get serializer =>
      _$resetJobStatusStateEnumSerializer;

  const ResetJobStatusStateEnum._(String name) : super(name);

  static BuiltSet<ResetJobStatusStateEnum> get values =>
      _$resetJobStatusStateEnumValues;
  static ResetJobStatusStateEnum valueOf(String name) =>
      _$resetJobStatusStateEnumValueOf(name);
}
