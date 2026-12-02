//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'analysis_job_status.g.dart';

/// Snapshot of one analysis job.  created_at, started_at, and finished_at are tz-aware UTC datetimes serialized as ISO 8601 strings.
///
/// Properties:
/// * [createdAt]
/// * [errorMessage]
/// * [finishedAt]
/// * [jobId]
/// * [ownerUserId]
/// * [progressCompleted]
/// * [progressTotal]
/// * [sessionCount]
/// * [source_]
/// * [startedAt]
/// * [state]
@BuiltValue()
abstract class AnalysisJobStatus
    implements Built<AnalysisJobStatus, AnalysisJobStatusBuilder> {
  @BuiltValueField(wireName: r'created_at')
  DateTime get createdAt;

  @BuiltValueField(wireName: r'error_message')
  String? get errorMessage;

  @BuiltValueField(wireName: r'finished_at')
  DateTime? get finishedAt;

  @BuiltValueField(wireName: r'job_id')
  String get jobId;

  @BuiltValueField(wireName: r'owner_user_id')
  int? get ownerUserId;

  @BuiltValueField(wireName: r'progress_completed')
  int get progressCompleted;

  @BuiltValueField(wireName: r'progress_total')
  int get progressTotal;

  @BuiltValueField(wireName: r'session_count')
  int get sessionCount;

  @BuiltValueField(wireName: r'source')
  String get source_;

  @BuiltValueField(wireName: r'started_at')
  DateTime? get startedAt;

  @BuiltValueField(wireName: r'state')
  AnalysisJobStatusStateEnum get state;
  // enum stateEnum {  queued,  running,  succeeded,  failed,  cancelled,  };

  AnalysisJobStatus._();

  factory AnalysisJobStatus([void updates(AnalysisJobStatusBuilder b)]) =
      _$AnalysisJobStatus;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(AnalysisJobStatusBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<AnalysisJobStatus> get serializer =>
      _$AnalysisJobStatusSerializer();
}

class _$AnalysisJobStatusSerializer
    implements PrimitiveSerializer<AnalysisJobStatus> {
  @override
  final Iterable<Type> types = const [AnalysisJobStatus, _$AnalysisJobStatus];

  @override
  final String wireName = r'AnalysisJobStatus';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    AnalysisJobStatus object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'created_at';
    yield serializers.serialize(
      object.createdAt,
      specifiedType: const FullType(DateTime),
    );
    yield r'error_message';
    yield object.errorMessage == null
        ? null
        : serializers.serialize(
            object.errorMessage,
            specifiedType: const FullType.nullable(String),
          );
    yield r'finished_at';
    yield object.finishedAt == null
        ? null
        : serializers.serialize(
            object.finishedAt,
            specifiedType: const FullType.nullable(DateTime),
          );
    yield r'job_id';
    yield serializers.serialize(
      object.jobId,
      specifiedType: const FullType(String),
    );
    yield r'owner_user_id';
    yield object.ownerUserId == null
        ? null
        : serializers.serialize(
            object.ownerUserId,
            specifiedType: const FullType.nullable(int),
          );
    yield r'progress_completed';
    yield serializers.serialize(
      object.progressCompleted,
      specifiedType: const FullType(int),
    );
    yield r'progress_total';
    yield serializers.serialize(
      object.progressTotal,
      specifiedType: const FullType(int),
    );
    yield r'session_count';
    yield serializers.serialize(
      object.sessionCount,
      specifiedType: const FullType(int),
    );
    yield r'source';
    yield serializers.serialize(
      object.source_,
      specifiedType: const FullType(String),
    );
    yield r'started_at';
    yield object.startedAt == null
        ? null
        : serializers.serialize(
            object.startedAt,
            specifiedType: const FullType.nullable(DateTime),
          );
    yield r'state';
    yield serializers.serialize(
      object.state,
      specifiedType: const FullType(AnalysisJobStatusStateEnum),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    AnalysisJobStatus object, {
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
    required AnalysisJobStatusBuilder result,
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
        case r'error_message':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.errorMessage = valueDes;
          break;
        case r'finished_at':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(DateTime),
          ) as DateTime?;
          if (valueDes == null) continue;
          result.finishedAt = valueDes;
          break;
        case r'job_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.jobId = valueDes;
          break;
        case r'owner_user_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.ownerUserId = valueDes;
          break;
        case r'progress_completed':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.progressCompleted = valueDes;
          break;
        case r'progress_total':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.progressTotal = valueDes;
          break;
        case r'session_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionCount = valueDes;
          break;
        case r'source':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.source_ = valueDes;
          break;
        case r'started_at':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(DateTime),
          ) as DateTime?;
          if (valueDes == null) continue;
          result.startedAt = valueDes;
          break;
        case r'state':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(AnalysisJobStatusStateEnum),
          ) as AnalysisJobStatusStateEnum;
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
  AnalysisJobStatus deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = AnalysisJobStatusBuilder();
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

class AnalysisJobStatusStateEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'queued')
  static const AnalysisJobStatusStateEnum queued =
      _$analysisJobStatusStateEnum_queued;
  @BuiltValueEnumConst(wireName: r'running')
  static const AnalysisJobStatusStateEnum running =
      _$analysisJobStatusStateEnum_running;
  @BuiltValueEnumConst(wireName: r'succeeded')
  static const AnalysisJobStatusStateEnum succeeded =
      _$analysisJobStatusStateEnum_succeeded;
  @BuiltValueEnumConst(wireName: r'failed')
  static const AnalysisJobStatusStateEnum failed =
      _$analysisJobStatusStateEnum_failed;
  @BuiltValueEnumConst(wireName: r'cancelled')
  static const AnalysisJobStatusStateEnum cancelled =
      _$analysisJobStatusStateEnum_cancelled;

  static Serializer<AnalysisJobStatusStateEnum> get serializer =>
      _$analysisJobStatusStateEnumSerializer;

  const AnalysisJobStatusStateEnum._(String name) : super(name);

  static BuiltSet<AnalysisJobStatusStateEnum> get values =>
      _$analysisJobStatusStateEnumValues;
  static AnalysisJobStatusStateEnum valueOf(String name) =>
      _$analysisJobStatusStateEnumValueOf(name);
}
