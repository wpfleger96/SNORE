//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/import_result_summary.dart';
import 'package:snore_api/src/model/health_import_result_summary.dart';
import 'package:snore_api/src/model/linked_analysis_summary.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'pipeline_job_status.g.dart';

/// Stitched view of one import job and its downstream analysis job.  created_at, started_at, and finished_at are tz-aware UTC datetimes serialized as ISO 8601 strings.
///
/// Properties:
/// * [analysisJobId]
/// * [analysisQueued]
/// * [createdAt]
/// * [errorMessage]
/// * [fileCount]
/// * [finishedAt]
/// * [healthImportResult]
/// * [importResult]
/// * [jobId]
/// * [jobType]
/// * [linkedAnalysis]
/// * [progressMessage]
/// * [sessionsImported]
/// * [stage]
/// * [startedAt]
/// * [state]
@BuiltValue()
abstract class PipelineJobStatus
    implements Built<PipelineJobStatus, PipelineJobStatusBuilder> {
  @BuiltValueField(wireName: r'analysis_job_id')
  String? get analysisJobId;

  @BuiltValueField(wireName: r'analysis_queued')
  bool? get analysisQueued;

  @BuiltValueField(wireName: r'created_at')
  DateTime get createdAt;

  @BuiltValueField(wireName: r'error_message')
  String? get errorMessage;

  @BuiltValueField(wireName: r'file_count')
  int get fileCount;

  @BuiltValueField(wireName: r'finished_at')
  DateTime? get finishedAt;

  @BuiltValueField(wireName: r'health_import_result')
  HealthImportResultSummary? get healthImportResult;

  @BuiltValueField(wireName: r'import_result')
  ImportResultSummary? get importResult;

  @BuiltValueField(wireName: r'job_id')
  String get jobId;

  @BuiltValueField(wireName: r'job_type')
  String get jobType;

  @BuiltValueField(wireName: r'linked_analysis')
  LinkedAnalysisSummary? get linkedAnalysis;

  @BuiltValueField(wireName: r'progress_message')
  String? get progressMessage;

  @BuiltValueField(wireName: r'sessions_imported')
  int? get sessionsImported;

  @BuiltValueField(wireName: r'stage')
  String get stage;

  @BuiltValueField(wireName: r'started_at')
  DateTime? get startedAt;

  @BuiltValueField(wireName: r'state')
  String get state;

  PipelineJobStatus._();

  factory PipelineJobStatus([void updates(PipelineJobStatusBuilder b)]) =
      _$PipelineJobStatus;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(PipelineJobStatusBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<PipelineJobStatus> get serializer =>
      _$PipelineJobStatusSerializer();
}

class _$PipelineJobStatusSerializer
    implements PrimitiveSerializer<PipelineJobStatus> {
  @override
  final Iterable<Type> types = const [PipelineJobStatus, _$PipelineJobStatus];

  @override
  final String wireName = r'PipelineJobStatus';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    PipelineJobStatus object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'analysis_job_id';
    yield object.analysisJobId == null
        ? null
        : serializers.serialize(
            object.analysisJobId,
            specifiedType: const FullType.nullable(String),
          );
    yield r'analysis_queued';
    yield object.analysisQueued == null
        ? null
        : serializers.serialize(
            object.analysisQueued,
            specifiedType: const FullType.nullable(bool),
          );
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
    yield r'file_count';
    yield serializers.serialize(
      object.fileCount,
      specifiedType: const FullType(int),
    );
    yield r'finished_at';
    yield object.finishedAt == null
        ? null
        : serializers.serialize(
            object.finishedAt,
            specifiedType: const FullType.nullable(DateTime),
          );
    if (object.healthImportResult != null) {
      yield r'health_import_result';
      yield serializers.serialize(
        object.healthImportResult,
        specifiedType: const FullType.nullable(HealthImportResultSummary),
      );
    }
    yield r'import_result';
    yield object.importResult == null
        ? null
        : serializers.serialize(
            object.importResult,
            specifiedType: const FullType.nullable(ImportResultSummary),
          );
    yield r'job_id';
    yield serializers.serialize(
      object.jobId,
      specifiedType: const FullType(String),
    );
    yield r'job_type';
    yield serializers.serialize(
      object.jobType,
      specifiedType: const FullType(String),
    );
    yield r'linked_analysis';
    yield object.linkedAnalysis == null
        ? null
        : serializers.serialize(
            object.linkedAnalysis,
            specifiedType: const FullType.nullable(LinkedAnalysisSummary),
          );
    yield r'progress_message';
    yield object.progressMessage == null
        ? null
        : serializers.serialize(
            object.progressMessage,
            specifiedType: const FullType.nullable(String),
          );
    yield r'sessions_imported';
    yield object.sessionsImported == null
        ? null
        : serializers.serialize(
            object.sessionsImported,
            specifiedType: const FullType.nullable(int),
          );
    yield r'stage';
    yield serializers.serialize(
      object.stage,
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
      specifiedType: const FullType(String),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    PipelineJobStatus object, {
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
    required PipelineJobStatusBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'analysis_job_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.analysisJobId = valueDes;
          break;
        case r'analysis_queued':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(bool),
          ) as bool?;
          if (valueDes == null) continue;
          result.analysisQueued = valueDes;
          break;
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
        case r'file_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.fileCount = valueDes;
          break;
        case r'finished_at':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(DateTime),
          ) as DateTime?;
          if (valueDes == null) continue;
          result.finishedAt = valueDes;
          break;
        case r'health_import_result':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(HealthImportResultSummary),
          ) as HealthImportResultSummary?;
          if (valueDes == null) continue;
          result.healthImportResult.replace(valueDes);
          break;
        case r'import_result':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(ImportResultSummary),
          ) as ImportResultSummary?;
          if (valueDes == null) continue;
          result.importResult.replace(valueDes);
          break;
        case r'job_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.jobId = valueDes;
          break;
        case r'job_type':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.jobType = valueDes;
          break;
        case r'linked_analysis':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(LinkedAnalysisSummary),
          ) as LinkedAnalysisSummary?;
          if (valueDes == null) continue;
          result.linkedAnalysis.replace(valueDes);
          break;
        case r'progress_message':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.progressMessage = valueDes;
          break;
        case r'sessions_imported':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.sessionsImported = valueDes;
          break;
        case r'stage':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.stage = valueDes;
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
            specifiedType: const FullType(String),
          ) as String;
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
  PipelineJobStatus deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = PipelineJobStatusBuilder();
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
