//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/pipeline_job_status.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'pipeline_jobs_list_response.g.dart';

/// PipelineJobsListResponse
///
/// Properties:
/// * [jobs]
@BuiltValue()
abstract class PipelineJobsListResponse
    implements
        Built<PipelineJobsListResponse, PipelineJobsListResponseBuilder> {
  @BuiltValueField(wireName: r'jobs')
  BuiltList<PipelineJobStatus> get jobs;

  PipelineJobsListResponse._();

  factory PipelineJobsListResponse(
          [void updates(PipelineJobsListResponseBuilder b)]) =
      _$PipelineJobsListResponse;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(PipelineJobsListResponseBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<PipelineJobsListResponse> get serializer =>
      _$PipelineJobsListResponseSerializer();
}

class _$PipelineJobsListResponseSerializer
    implements PrimitiveSerializer<PipelineJobsListResponse> {
  @override
  final Iterable<Type> types = const [
    PipelineJobsListResponse,
    _$PipelineJobsListResponse
  ];

  @override
  final String wireName = r'PipelineJobsListResponse';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    PipelineJobsListResponse object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'jobs';
    yield serializers.serialize(
      object.jobs,
      specifiedType: const FullType(BuiltList, [FullType(PipelineJobStatus)]),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    PipelineJobsListResponse object, {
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
    required PipelineJobsListResponseBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'jobs':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType(BuiltList, [FullType(PipelineJobStatus)]),
          ) as BuiltList<PipelineJobStatus>;
          result.jobs.replace(valueDes);
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  PipelineJobsListResponse deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = PipelineJobsListResponseBuilder();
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
