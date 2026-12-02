//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/analysis_job_status.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'analysis_jobs_list_response.g.dart';

/// AnalysisJobsListResponse
///
/// Properties:
/// * [jobs]
@BuiltValue()
abstract class AnalysisJobsListResponse
    implements
        Built<AnalysisJobsListResponse, AnalysisJobsListResponseBuilder> {
  @BuiltValueField(wireName: r'jobs')
  BuiltList<AnalysisJobStatus> get jobs;

  AnalysisJobsListResponse._();

  factory AnalysisJobsListResponse(
          [void updates(AnalysisJobsListResponseBuilder b)]) =
      _$AnalysisJobsListResponse;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(AnalysisJobsListResponseBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<AnalysisJobsListResponse> get serializer =>
      _$AnalysisJobsListResponseSerializer();
}

class _$AnalysisJobsListResponseSerializer
    implements PrimitiveSerializer<AnalysisJobsListResponse> {
  @override
  final Iterable<Type> types = const [
    AnalysisJobsListResponse,
    _$AnalysisJobsListResponse
  ];

  @override
  final String wireName = r'AnalysisJobsListResponse';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    AnalysisJobsListResponse object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'jobs';
    yield serializers.serialize(
      object.jobs,
      specifiedType: const FullType(BuiltList, [FullType(AnalysisJobStatus)]),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    AnalysisJobsListResponse object, {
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
    required AnalysisJobsListResponseBuilder result,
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
                const FullType(BuiltList, [FullType(AnalysisJobStatus)]),
          ) as BuiltList<AnalysisJobStatus>;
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
  AnalysisJobsListResponse deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = AnalysisJobsListResponseBuilder();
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
