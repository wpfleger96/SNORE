//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'analysis_job_enqueued.g.dart';

/// AnalysisJobEnqueued
///
/// Properties:
/// * [jobId]
/// * [sessionCount]
@BuiltValue()
abstract class AnalysisJobEnqueued
    implements Built<AnalysisJobEnqueued, AnalysisJobEnqueuedBuilder> {
  @BuiltValueField(wireName: r'job_id')
  String get jobId;

  @BuiltValueField(wireName: r'session_count')
  int get sessionCount;

  AnalysisJobEnqueued._();

  factory AnalysisJobEnqueued([void updates(AnalysisJobEnqueuedBuilder b)]) =
      _$AnalysisJobEnqueued;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(AnalysisJobEnqueuedBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<AnalysisJobEnqueued> get serializer =>
      _$AnalysisJobEnqueuedSerializer();
}

class _$AnalysisJobEnqueuedSerializer
    implements PrimitiveSerializer<AnalysisJobEnqueued> {
  @override
  final Iterable<Type> types = const [
    AnalysisJobEnqueued,
    _$AnalysisJobEnqueued
  ];

  @override
  final String wireName = r'AnalysisJobEnqueued';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    AnalysisJobEnqueued object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'job_id';
    yield serializers.serialize(
      object.jobId,
      specifiedType: const FullType(String),
    );
    yield r'session_count';
    yield serializers.serialize(
      object.sessionCount,
      specifiedType: const FullType(int),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    AnalysisJobEnqueued object, {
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
    required AnalysisJobEnqueuedBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'job_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.jobId = valueDes;
          break;
        case r'session_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionCount = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  AnalysisJobEnqueued deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = AnalysisJobEnqueuedBuilder();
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
