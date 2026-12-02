//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/analysis_session_detail.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'analysis_delete_preview.g.dart';

/// Preview of analysis data to be deleted.
///
/// Properties:
/// * [patternsCount]
/// * [recordsToDelete]
/// * [sessionDetails]
/// * [sessionsWithAnalysis]
/// * [totalAnalysisRecords]
@BuiltValue()
abstract class AnalysisDeletePreview
    implements Built<AnalysisDeletePreview, AnalysisDeletePreviewBuilder> {
  @BuiltValueField(wireName: r'patterns_count')
  int get patternsCount;

  @BuiltValueField(wireName: r'records_to_delete')
  int get recordsToDelete;

  @BuiltValueField(wireName: r'session_details')
  BuiltList<AnalysisSessionDetail>? get sessionDetails;

  @BuiltValueField(wireName: r'sessions_with_analysis')
  int get sessionsWithAnalysis;

  @BuiltValueField(wireName: r'total_analysis_records')
  int get totalAnalysisRecords;

  AnalysisDeletePreview._();

  factory AnalysisDeletePreview(
      [void updates(AnalysisDeletePreviewBuilder b)]) = _$AnalysisDeletePreview;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(AnalysisDeletePreviewBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<AnalysisDeletePreview> get serializer =>
      _$AnalysisDeletePreviewSerializer();
}

class _$AnalysisDeletePreviewSerializer
    implements PrimitiveSerializer<AnalysisDeletePreview> {
  @override
  final Iterable<Type> types = const [
    AnalysisDeletePreview,
    _$AnalysisDeletePreview
  ];

  @override
  final String wireName = r'AnalysisDeletePreview';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    AnalysisDeletePreview object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'patterns_count';
    yield serializers.serialize(
      object.patternsCount,
      specifiedType: const FullType(int),
    );
    yield r'records_to_delete';
    yield serializers.serialize(
      object.recordsToDelete,
      specifiedType: const FullType(int),
    );
    if (object.sessionDetails != null) {
      yield r'session_details';
      yield serializers.serialize(
        object.sessionDetails,
        specifiedType:
            const FullType(BuiltList, [FullType(AnalysisSessionDetail)]),
      );
    }
    yield r'sessions_with_analysis';
    yield serializers.serialize(
      object.sessionsWithAnalysis,
      specifiedType: const FullType(int),
    );
    yield r'total_analysis_records';
    yield serializers.serialize(
      object.totalAnalysisRecords,
      specifiedType: const FullType(int),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    AnalysisDeletePreview object, {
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
    required AnalysisDeletePreviewBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'patterns_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.patternsCount = valueDes;
          break;
        case r'records_to_delete':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.recordsToDelete = valueDes;
          break;
        case r'session_details':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType(BuiltList, [FullType(AnalysisSessionDetail)]),
          ) as BuiltList<AnalysisSessionDetail>;
          result.sessionDetails.replace(valueDes);
          break;
        case r'sessions_with_analysis':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionsWithAnalysis = valueDes;
          break;
        case r'total_analysis_records':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.totalAnalysisRecords = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  AnalysisDeletePreview deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = AnalysisDeletePreviewBuilder();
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
