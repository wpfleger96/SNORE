//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'linked_analysis_summary.g.dart';

/// LinkedAnalysisSummary
///
/// Properties:
/// * [errorMessage]
/// * [jobId]
/// * [progressCompleted]
/// * [progressTotal]
/// * [state]
@BuiltValue()
abstract class LinkedAnalysisSummary
    implements Built<LinkedAnalysisSummary, LinkedAnalysisSummaryBuilder> {
  @BuiltValueField(wireName: r'error_message')
  String? get errorMessage;

  @BuiltValueField(wireName: r'job_id')
  String get jobId;

  @BuiltValueField(wireName: r'progress_completed')
  int get progressCompleted;

  @BuiltValueField(wireName: r'progress_total')
  int get progressTotal;

  @BuiltValueField(wireName: r'state')
  String get state;

  LinkedAnalysisSummary._();

  factory LinkedAnalysisSummary(
      [void updates(LinkedAnalysisSummaryBuilder b)]) = _$LinkedAnalysisSummary;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(LinkedAnalysisSummaryBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<LinkedAnalysisSummary> get serializer =>
      _$LinkedAnalysisSummarySerializer();
}

class _$LinkedAnalysisSummarySerializer
    implements PrimitiveSerializer<LinkedAnalysisSummary> {
  @override
  final Iterable<Type> types = const [
    LinkedAnalysisSummary,
    _$LinkedAnalysisSummary
  ];

  @override
  final String wireName = r'LinkedAnalysisSummary';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    LinkedAnalysisSummary object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'error_message';
    yield object.errorMessage == null
        ? null
        : serializers.serialize(
            object.errorMessage,
            specifiedType: const FullType.nullable(String),
          );
    yield r'job_id';
    yield serializers.serialize(
      object.jobId,
      specifiedType: const FullType(String),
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
    yield r'state';
    yield serializers.serialize(
      object.state,
      specifiedType: const FullType(String),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    LinkedAnalysisSummary object, {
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
    required LinkedAnalysisSummaryBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'error_message':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.errorMessage = valueDes;
          break;
        case r'job_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.jobId = valueDes;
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
  LinkedAnalysisSummary deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = LinkedAnalysisSummaryBuilder();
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
