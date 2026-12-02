//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/recompute_days_result.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'recompute_days_job_status.g.dart';

/// Snapshot of the admin job that re-derives every Day row.
///
/// Properties:
/// * [daysProcessed] - Days handled so far
/// * [daysTotal]
/// * [errorMessage]
/// * [jobId]
/// * [result]
/// * [state]
@BuiltValue()
abstract class RecomputeDaysJobStatus
    implements Built<RecomputeDaysJobStatus, RecomputeDaysJobStatusBuilder> {
  /// Days handled so far
  @BuiltValueField(wireName: r'days_processed')
  int get daysProcessed;

  @BuiltValueField(wireName: r'days_total')
  int? get daysTotal;

  @BuiltValueField(wireName: r'error_message')
  String? get errorMessage;

  @BuiltValueField(wireName: r'job_id')
  String get jobId;

  @BuiltValueField(wireName: r'result')
  RecomputeDaysResult? get result;

  @BuiltValueField(wireName: r'state')
  RecomputeDaysJobStatusStateEnum get state;
  // enum stateEnum {  queued,  running,  succeeded,  failed,  cancelled,  };

  RecomputeDaysJobStatus._();

  factory RecomputeDaysJobStatus(
          [void updates(RecomputeDaysJobStatusBuilder b)]) =
      _$RecomputeDaysJobStatus;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(RecomputeDaysJobStatusBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<RecomputeDaysJobStatus> get serializer =>
      _$RecomputeDaysJobStatusSerializer();
}

class _$RecomputeDaysJobStatusSerializer
    implements PrimitiveSerializer<RecomputeDaysJobStatus> {
  @override
  final Iterable<Type> types = const [
    RecomputeDaysJobStatus,
    _$RecomputeDaysJobStatus
  ];

  @override
  final String wireName = r'RecomputeDaysJobStatus';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    RecomputeDaysJobStatus object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'days_processed';
    yield serializers.serialize(
      object.daysProcessed,
      specifiedType: const FullType(int),
    );
    yield r'days_total';
    yield object.daysTotal == null
        ? null
        : serializers.serialize(
            object.daysTotal,
            specifiedType: const FullType.nullable(int),
          );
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
    yield r'result';
    yield object.result == null
        ? null
        : serializers.serialize(
            object.result,
            specifiedType: const FullType.nullable(RecomputeDaysResult),
          );
    yield r'state';
    yield serializers.serialize(
      object.state,
      specifiedType: const FullType(RecomputeDaysJobStatusStateEnum),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    RecomputeDaysJobStatus object, {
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
    required RecomputeDaysJobStatusBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'days_processed':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.daysProcessed = valueDes;
          break;
        case r'days_total':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.daysTotal = valueDes;
          break;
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
        case r'result':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(RecomputeDaysResult),
          ) as RecomputeDaysResult?;
          if (valueDes == null) continue;
          result.result.replace(valueDes);
          break;
        case r'state':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(RecomputeDaysJobStatusStateEnum),
          ) as RecomputeDaysJobStatusStateEnum;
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
  RecomputeDaysJobStatus deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = RecomputeDaysJobStatusBuilder();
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

class RecomputeDaysJobStatusStateEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'queued')
  static const RecomputeDaysJobStatusStateEnum queued =
      _$recomputeDaysJobStatusStateEnum_queued;
  @BuiltValueEnumConst(wireName: r'running')
  static const RecomputeDaysJobStatusStateEnum running =
      _$recomputeDaysJobStatusStateEnum_running;
  @BuiltValueEnumConst(wireName: r'succeeded')
  static const RecomputeDaysJobStatusStateEnum succeeded =
      _$recomputeDaysJobStatusStateEnum_succeeded;
  @BuiltValueEnumConst(wireName: r'failed')
  static const RecomputeDaysJobStatusStateEnum failed =
      _$recomputeDaysJobStatusStateEnum_failed;
  @BuiltValueEnumConst(wireName: r'cancelled')
  static const RecomputeDaysJobStatusStateEnum cancelled =
      _$recomputeDaysJobStatusStateEnum_cancelled;

  static Serializer<RecomputeDaysJobStatusStateEnum> get serializer =>
      _$recomputeDaysJobStatusStateEnumSerializer;

  const RecomputeDaysJobStatusStateEnum._(String name) : super(name);

  static BuiltSet<RecomputeDaysJobStatusStateEnum> get values =>
      _$recomputeDaysJobStatusStateEnumValues;
  static RecomputeDaysJobStatusStateEnum valueOf(String name) =>
      _$recomputeDaysJobStatusStateEnumValueOf(name);
}
