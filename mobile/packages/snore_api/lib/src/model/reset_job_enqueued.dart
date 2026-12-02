//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'reset_job_enqueued.g.dart';

/// ResetJobEnqueued
///
/// Properties:
/// * [jobId]
/// * [state]
@BuiltValue()
abstract class ResetJobEnqueued
    implements Built<ResetJobEnqueued, ResetJobEnqueuedBuilder> {
  @BuiltValueField(wireName: r'job_id')
  String get jobId;

  @BuiltValueField(wireName: r'state')
  ResetJobEnqueuedStateEnum get state;
  // enum stateEnum {  queued,  running,  succeeded,  failed,  cancelled,  };

  ResetJobEnqueued._();

  factory ResetJobEnqueued([void updates(ResetJobEnqueuedBuilder b)]) =
      _$ResetJobEnqueued;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(ResetJobEnqueuedBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<ResetJobEnqueued> get serializer =>
      _$ResetJobEnqueuedSerializer();
}

class _$ResetJobEnqueuedSerializer
    implements PrimitiveSerializer<ResetJobEnqueued> {
  @override
  final Iterable<Type> types = const [ResetJobEnqueued, _$ResetJobEnqueued];

  @override
  final String wireName = r'ResetJobEnqueued';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    ResetJobEnqueued object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'job_id';
    yield serializers.serialize(
      object.jobId,
      specifiedType: const FullType(String),
    );
    yield r'state';
    yield serializers.serialize(
      object.state,
      specifiedType: const FullType(ResetJobEnqueuedStateEnum),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    ResetJobEnqueued object, {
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
    required ResetJobEnqueuedBuilder result,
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
        case r'state':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(ResetJobEnqueuedStateEnum),
          ) as ResetJobEnqueuedStateEnum;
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
  ResetJobEnqueued deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = ResetJobEnqueuedBuilder();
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

class ResetJobEnqueuedStateEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'queued')
  static const ResetJobEnqueuedStateEnum queued =
      _$resetJobEnqueuedStateEnum_queued;
  @BuiltValueEnumConst(wireName: r'running')
  static const ResetJobEnqueuedStateEnum running =
      _$resetJobEnqueuedStateEnum_running;
  @BuiltValueEnumConst(wireName: r'succeeded')
  static const ResetJobEnqueuedStateEnum succeeded =
      _$resetJobEnqueuedStateEnum_succeeded;
  @BuiltValueEnumConst(wireName: r'failed')
  static const ResetJobEnqueuedStateEnum failed =
      _$resetJobEnqueuedStateEnum_failed;
  @BuiltValueEnumConst(wireName: r'cancelled')
  static const ResetJobEnqueuedStateEnum cancelled =
      _$resetJobEnqueuedStateEnum_cancelled;

  static Serializer<ResetJobEnqueuedStateEnum> get serializer =>
      _$resetJobEnqueuedStateEnumSerializer;

  const ResetJobEnqueuedStateEnum._(String name) : super(name);

  static BuiltSet<ResetJobEnqueuedStateEnum> get values =>
      _$resetJobEnqueuedStateEnumValues;
  static ResetJobEnqueuedStateEnum valueOf(String name) =>
      _$resetJobEnqueuedStateEnumValueOf(name);
}
