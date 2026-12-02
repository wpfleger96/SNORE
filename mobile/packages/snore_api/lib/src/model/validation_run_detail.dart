//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/json_object.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'validation_run_detail.g.dart';

/// ValidationRunDetail
///
/// Properties:
/// * [createdAt]
/// * [dateFrom]
/// * [dateTo]
/// * [engineIdentity]
/// * [errorMessage]
/// * [finishedAt]
/// * [jobId]
/// * [ownerUserId]
/// * [reportJson]
/// * [reused]
/// * [runId]
/// * [startedAt]
/// * [state]
/// * [validatorParams]
/// * [validatorType]
@BuiltValue()
abstract class ValidationRunDetail
    implements Built<ValidationRunDetail, ValidationRunDetailBuilder> {
  @BuiltValueField(wireName: r'created_at')
  DateTime get createdAt;

  @BuiltValueField(wireName: r'date_from')
  String get dateFrom;

  @BuiltValueField(wireName: r'date_to')
  String get dateTo;

  @BuiltValueField(wireName: r'engine_identity')
  JsonObject get engineIdentity;

  @BuiltValueField(wireName: r'error_message')
  String? get errorMessage;

  @BuiltValueField(wireName: r'finished_at')
  DateTime? get finishedAt;

  @BuiltValueField(wireName: r'job_id')
  String? get jobId;

  @BuiltValueField(wireName: r'owner_user_id')
  int? get ownerUserId;

  @BuiltValueField(wireName: r'report_json')
  JsonObject? get reportJson;

  @BuiltValueField(wireName: r'reused')
  bool? get reused;

  @BuiltValueField(wireName: r'run_id')
  int get runId;

  @BuiltValueField(wireName: r'started_at')
  DateTime? get startedAt;

  @BuiltValueField(wireName: r'state')
  String get state;

  @BuiltValueField(wireName: r'validator_params')
  JsonObject get validatorParams;

  @BuiltValueField(wireName: r'validator_type')
  String get validatorType;

  ValidationRunDetail._();

  factory ValidationRunDetail([void updates(ValidationRunDetailBuilder b)]) =
      _$ValidationRunDetail;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(ValidationRunDetailBuilder b) => b..reused = false;

  @BuiltValueSerializer(custom: true)
  static Serializer<ValidationRunDetail> get serializer =>
      _$ValidationRunDetailSerializer();
}

class _$ValidationRunDetailSerializer
    implements PrimitiveSerializer<ValidationRunDetail> {
  @override
  final Iterable<Type> types = const [
    ValidationRunDetail,
    _$ValidationRunDetail
  ];

  @override
  final String wireName = r'ValidationRunDetail';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    ValidationRunDetail object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'created_at';
    yield serializers.serialize(
      object.createdAt,
      specifiedType: const FullType(DateTime),
    );
    yield r'date_from';
    yield serializers.serialize(
      object.dateFrom,
      specifiedType: const FullType(String),
    );
    yield r'date_to';
    yield serializers.serialize(
      object.dateTo,
      specifiedType: const FullType(String),
    );
    yield r'engine_identity';
    yield serializers.serialize(
      object.engineIdentity,
      specifiedType: const FullType(JsonObject),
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
    yield object.jobId == null
        ? null
        : serializers.serialize(
            object.jobId,
            specifiedType: const FullType.nullable(String),
          );
    yield r'owner_user_id';
    yield object.ownerUserId == null
        ? null
        : serializers.serialize(
            object.ownerUserId,
            specifiedType: const FullType.nullable(int),
          );
    yield r'report_json';
    yield object.reportJson == null
        ? null
        : serializers.serialize(
            object.reportJson,
            specifiedType: const FullType.nullable(JsonObject),
          );
    if (object.reused != null) {
      yield r'reused';
      yield serializers.serialize(
        object.reused,
        specifiedType: const FullType(bool),
      );
    }
    yield r'run_id';
    yield serializers.serialize(
      object.runId,
      specifiedType: const FullType(int),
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
    yield r'validator_params';
    yield serializers.serialize(
      object.validatorParams,
      specifiedType: const FullType(JsonObject),
    );
    yield r'validator_type';
    yield serializers.serialize(
      object.validatorType,
      specifiedType: const FullType(String),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    ValidationRunDetail object, {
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
    required ValidationRunDetailBuilder result,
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
        case r'date_from':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.dateFrom = valueDes;
          break;
        case r'date_to':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.dateTo = valueDes;
          break;
        case r'engine_identity':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(JsonObject),
          ) as JsonObject;
          result.engineIdentity = valueDes;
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
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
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
        case r'report_json':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(JsonObject),
          ) as JsonObject?;
          if (valueDes == null) continue;
          result.reportJson = valueDes;
          break;
        case r'reused':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.reused = valueDes;
          break;
        case r'run_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.runId = valueDes;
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
        case r'validator_params':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(JsonObject),
          ) as JsonObject;
          result.validatorParams = valueDes;
          break;
        case r'validator_type':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.validatorType = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  ValidationRunDetail deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = ValidationRunDetailBuilder();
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
