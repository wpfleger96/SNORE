//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/validation_run_status.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'validation_runs_list_response.g.dart';

/// ValidationRunsListResponse
///
/// Properties:
/// * [limit]
/// * [offset]
/// * [runs]
/// * [total]
@BuiltValue()
abstract class ValidationRunsListResponse
    implements
        Built<ValidationRunsListResponse, ValidationRunsListResponseBuilder> {
  @BuiltValueField(wireName: r'limit')
  int get limit;

  @BuiltValueField(wireName: r'offset')
  int get offset;

  @BuiltValueField(wireName: r'runs')
  BuiltList<ValidationRunStatus> get runs;

  @BuiltValueField(wireName: r'total')
  int get total;

  ValidationRunsListResponse._();

  factory ValidationRunsListResponse(
          [void updates(ValidationRunsListResponseBuilder b)]) =
      _$ValidationRunsListResponse;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(ValidationRunsListResponseBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<ValidationRunsListResponse> get serializer =>
      _$ValidationRunsListResponseSerializer();
}

class _$ValidationRunsListResponseSerializer
    implements PrimitiveSerializer<ValidationRunsListResponse> {
  @override
  final Iterable<Type> types = const [
    ValidationRunsListResponse,
    _$ValidationRunsListResponse
  ];

  @override
  final String wireName = r'ValidationRunsListResponse';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    ValidationRunsListResponse object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'limit';
    yield serializers.serialize(
      object.limit,
      specifiedType: const FullType(int),
    );
    yield r'offset';
    yield serializers.serialize(
      object.offset,
      specifiedType: const FullType(int),
    );
    yield r'runs';
    yield serializers.serialize(
      object.runs,
      specifiedType: const FullType(BuiltList, [FullType(ValidationRunStatus)]),
    );
    yield r'total';
    yield serializers.serialize(
      object.total,
      specifiedType: const FullType(int),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    ValidationRunsListResponse object, {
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
    required ValidationRunsListResponseBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'limit':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.limit = valueDes;
          break;
        case r'offset':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.offset = valueDes;
          break;
        case r'runs':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType(BuiltList, [FullType(ValidationRunStatus)]),
          ) as BuiltList<ValidationRunStatus>;
          result.runs.replace(valueDes);
          break;
        case r'total':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.total = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  ValidationRunsListResponse deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = ValidationRunsListResponseBuilder();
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
