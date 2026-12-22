//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/date.dart';
import 'package:snore_api/src/model/day_search_request_conditions_inner.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'day_search_request.g.dart';

/// Nights must meet every condition; numbers are in metric units.
///
/// Properties:
/// * [conditions]
/// * [fromDate]
/// * [limit]
/// * [offset]
/// * [toDate]
@BuiltValue()
abstract class DaySearchRequest
    implements Built<DaySearchRequest, DaySearchRequestBuilder> {
  @BuiltValueField(wireName: r'conditions')
  BuiltList<DaySearchRequestConditionsInner> get conditions;

  @BuiltValueField(wireName: r'from_date')
  Date? get fromDate;

  @BuiltValueField(wireName: r'limit')
  int? get limit;

  @BuiltValueField(wireName: r'offset')
  int? get offset;

  @BuiltValueField(wireName: r'to_date')
  Date? get toDate;

  DaySearchRequest._();

  factory DaySearchRequest([void updates(DaySearchRequestBuilder b)]) =
      _$DaySearchRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(DaySearchRequestBuilder b) => b
    ..limit = 20
    ..offset = 0;

  @BuiltValueSerializer(custom: true)
  static Serializer<DaySearchRequest> get serializer =>
      _$DaySearchRequestSerializer();
}

class _$DaySearchRequestSerializer
    implements PrimitiveSerializer<DaySearchRequest> {
  @override
  final Iterable<Type> types = const [DaySearchRequest, _$DaySearchRequest];

  @override
  final String wireName = r'DaySearchRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    DaySearchRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'conditions';
    yield serializers.serialize(
      object.conditions,
      specifiedType: const FullType(
          BuiltList, [FullType(DaySearchRequestConditionsInner)]),
    );
    if (object.fromDate != null) {
      yield r'from_date';
      yield serializers.serialize(
        object.fromDate,
        specifiedType: const FullType.nullable(Date),
      );
    }
    if (object.limit != null) {
      yield r'limit';
      yield serializers.serialize(
        object.limit,
        specifiedType: const FullType(int),
      );
    }
    if (object.offset != null) {
      yield r'offset';
      yield serializers.serialize(
        object.offset,
        specifiedType: const FullType(int),
      );
    }
    if (object.toDate != null) {
      yield r'to_date';
      yield serializers.serialize(
        object.toDate,
        specifiedType: const FullType.nullable(Date),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    DaySearchRequest object, {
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
    required DaySearchRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'conditions':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(
                BuiltList, [FullType(DaySearchRequestConditionsInner)]),
          ) as BuiltList<DaySearchRequestConditionsInner>;
          result.conditions.replace(valueDes);
          break;
        case r'from_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(Date),
          ) as Date?;
          if (valueDes == null) continue;
          result.fromDate = valueDes;
          break;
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
        case r'to_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(Date),
          ) as Date?;
          if (valueDes == null) continue;
          result.toDate = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  DaySearchRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = DaySearchRequestBuilder();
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
