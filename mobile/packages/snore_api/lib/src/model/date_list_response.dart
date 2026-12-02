//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/date.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'date_list_response.g.dart';

/// DateListResponse
///
/// Properties:
/// * [dates]
@BuiltValue()
abstract class DateListResponse
    implements Built<DateListResponse, DateListResponseBuilder> {
  @BuiltValueField(wireName: r'dates')
  BuiltList<Date> get dates;

  DateListResponse._();

  factory DateListResponse([void updates(DateListResponseBuilder b)]) =
      _$DateListResponse;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(DateListResponseBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<DateListResponse> get serializer =>
      _$DateListResponseSerializer();
}

class _$DateListResponseSerializer
    implements PrimitiveSerializer<DateListResponse> {
  @override
  final Iterable<Type> types = const [DateListResponse, _$DateListResponse];

  @override
  final String wireName = r'DateListResponse';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    DateListResponse object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'dates';
    yield serializers.serialize(
      object.dates,
      specifiedType: const FullType(BuiltList, [FullType(Date)]),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    DateListResponse object, {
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
    required DateListResponseBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'dates':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(Date)]),
          ) as BuiltList<Date>;
          result.dates.replace(valueDes);
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  DateListResponse deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = DateListResponseBuilder();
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
