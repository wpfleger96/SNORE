//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/day_list_item.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'paginated_response_day_list_item.g.dart';

/// PaginatedResponseDayListItem
///
/// Properties:
/// * [items]
/// * [limit]
/// * [offset]
/// * [total]
@BuiltValue()
abstract class PaginatedResponseDayListItem
    implements
        Built<PaginatedResponseDayListItem,
            PaginatedResponseDayListItemBuilder> {
  @BuiltValueField(wireName: r'items')
  BuiltList<DayListItem> get items;

  @BuiltValueField(wireName: r'limit')
  int get limit;

  @BuiltValueField(wireName: r'offset')
  int get offset;

  @BuiltValueField(wireName: r'total')
  int get total;

  PaginatedResponseDayListItem._();

  factory PaginatedResponseDayListItem(
          [void updates(PaginatedResponseDayListItemBuilder b)]) =
      _$PaginatedResponseDayListItem;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(PaginatedResponseDayListItemBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<PaginatedResponseDayListItem> get serializer =>
      _$PaginatedResponseDayListItemSerializer();
}

class _$PaginatedResponseDayListItemSerializer
    implements PrimitiveSerializer<PaginatedResponseDayListItem> {
  @override
  final Iterable<Type> types = const [
    PaginatedResponseDayListItem,
    _$PaginatedResponseDayListItem
  ];

  @override
  final String wireName = r'PaginatedResponseDayListItem';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    PaginatedResponseDayListItem object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'items';
    yield serializers.serialize(
      object.items,
      specifiedType: const FullType(BuiltList, [FullType(DayListItem)]),
    );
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
    yield r'total';
    yield serializers.serialize(
      object.total,
      specifiedType: const FullType(int),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    PaginatedResponseDayListItem object, {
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
    required PaginatedResponseDayListItemBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'items':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(DayListItem)]),
          ) as BuiltList<DayListItem>;
          result.items.replace(valueDes);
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
  PaginatedResponseDayListItem deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = PaginatedResponseDayListItemBuilder();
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
