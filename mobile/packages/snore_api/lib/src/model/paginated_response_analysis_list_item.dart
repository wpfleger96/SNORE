//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/analysis_list_item.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'paginated_response_analysis_list_item.g.dart';

/// PaginatedResponseAnalysisListItem
///
/// Properties:
/// * [items]
/// * [limit]
/// * [offset]
/// * [total]
@BuiltValue()
abstract class PaginatedResponseAnalysisListItem
    implements
        Built<PaginatedResponseAnalysisListItem,
            PaginatedResponseAnalysisListItemBuilder> {
  @BuiltValueField(wireName: r'items')
  BuiltList<AnalysisListItem> get items;

  @BuiltValueField(wireName: r'limit')
  int get limit;

  @BuiltValueField(wireName: r'offset')
  int get offset;

  @BuiltValueField(wireName: r'total')
  int get total;

  PaginatedResponseAnalysisListItem._();

  factory PaginatedResponseAnalysisListItem(
          [void updates(PaginatedResponseAnalysisListItemBuilder b)]) =
      _$PaginatedResponseAnalysisListItem;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(PaginatedResponseAnalysisListItemBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<PaginatedResponseAnalysisListItem> get serializer =>
      _$PaginatedResponseAnalysisListItemSerializer();
}

class _$PaginatedResponseAnalysisListItemSerializer
    implements PrimitiveSerializer<PaginatedResponseAnalysisListItem> {
  @override
  final Iterable<Type> types = const [
    PaginatedResponseAnalysisListItem,
    _$PaginatedResponseAnalysisListItem
  ];

  @override
  final String wireName = r'PaginatedResponseAnalysisListItem';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    PaginatedResponseAnalysisListItem object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'items';
    yield serializers.serialize(
      object.items,
      specifiedType: const FullType(BuiltList, [FullType(AnalysisListItem)]),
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
    PaginatedResponseAnalysisListItem object, {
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
    required PaginatedResponseAnalysisListItemBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'items':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType(BuiltList, [FullType(AnalysisListItem)]),
          ) as BuiltList<AnalysisListItem>;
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
  PaginatedResponseAnalysisListItem deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = PaginatedResponseAnalysisListItemBuilder();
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
