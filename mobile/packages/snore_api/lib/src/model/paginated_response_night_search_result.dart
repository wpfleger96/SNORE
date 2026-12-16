//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/night_search_result.dart';
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'paginated_response_night_search_result.g.dart';

/// PaginatedResponseNightSearchResult
///
/// Properties:
/// * [items]
/// * [limit]
/// * [offset]
/// * [total]
@BuiltValue()
abstract class PaginatedResponseNightSearchResult
    implements
        Built<PaginatedResponseNightSearchResult,
            PaginatedResponseNightSearchResultBuilder> {
  @BuiltValueField(wireName: r'items')
  BuiltList<NightSearchResult> get items;

  @BuiltValueField(wireName: r'limit')
  int get limit;

  @BuiltValueField(wireName: r'offset')
  int get offset;

  @BuiltValueField(wireName: r'total')
  int get total;

  PaginatedResponseNightSearchResult._();

  factory PaginatedResponseNightSearchResult(
          [void updates(PaginatedResponseNightSearchResultBuilder b)]) =
      _$PaginatedResponseNightSearchResult;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(PaginatedResponseNightSearchResultBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<PaginatedResponseNightSearchResult> get serializer =>
      _$PaginatedResponseNightSearchResultSerializer();
}

class _$PaginatedResponseNightSearchResultSerializer
    implements PrimitiveSerializer<PaginatedResponseNightSearchResult> {
  @override
  final Iterable<Type> types = const [
    PaginatedResponseNightSearchResult,
    _$PaginatedResponseNightSearchResult
  ];

  @override
  final String wireName = r'PaginatedResponseNightSearchResult';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    PaginatedResponseNightSearchResult object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'items';
    yield serializers.serialize(
      object.items,
      specifiedType: const FullType(BuiltList, [FullType(NightSearchResult)]),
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
    PaginatedResponseNightSearchResult object, {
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
    required PaginatedResponseNightSearchResultBuilder result,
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
                const FullType(BuiltList, [FullType(NightSearchResult)]),
          ) as BuiltList<NightSearchResult>;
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
  PaginatedResponseNightSearchResult deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = PaginatedResponseNightSearchResultBuilder();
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
