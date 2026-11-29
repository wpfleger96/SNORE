//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/health_night_summary_read.dart';
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'paginated_response_health_night_summary_read.g.dart';

/// PaginatedResponseHealthNightSummaryRead
///
/// Properties:
/// * [items]
/// * [limit]
/// * [offset]
/// * [total]
@BuiltValue()
abstract class PaginatedResponseHealthNightSummaryRead
    implements
        Built<PaginatedResponseHealthNightSummaryRead,
            PaginatedResponseHealthNightSummaryReadBuilder> {
  @BuiltValueField(wireName: r'items')
  BuiltList<HealthNightSummaryRead> get items;

  @BuiltValueField(wireName: r'limit')
  int get limit;

  @BuiltValueField(wireName: r'offset')
  int get offset;

  @BuiltValueField(wireName: r'total')
  int get total;

  PaginatedResponseHealthNightSummaryRead._();

  factory PaginatedResponseHealthNightSummaryRead(
          [void updates(PaginatedResponseHealthNightSummaryReadBuilder b)]) =
      _$PaginatedResponseHealthNightSummaryRead;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(PaginatedResponseHealthNightSummaryReadBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<PaginatedResponseHealthNightSummaryRead> get serializer =>
      _$PaginatedResponseHealthNightSummaryReadSerializer();
}

class _$PaginatedResponseHealthNightSummaryReadSerializer
    implements PrimitiveSerializer<PaginatedResponseHealthNightSummaryRead> {
  @override
  final Iterable<Type> types = const [
    PaginatedResponseHealthNightSummaryRead,
    _$PaginatedResponseHealthNightSummaryRead
  ];

  @override
  final String wireName = r'PaginatedResponseHealthNightSummaryRead';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    PaginatedResponseHealthNightSummaryRead object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'items';
    yield serializers.serialize(
      object.items,
      specifiedType:
          const FullType(BuiltList, [FullType(HealthNightSummaryRead)]),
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
    PaginatedResponseHealthNightSummaryRead object, {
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
    required PaginatedResponseHealthNightSummaryReadBuilder result,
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
                const FullType(BuiltList, [FullType(HealthNightSummaryRead)]),
          ) as BuiltList<HealthNightSummaryRead>;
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
  PaginatedResponseHealthNightSummaryRead deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = PaginatedResponseHealthNightSummaryReadBuilder();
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
