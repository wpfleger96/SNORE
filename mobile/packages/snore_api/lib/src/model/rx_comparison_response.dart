//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/rx_period_response.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'rx_comparison_response.g.dart';

/// RX period comparison result with best/worst indices.
///
/// Properties:
/// * [bestIndex]
/// * [periods]
/// * [worstIndex]
@BuiltValue()
abstract class RxComparisonResponse
    implements Built<RxComparisonResponse, RxComparisonResponseBuilder> {
  @BuiltValueField(wireName: r'best_index')
  int? get bestIndex;

  @BuiltValueField(wireName: r'periods')
  BuiltList<RxPeriodResponse> get periods;

  @BuiltValueField(wireName: r'worst_index')
  int? get worstIndex;

  RxComparisonResponse._();

  factory RxComparisonResponse([void updates(RxComparisonResponseBuilder b)]) =
      _$RxComparisonResponse;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(RxComparisonResponseBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<RxComparisonResponse> get serializer =>
      _$RxComparisonResponseSerializer();
}

class _$RxComparisonResponseSerializer
    implements PrimitiveSerializer<RxComparisonResponse> {
  @override
  final Iterable<Type> types = const [
    RxComparisonResponse,
    _$RxComparisonResponse
  ];

  @override
  final String wireName = r'RxComparisonResponse';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    RxComparisonResponse object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.bestIndex != null) {
      yield r'best_index';
      yield serializers.serialize(
        object.bestIndex,
        specifiedType: const FullType.nullable(int),
      );
    }
    yield r'periods';
    yield serializers.serialize(
      object.periods,
      specifiedType: const FullType(BuiltList, [FullType(RxPeriodResponse)]),
    );
    if (object.worstIndex != null) {
      yield r'worst_index';
      yield serializers.serialize(
        object.worstIndex,
        specifiedType: const FullType.nullable(int),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    RxComparisonResponse object, {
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
    required RxComparisonResponseBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'best_index':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.bestIndex = valueDes;
          break;
        case r'periods':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType(BuiltList, [FullType(RxPeriodResponse)]),
          ) as BuiltList<RxPeriodResponse>;
          result.periods.replace(valueDes);
          break;
        case r'worst_index':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.worstIndex = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  RxComparisonResponse deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = RxComparisonResponseBuilder();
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
