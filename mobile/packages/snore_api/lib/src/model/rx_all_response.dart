//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/rx_period_response.dart';
import 'package:snore_api/src/model/rx_changes_response.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'rx_all_response.g.dart';

/// Combined RX data derived from a single database query.
///
/// Properties:
/// * [bestIndex]
/// * [changes]
/// * [current]
/// * [history]
/// * [worstIndex]
@BuiltValue()
abstract class RxAllResponse
    implements Built<RxAllResponse, RxAllResponseBuilder> {
  @BuiltValueField(wireName: r'best_index')
  int? get bestIndex;

  @BuiltValueField(wireName: r'changes')
  RxChangesResponse get changes;

  @BuiltValueField(wireName: r'current')
  RxPeriodResponse? get current;

  @BuiltValueField(wireName: r'history')
  BuiltList<RxPeriodResponse> get history;

  @BuiltValueField(wireName: r'worst_index')
  int? get worstIndex;

  RxAllResponse._();

  factory RxAllResponse([void updates(RxAllResponseBuilder b)]) =
      _$RxAllResponse;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(RxAllResponseBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<RxAllResponse> get serializer =>
      _$RxAllResponseSerializer();
}

class _$RxAllResponseSerializer implements PrimitiveSerializer<RxAllResponse> {
  @override
  final Iterable<Type> types = const [RxAllResponse, _$RxAllResponse];

  @override
  final String wireName = r'RxAllResponse';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    RxAllResponse object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.bestIndex != null) {
      yield r'best_index';
      yield serializers.serialize(
        object.bestIndex,
        specifiedType: const FullType.nullable(int),
      );
    }
    yield r'changes';
    yield serializers.serialize(
      object.changes,
      specifiedType: const FullType(RxChangesResponse),
    );
    if (object.current != null) {
      yield r'current';
      yield serializers.serialize(
        object.current,
        specifiedType: const FullType.nullable(RxPeriodResponse),
      );
    }
    yield r'history';
    yield serializers.serialize(
      object.history,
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
    RxAllResponse object, {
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
    required RxAllResponseBuilder result,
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
        case r'changes':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(RxChangesResponse),
          ) as RxChangesResponse;
          result.changes.replace(valueDes);
          break;
        case r'current':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(RxPeriodResponse),
          ) as RxPeriodResponse?;
          if (valueDes == null) continue;
          result.current.replace(valueDes);
          break;
        case r'history':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType(BuiltList, [FullType(RxPeriodResponse)]),
          ) as BuiltList<RxPeriodResponse>;
          result.history.replace(valueDes);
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
  RxAllResponse deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = RxAllResponseBuilder();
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
