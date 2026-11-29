//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/date.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'data_range.g.dart';

/// Profile data availability — always all-time, unaffected by days_limit.
///
/// Properties:
/// * [earliestDate]
/// * [latestDate]
@BuiltValue()
abstract class DataRange implements Built<DataRange, DataRangeBuilder> {
  @BuiltValueField(wireName: r'earliest_date')
  Date? get earliestDate;

  @BuiltValueField(wireName: r'latest_date')
  Date? get latestDate;

  DataRange._();

  factory DataRange([void updates(DataRangeBuilder b)]) = _$DataRange;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(DataRangeBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<DataRange> get serializer => _$DataRangeSerializer();
}

class _$DataRangeSerializer implements PrimitiveSerializer<DataRange> {
  @override
  final Iterable<Type> types = const [DataRange, _$DataRange];

  @override
  final String wireName = r'DataRange';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    DataRange object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.earliestDate != null) {
      yield r'earliest_date';
      yield serializers.serialize(
        object.earliestDate,
        specifiedType: const FullType.nullable(Date),
      );
    }
    if (object.latestDate != null) {
      yield r'latest_date';
      yield serializers.serialize(
        object.latestDate,
        specifiedType: const FullType.nullable(Date),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    DataRange object, {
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
    required DataRangeBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'earliest_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(Date),
          ) as Date?;
          if (valueDes == null) continue;
          result.earliestDate = valueDes;
          break;
        case r'latest_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(Date),
          ) as Date?;
          if (valueDes == null) continue;
          result.latestDate = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  DataRange deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = DataRangeBuilder();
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
