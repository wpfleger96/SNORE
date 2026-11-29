//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/date.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'health_sample_read.g.dart';

/// Single Apple Health sample (sleep stage or quantity record).
///
/// Properties:
/// * [endTime]
/// * [id]
/// * [nightDate]
/// * [recordType]
/// * [sourceName]
/// * [startTime]
/// * [unit]
/// * [valueNum]
/// * [valueText]
@BuiltValue()
abstract class HealthSampleRead
    implements Built<HealthSampleRead, HealthSampleReadBuilder> {
  @BuiltValueField(wireName: r'end_time')
  DateTime get endTime;

  @BuiltValueField(wireName: r'id')
  int get id;

  @BuiltValueField(wireName: r'night_date')
  Date get nightDate;

  @BuiltValueField(wireName: r'record_type')
  String get recordType;

  @BuiltValueField(wireName: r'source_name')
  String get sourceName;

  @BuiltValueField(wireName: r'start_time')
  DateTime get startTime;

  @BuiltValueField(wireName: r'unit')
  String? get unit;

  @BuiltValueField(wireName: r'value_num')
  num? get valueNum;

  @BuiltValueField(wireName: r'value_text')
  String? get valueText;

  HealthSampleRead._();

  factory HealthSampleRead([void updates(HealthSampleReadBuilder b)]) =
      _$HealthSampleRead;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(HealthSampleReadBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<HealthSampleRead> get serializer =>
      _$HealthSampleReadSerializer();
}

class _$HealthSampleReadSerializer
    implements PrimitiveSerializer<HealthSampleRead> {
  @override
  final Iterable<Type> types = const [HealthSampleRead, _$HealthSampleRead];

  @override
  final String wireName = r'HealthSampleRead';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    HealthSampleRead object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'end_time';
    yield serializers.serialize(
      object.endTime,
      specifiedType: const FullType(DateTime),
    );
    yield r'id';
    yield serializers.serialize(
      object.id,
      specifiedType: const FullType(int),
    );
    yield r'night_date';
    yield serializers.serialize(
      object.nightDate,
      specifiedType: const FullType(Date),
    );
    yield r'record_type';
    yield serializers.serialize(
      object.recordType,
      specifiedType: const FullType(String),
    );
    yield r'source_name';
    yield serializers.serialize(
      object.sourceName,
      specifiedType: const FullType(String),
    );
    yield r'start_time';
    yield serializers.serialize(
      object.startTime,
      specifiedType: const FullType(DateTime),
    );
    if (object.unit != null) {
      yield r'unit';
      yield serializers.serialize(
        object.unit,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.valueNum != null) {
      yield r'value_num';
      yield serializers.serialize(
        object.valueNum,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.valueText != null) {
      yield r'value_text';
      yield serializers.serialize(
        object.valueText,
        specifiedType: const FullType.nullable(String),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    HealthSampleRead object, {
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
    required HealthSampleReadBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'end_time':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(DateTime),
          ) as DateTime;
          result.endTime = valueDes;
          break;
        case r'id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.id = valueDes;
          break;
        case r'night_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(Date),
          ) as Date;
          result.nightDate = valueDes;
          break;
        case r'record_type':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.recordType = valueDes;
          break;
        case r'source_name':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.sourceName = valueDes;
          break;
        case r'start_time':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(DateTime),
          ) as DateTime;
          result.startTime = valueDes;
          break;
        case r'unit':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.unit = valueDes;
          break;
        case r'value_num':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.valueNum = valueDes;
          break;
        case r'value_text':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.valueText = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  HealthSampleRead deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = HealthSampleReadBuilder();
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
