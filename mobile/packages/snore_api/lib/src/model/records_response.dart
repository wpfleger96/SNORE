//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/record_extremes.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'records_response.g.dart';

/// Best/worst days for ``GET /stats/records``.  Keys are omitted (not null) when no qualifying day (>= 1 h therapy) has the metric.
///
/// Properties:
/// * [ahi]
/// * [flowLimitation]
/// * [leak]
/// * [spo2Min]
/// * [therapyHours]
/// * [totalSleepHours]
@BuiltValue()
abstract class RecordsResponse
    implements Built<RecordsResponse, RecordsResponseBuilder> {
  @BuiltValueField(wireName: r'ahi')
  RecordExtremes? get ahi;

  @BuiltValueField(wireName: r'flow_limitation')
  RecordExtremes? get flowLimitation;

  @BuiltValueField(wireName: r'leak')
  RecordExtremes? get leak;

  @BuiltValueField(wireName: r'spo2_min')
  RecordExtremes? get spo2Min;

  @BuiltValueField(wireName: r'therapy_hours')
  RecordExtremes? get therapyHours;

  @BuiltValueField(wireName: r'total_sleep_hours')
  RecordExtremes? get totalSleepHours;

  RecordsResponse._();

  factory RecordsResponse([void updates(RecordsResponseBuilder b)]) =
      _$RecordsResponse;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(RecordsResponseBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<RecordsResponse> get serializer =>
      _$RecordsResponseSerializer();
}

class _$RecordsResponseSerializer
    implements PrimitiveSerializer<RecordsResponse> {
  @override
  final Iterable<Type> types = const [RecordsResponse, _$RecordsResponse];

  @override
  final String wireName = r'RecordsResponse';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    RecordsResponse object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.ahi != null) {
      yield r'ahi';
      yield serializers.serialize(
        object.ahi,
        specifiedType: const FullType.nullable(RecordExtremes),
      );
    }
    if (object.flowLimitation != null) {
      yield r'flow_limitation';
      yield serializers.serialize(
        object.flowLimitation,
        specifiedType: const FullType.nullable(RecordExtremes),
      );
    }
    if (object.leak != null) {
      yield r'leak';
      yield serializers.serialize(
        object.leak,
        specifiedType: const FullType.nullable(RecordExtremes),
      );
    }
    if (object.spo2Min != null) {
      yield r'spo2_min';
      yield serializers.serialize(
        object.spo2Min,
        specifiedType: const FullType.nullable(RecordExtremes),
      );
    }
    if (object.therapyHours != null) {
      yield r'therapy_hours';
      yield serializers.serialize(
        object.therapyHours,
        specifiedType: const FullType.nullable(RecordExtremes),
      );
    }
    if (object.totalSleepHours != null) {
      yield r'total_sleep_hours';
      yield serializers.serialize(
        object.totalSleepHours,
        specifiedType: const FullType.nullable(RecordExtremes),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    RecordsResponse object, {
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
    required RecordsResponseBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'ahi':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(RecordExtremes),
          ) as RecordExtremes?;
          if (valueDes == null) continue;
          result.ahi.replace(valueDes);
          break;
        case r'flow_limitation':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(RecordExtremes),
          ) as RecordExtremes?;
          if (valueDes == null) continue;
          result.flowLimitation.replace(valueDes);
          break;
        case r'leak':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(RecordExtremes),
          ) as RecordExtremes?;
          if (valueDes == null) continue;
          result.leak.replace(valueDes);
          break;
        case r'spo2_min':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(RecordExtremes),
          ) as RecordExtremes?;
          if (valueDes == null) continue;
          result.spo2Min.replace(valueDes);
          break;
        case r'therapy_hours':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(RecordExtremes),
          ) as RecordExtremes?;
          if (valueDes == null) continue;
          result.therapyHours.replace(valueDes);
          break;
        case r'total_sleep_hours':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(RecordExtremes),
          ) as RecordExtremes?;
          if (valueDes == null) continue;
          result.totalSleepHours.replace(valueDes);
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  RecordsResponse deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = RecordsResponseBuilder();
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
