//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/json_object.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'trends_response.g.dart';

/// Per-period trend series for ``GET /stats/trends``.
///
/// Properties:
/// * [ahi]
/// * [bedtime]
/// * [bmi]
/// * [cai]
/// * [epap]
/// * [hi]
/// * [leak]
/// * [mv]
/// * [oai]
/// * [pressure]
/// * [pulse]
/// * [rera]
/// * [rr]
/// * [sleepEfficiency]
/// * [spo2]
/// * [timeInApnea]
/// * [totalSleepHours]
/// * [tv]
/// * [uai]
/// * [usage]
/// * [wakeTime]
/// * [weight]
@BuiltValue()
abstract class TrendsResponse
    implements Built<TrendsResponse, TrendsResponseBuilder> {
  @BuiltValueField(wireName: r'ahi')
  BuiltList<BuiltList<JsonObject?>> get ahi;

  @BuiltValueField(wireName: r'bedtime')
  BuiltList<BuiltList<JsonObject?>> get bedtime;

  @BuiltValueField(wireName: r'bmi')
  BuiltList<BuiltList<JsonObject?>>? get bmi;

  @BuiltValueField(wireName: r'cai')
  BuiltList<BuiltList<JsonObject?>> get cai;

  @BuiltValueField(wireName: r'epap')
  BuiltList<BuiltList<JsonObject?>> get epap;

  @BuiltValueField(wireName: r'hi')
  BuiltList<BuiltList<JsonObject?>> get hi;

  @BuiltValueField(wireName: r'leak')
  BuiltList<BuiltList<JsonObject?>> get leak;

  @BuiltValueField(wireName: r'mv')
  BuiltList<BuiltList<JsonObject?>> get mv;

  @BuiltValueField(wireName: r'oai')
  BuiltList<BuiltList<JsonObject?>> get oai;

  @BuiltValueField(wireName: r'pressure')
  BuiltList<BuiltList<JsonObject?>> get pressure;

  @BuiltValueField(wireName: r'pulse')
  BuiltList<BuiltList<JsonObject?>> get pulse;

  @BuiltValueField(wireName: r'rera')
  BuiltList<BuiltList<JsonObject?>> get rera;

  @BuiltValueField(wireName: r'rr')
  BuiltList<BuiltList<JsonObject?>> get rr;

  @BuiltValueField(wireName: r'sleep_efficiency')
  BuiltList<BuiltList<JsonObject?>>? get sleepEfficiency;

  @BuiltValueField(wireName: r'spo2')
  BuiltList<BuiltList<JsonObject?>> get spo2;

  @BuiltValueField(wireName: r'time_in_apnea')
  BuiltList<BuiltList<JsonObject?>> get timeInApnea;

  @BuiltValueField(wireName: r'total_sleep_hours')
  BuiltList<BuiltList<JsonObject?>>? get totalSleepHours;

  @BuiltValueField(wireName: r'tv')
  BuiltList<BuiltList<JsonObject?>> get tv;

  @BuiltValueField(wireName: r'uai')
  BuiltList<BuiltList<JsonObject?>> get uai;

  @BuiltValueField(wireName: r'usage')
  BuiltList<BuiltList<JsonObject?>> get usage;

  @BuiltValueField(wireName: r'wake_time')
  BuiltList<BuiltList<JsonObject?>> get wakeTime;

  @BuiltValueField(wireName: r'weight')
  BuiltList<BuiltList<JsonObject?>>? get weight;

  TrendsResponse._();

  factory TrendsResponse([void updates(TrendsResponseBuilder b)]) =
      _$TrendsResponse;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(TrendsResponseBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<TrendsResponse> get serializer =>
      _$TrendsResponseSerializer();
}

class _$TrendsResponseSerializer
    implements PrimitiveSerializer<TrendsResponse> {
  @override
  final Iterable<Type> types = const [TrendsResponse, _$TrendsResponse];

  @override
  final String wireName = r'TrendsResponse';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    TrendsResponse object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'ahi';
    yield serializers.serialize(
      object.ahi,
      specifiedType: const FullType(BuiltList, [
        FullType(BuiltList, [FullType.nullable(JsonObject)])
      ]),
    );
    yield r'bedtime';
    yield serializers.serialize(
      object.bedtime,
      specifiedType: const FullType(BuiltList, [
        FullType(BuiltList, [FullType.nullable(JsonObject)])
      ]),
    );
    if (object.bmi != null) {
      yield r'bmi';
      yield serializers.serialize(
        object.bmi,
        specifiedType: const FullType(BuiltList, [
          FullType(BuiltList, [FullType.nullable(JsonObject)])
        ]),
      );
    }
    yield r'cai';
    yield serializers.serialize(
      object.cai,
      specifiedType: const FullType(BuiltList, [
        FullType(BuiltList, [FullType.nullable(JsonObject)])
      ]),
    );
    yield r'epap';
    yield serializers.serialize(
      object.epap,
      specifiedType: const FullType(BuiltList, [
        FullType(BuiltList, [FullType.nullable(JsonObject)])
      ]),
    );
    yield r'hi';
    yield serializers.serialize(
      object.hi,
      specifiedType: const FullType(BuiltList, [
        FullType(BuiltList, [FullType.nullable(JsonObject)])
      ]),
    );
    yield r'leak';
    yield serializers.serialize(
      object.leak,
      specifiedType: const FullType(BuiltList, [
        FullType(BuiltList, [FullType.nullable(JsonObject)])
      ]),
    );
    yield r'mv';
    yield serializers.serialize(
      object.mv,
      specifiedType: const FullType(BuiltList, [
        FullType(BuiltList, [FullType.nullable(JsonObject)])
      ]),
    );
    yield r'oai';
    yield serializers.serialize(
      object.oai,
      specifiedType: const FullType(BuiltList, [
        FullType(BuiltList, [FullType.nullable(JsonObject)])
      ]),
    );
    yield r'pressure';
    yield serializers.serialize(
      object.pressure,
      specifiedType: const FullType(BuiltList, [
        FullType(BuiltList, [FullType.nullable(JsonObject)])
      ]),
    );
    yield r'pulse';
    yield serializers.serialize(
      object.pulse,
      specifiedType: const FullType(BuiltList, [
        FullType(BuiltList, [FullType.nullable(JsonObject)])
      ]),
    );
    yield r'rera';
    yield serializers.serialize(
      object.rera,
      specifiedType: const FullType(BuiltList, [
        FullType(BuiltList, [FullType.nullable(JsonObject)])
      ]),
    );
    yield r'rr';
    yield serializers.serialize(
      object.rr,
      specifiedType: const FullType(BuiltList, [
        FullType(BuiltList, [FullType.nullable(JsonObject)])
      ]),
    );
    if (object.sleepEfficiency != null) {
      yield r'sleep_efficiency';
      yield serializers.serialize(
        object.sleepEfficiency,
        specifiedType: const FullType(BuiltList, [
          FullType(BuiltList, [FullType.nullable(JsonObject)])
        ]),
      );
    }
    yield r'spo2';
    yield serializers.serialize(
      object.spo2,
      specifiedType: const FullType(BuiltList, [
        FullType(BuiltList, [FullType.nullable(JsonObject)])
      ]),
    );
    yield r'time_in_apnea';
    yield serializers.serialize(
      object.timeInApnea,
      specifiedType: const FullType(BuiltList, [
        FullType(BuiltList, [FullType.nullable(JsonObject)])
      ]),
    );
    if (object.totalSleepHours != null) {
      yield r'total_sleep_hours';
      yield serializers.serialize(
        object.totalSleepHours,
        specifiedType: const FullType(BuiltList, [
          FullType(BuiltList, [FullType.nullable(JsonObject)])
        ]),
      );
    }
    yield r'tv';
    yield serializers.serialize(
      object.tv,
      specifiedType: const FullType(BuiltList, [
        FullType(BuiltList, [FullType.nullable(JsonObject)])
      ]),
    );
    yield r'uai';
    yield serializers.serialize(
      object.uai,
      specifiedType: const FullType(BuiltList, [
        FullType(BuiltList, [FullType.nullable(JsonObject)])
      ]),
    );
    yield r'usage';
    yield serializers.serialize(
      object.usage,
      specifiedType: const FullType(BuiltList, [
        FullType(BuiltList, [FullType.nullable(JsonObject)])
      ]),
    );
    yield r'wake_time';
    yield serializers.serialize(
      object.wakeTime,
      specifiedType: const FullType(BuiltList, [
        FullType(BuiltList, [FullType.nullable(JsonObject)])
      ]),
    );
    if (object.weight != null) {
      yield r'weight';
      yield serializers.serialize(
        object.weight,
        specifiedType: const FullType(BuiltList, [
          FullType(BuiltList, [FullType.nullable(JsonObject)])
        ]),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    TrendsResponse object, {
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
    required TrendsResponseBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'ahi':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [
              FullType(BuiltList, [FullType.nullable(JsonObject)])
            ]),
          ) as BuiltList<BuiltList<JsonObject?>>;
          result.ahi.replace(valueDes);
          break;
        case r'bedtime':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [
              FullType(BuiltList, [FullType.nullable(JsonObject)])
            ]),
          ) as BuiltList<BuiltList<JsonObject?>>;
          result.bedtime.replace(valueDes);
          break;
        case r'bmi':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [
              FullType(BuiltList, [FullType.nullable(JsonObject)])
            ]),
          ) as BuiltList<BuiltList<JsonObject?>>;
          result.bmi.replace(valueDes);
          break;
        case r'cai':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [
              FullType(BuiltList, [FullType.nullable(JsonObject)])
            ]),
          ) as BuiltList<BuiltList<JsonObject?>>;
          result.cai.replace(valueDes);
          break;
        case r'epap':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [
              FullType(BuiltList, [FullType.nullable(JsonObject)])
            ]),
          ) as BuiltList<BuiltList<JsonObject?>>;
          result.epap.replace(valueDes);
          break;
        case r'hi':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [
              FullType(BuiltList, [FullType.nullable(JsonObject)])
            ]),
          ) as BuiltList<BuiltList<JsonObject?>>;
          result.hi.replace(valueDes);
          break;
        case r'leak':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [
              FullType(BuiltList, [FullType.nullable(JsonObject)])
            ]),
          ) as BuiltList<BuiltList<JsonObject?>>;
          result.leak.replace(valueDes);
          break;
        case r'mv':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [
              FullType(BuiltList, [FullType.nullable(JsonObject)])
            ]),
          ) as BuiltList<BuiltList<JsonObject?>>;
          result.mv.replace(valueDes);
          break;
        case r'oai':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [
              FullType(BuiltList, [FullType.nullable(JsonObject)])
            ]),
          ) as BuiltList<BuiltList<JsonObject?>>;
          result.oai.replace(valueDes);
          break;
        case r'pressure':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [
              FullType(BuiltList, [FullType.nullable(JsonObject)])
            ]),
          ) as BuiltList<BuiltList<JsonObject?>>;
          result.pressure.replace(valueDes);
          break;
        case r'pulse':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [
              FullType(BuiltList, [FullType.nullable(JsonObject)])
            ]),
          ) as BuiltList<BuiltList<JsonObject?>>;
          result.pulse.replace(valueDes);
          break;
        case r'rera':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [
              FullType(BuiltList, [FullType.nullable(JsonObject)])
            ]),
          ) as BuiltList<BuiltList<JsonObject?>>;
          result.rera.replace(valueDes);
          break;
        case r'rr':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [
              FullType(BuiltList, [FullType.nullable(JsonObject)])
            ]),
          ) as BuiltList<BuiltList<JsonObject?>>;
          result.rr.replace(valueDes);
          break;
        case r'sleep_efficiency':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [
              FullType(BuiltList, [FullType.nullable(JsonObject)])
            ]),
          ) as BuiltList<BuiltList<JsonObject?>>;
          result.sleepEfficiency.replace(valueDes);
          break;
        case r'spo2':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [
              FullType(BuiltList, [FullType.nullable(JsonObject)])
            ]),
          ) as BuiltList<BuiltList<JsonObject?>>;
          result.spo2.replace(valueDes);
          break;
        case r'time_in_apnea':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [
              FullType(BuiltList, [FullType.nullable(JsonObject)])
            ]),
          ) as BuiltList<BuiltList<JsonObject?>>;
          result.timeInApnea.replace(valueDes);
          break;
        case r'total_sleep_hours':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [
              FullType(BuiltList, [FullType.nullable(JsonObject)])
            ]),
          ) as BuiltList<BuiltList<JsonObject?>>;
          result.totalSleepHours.replace(valueDes);
          break;
        case r'tv':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [
              FullType(BuiltList, [FullType.nullable(JsonObject)])
            ]),
          ) as BuiltList<BuiltList<JsonObject?>>;
          result.tv.replace(valueDes);
          break;
        case r'uai':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [
              FullType(BuiltList, [FullType.nullable(JsonObject)])
            ]),
          ) as BuiltList<BuiltList<JsonObject?>>;
          result.uai.replace(valueDes);
          break;
        case r'usage':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [
              FullType(BuiltList, [FullType.nullable(JsonObject)])
            ]),
          ) as BuiltList<BuiltList<JsonObject?>>;
          result.usage.replace(valueDes);
          break;
        case r'wake_time':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [
              FullType(BuiltList, [FullType.nullable(JsonObject)])
            ]),
          ) as BuiltList<BuiltList<JsonObject?>>;
          result.wakeTime.replace(valueDes);
          break;
        case r'weight':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [
              FullType(BuiltList, [FullType.nullable(JsonObject)])
            ]),
          ) as BuiltList<BuiltList<JsonObject?>>;
          result.weight.replace(valueDes);
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  TrendsResponse deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = TrendsResponseBuilder();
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
