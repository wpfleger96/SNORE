//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'time_at_pressure.g.dart';

/// OSCAR's Time at Pressure: mask-on time in each 0.2 cmH2O pressure bucket.  Columnar: entry ``i`` of every list is the bucket centred on ``pressures[i]``.
///
/// Properties:
/// * [epapSeconds]
/// * [eventCounts] - Per device-scored AHI event type with at least one event (OA, CA, CAA, MA, UA, H): how many were flagged while the pressure channel was in each bucket; one flagged in a recording gap or after the last sample is not counted
/// * [pressureSeconds] - Seconds the pressure channel behind pressure_median spent in each bucket, over the sessions that value covers; the first 10 s of each recording segment add nothing, as in OSCAR
/// * [pressures] - Bucket centres (cmH2O), ascending in 0.2 steps from the lowest to the highest bucket with time or events; a bucket holds its centre -0.1 up to +0.1
@BuiltValue()
abstract class TimeAtPressure
    implements Built<TimeAtPressure, TimeAtPressureBuilder> {
  @BuiltValueField(wireName: r'epap_seconds')
  BuiltList<num>? get epapSeconds;

  /// Per device-scored AHI event type with at least one event (OA, CA, CAA, MA, UA, H): how many were flagged while the pressure channel was in each bucket; one flagged in a recording gap or after the last sample is not counted
  @BuiltValueField(wireName: r'event_counts')
  BuiltMap<String, BuiltList<int>> get eventCounts;

  /// Seconds the pressure channel behind pressure_median spent in each bucket, over the sessions that value covers; the first 10 s of each recording segment add nothing, as in OSCAR
  @BuiltValueField(wireName: r'pressure_seconds')
  BuiltList<num> get pressureSeconds;

  /// Bucket centres (cmH2O), ascending in 0.2 steps from the lowest to the highest bucket with time or events; a bucket holds its centre -0.1 up to +0.1
  @BuiltValueField(wireName: r'pressures')
  BuiltList<num> get pressures;

  TimeAtPressure._();

  factory TimeAtPressure([void updates(TimeAtPressureBuilder b)]) =
      _$TimeAtPressure;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(TimeAtPressureBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<TimeAtPressure> get serializer =>
      _$TimeAtPressureSerializer();
}

class _$TimeAtPressureSerializer
    implements PrimitiveSerializer<TimeAtPressure> {
  @override
  final Iterable<Type> types = const [TimeAtPressure, _$TimeAtPressure];

  @override
  final String wireName = r'TimeAtPressure';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    TimeAtPressure object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.epapSeconds != null) {
      yield r'epap_seconds';
      yield serializers.serialize(
        object.epapSeconds,
        specifiedType: const FullType.nullable(BuiltList, [FullType(num)]),
      );
    }
    yield r'event_counts';
    yield serializers.serialize(
      object.eventCounts,
      specifiedType: const FullType(BuiltMap, [
        FullType(String),
        FullType(BuiltList, [FullType(int)])
      ]),
    );
    yield r'pressure_seconds';
    yield serializers.serialize(
      object.pressureSeconds,
      specifiedType: const FullType(BuiltList, [FullType(num)]),
    );
    yield r'pressures';
    yield serializers.serialize(
      object.pressures,
      specifiedType: const FullType(BuiltList, [FullType(num)]),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    TimeAtPressure object, {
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
    required TimeAtPressureBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'epap_seconds':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(BuiltList, [FullType(num)]),
          ) as BuiltList<num>?;
          if (valueDes == null) continue;
          result.epapSeconds.replace(valueDes);
          break;
        case r'event_counts':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltMap, [
              FullType(String),
              FullType(BuiltList, [FullType(int)])
            ]),
          ) as BuiltMap<String, BuiltList<int>>;
          result.eventCounts.replace(valueDes);
          break;
        case r'pressure_seconds':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(num)]),
          ) as BuiltList<num>;
          result.pressureSeconds.replace(valueDes);
          break;
        case r'pressures':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(num)]),
          ) as BuiltList<num>;
          result.pressures.replace(valueDes);
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  TimeAtPressure deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = TimeAtPressureBuilder();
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
