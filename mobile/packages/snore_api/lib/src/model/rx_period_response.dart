//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/date.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'rx_period_response.g.dart';

/// Single therapy prescription period with aggregated stats.
///
/// Properties:
/// * [avgAhi]
/// * [avgHours]
/// * [avgLeak]
/// * [daysCount]
/// * [deviceId]
/// * [deviceName]
/// * [endDate]
/// * [medianAhi]
/// * [settings]
/// * [startDate]
/// * [totalHours] - Total therapy hours
@BuiltValue()
abstract class RxPeriodResponse
    implements Built<RxPeriodResponse, RxPeriodResponseBuilder> {
  @BuiltValueField(wireName: r'avg_ahi')
  num? get avgAhi;

  @BuiltValueField(wireName: r'avg_hours')
  num? get avgHours;

  @BuiltValueField(wireName: r'avg_leak')
  num? get avgLeak;

  @BuiltValueField(wireName: r'days_count')
  int get daysCount;

  @BuiltValueField(wireName: r'device_id')
  int? get deviceId;

  @BuiltValueField(wireName: r'device_name')
  String? get deviceName;

  @BuiltValueField(wireName: r'end_date')
  Date get endDate;

  @BuiltValueField(wireName: r'median_ahi')
  num? get medianAhi;

  @BuiltValueField(wireName: r'settings')
  BuiltMap<String, String> get settings;

  @BuiltValueField(wireName: r'start_date')
  Date get startDate;

  /// Total therapy hours
  @BuiltValueField(wireName: r'total_hours')
  num? get totalHours;

  RxPeriodResponse._();

  factory RxPeriodResponse([void updates(RxPeriodResponseBuilder b)]) =
      _$RxPeriodResponse;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(RxPeriodResponseBuilder b) => b..totalHours = 0.0;

  @BuiltValueSerializer(custom: true)
  static Serializer<RxPeriodResponse> get serializer =>
      _$RxPeriodResponseSerializer();
}

class _$RxPeriodResponseSerializer
    implements PrimitiveSerializer<RxPeriodResponse> {
  @override
  final Iterable<Type> types = const [RxPeriodResponse, _$RxPeriodResponse];

  @override
  final String wireName = r'RxPeriodResponse';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    RxPeriodResponse object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.avgAhi != null) {
      yield r'avg_ahi';
      yield serializers.serialize(
        object.avgAhi,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.avgHours != null) {
      yield r'avg_hours';
      yield serializers.serialize(
        object.avgHours,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.avgLeak != null) {
      yield r'avg_leak';
      yield serializers.serialize(
        object.avgLeak,
        specifiedType: const FullType.nullable(num),
      );
    }
    yield r'days_count';
    yield serializers.serialize(
      object.daysCount,
      specifiedType: const FullType(int),
    );
    if (object.deviceId != null) {
      yield r'device_id';
      yield serializers.serialize(
        object.deviceId,
        specifiedType: const FullType.nullable(int),
      );
    }
    if (object.deviceName != null) {
      yield r'device_name';
      yield serializers.serialize(
        object.deviceName,
        specifiedType: const FullType.nullable(String),
      );
    }
    yield r'end_date';
    yield serializers.serialize(
      object.endDate,
      specifiedType: const FullType(Date),
    );
    if (object.medianAhi != null) {
      yield r'median_ahi';
      yield serializers.serialize(
        object.medianAhi,
        specifiedType: const FullType.nullable(num),
      );
    }
    yield r'settings';
    yield serializers.serialize(
      object.settings,
      specifiedType:
          const FullType(BuiltMap, [FullType(String), FullType(String)]),
    );
    yield r'start_date';
    yield serializers.serialize(
      object.startDate,
      specifiedType: const FullType(Date),
    );
    if (object.totalHours != null) {
      yield r'total_hours';
      yield serializers.serialize(
        object.totalHours,
        specifiedType: const FullType(num),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    RxPeriodResponse object, {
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
    required RxPeriodResponseBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'avg_ahi':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgAhi = valueDes;
          break;
        case r'avg_hours':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgHours = valueDes;
          break;
        case r'avg_leak':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgLeak = valueDes;
          break;
        case r'days_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.daysCount = valueDes;
          break;
        case r'device_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.deviceId = valueDes;
          break;
        case r'device_name':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.deviceName = valueDes;
          break;
        case r'end_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(Date),
          ) as Date;
          result.endDate = valueDes;
          break;
        case r'median_ahi':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.medianAhi = valueDes;
          break;
        case r'settings':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType(BuiltMap, [FullType(String), FullType(String)]),
          ) as BuiltMap<String, String>;
          result.settings.replace(valueDes);
          break;
        case r'start_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(Date),
          ) as Date;
          result.startDate = valueDes;
          break;
        case r'total_hours':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.totalHours = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  RxPeriodResponse deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = RxPeriodResponseBuilder();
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
