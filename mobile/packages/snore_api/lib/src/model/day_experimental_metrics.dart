//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/date.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'day_experimental_metrics.g.dart';

/// Nightly FL / RERA-proxy metrics, sourced read-time from BreathService.  Each metric carries a ``*_reason`` companion because null here is ambiguous (\"analysis not run\" versus a genuine zero), mirroring the MCP null-with-reason convention.  An ordinary un-analyzed night (sessions present, none with an OK analysis) is null with \"not_available\"; a lookup failure (no sessions for the device, breath-table DB error, device resolution declining) or a night with every session disabled is null with \"analysis_not_run\".
///
/// Properties:
/// * [date]
/// * [flClassGe4Pct]
/// * [flClassGe4PctReason]
/// * [reraCount]
/// * [reraCountReason]
/// * [reraIndex]
/// * [reraIndexReason]
@BuiltValue()
abstract class DayExperimentalMetrics
    implements Built<DayExperimentalMetrics, DayExperimentalMetricsBuilder> {
  @BuiltValueField(wireName: r'date')
  Date get date;

  @BuiltValueField(wireName: r'fl_class_ge4_pct')
  num? get flClassGe4Pct;

  @BuiltValueField(wireName: r'fl_class_ge4_pct_reason')
  String? get flClassGe4PctReason;

  @BuiltValueField(wireName: r'rera_count')
  int? get reraCount;

  @BuiltValueField(wireName: r'rera_count_reason')
  String? get reraCountReason;

  @BuiltValueField(wireName: r'rera_index')
  num? get reraIndex;

  @BuiltValueField(wireName: r'rera_index_reason')
  String? get reraIndexReason;

  DayExperimentalMetrics._();

  factory DayExperimentalMetrics(
          [void updates(DayExperimentalMetricsBuilder b)]) =
      _$DayExperimentalMetrics;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(DayExperimentalMetricsBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<DayExperimentalMetrics> get serializer =>
      _$DayExperimentalMetricsSerializer();
}

class _$DayExperimentalMetricsSerializer
    implements PrimitiveSerializer<DayExperimentalMetrics> {
  @override
  final Iterable<Type> types = const [
    DayExperimentalMetrics,
    _$DayExperimentalMetrics
  ];

  @override
  final String wireName = r'DayExperimentalMetrics';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    DayExperimentalMetrics object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'date';
    yield serializers.serialize(
      object.date,
      specifiedType: const FullType(Date),
    );
    if (object.flClassGe4Pct != null) {
      yield r'fl_class_ge4_pct';
      yield serializers.serialize(
        object.flClassGe4Pct,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.flClassGe4PctReason != null) {
      yield r'fl_class_ge4_pct_reason';
      yield serializers.serialize(
        object.flClassGe4PctReason,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.reraCount != null) {
      yield r'rera_count';
      yield serializers.serialize(
        object.reraCount,
        specifiedType: const FullType.nullable(int),
      );
    }
    if (object.reraCountReason != null) {
      yield r'rera_count_reason';
      yield serializers.serialize(
        object.reraCountReason,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.reraIndex != null) {
      yield r'rera_index';
      yield serializers.serialize(
        object.reraIndex,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.reraIndexReason != null) {
      yield r'rera_index_reason';
      yield serializers.serialize(
        object.reraIndexReason,
        specifiedType: const FullType.nullable(String),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    DayExperimentalMetrics object, {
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
    required DayExperimentalMetricsBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(Date),
          ) as Date;
          result.date = valueDes;
          break;
        case r'fl_class_ge4_pct':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.flClassGe4Pct = valueDes;
          break;
        case r'fl_class_ge4_pct_reason':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.flClassGe4PctReason = valueDes;
          break;
        case r'rera_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.reraCount = valueDes;
          break;
        case r'rera_count_reason':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.reraCountReason = valueDes;
          break;
        case r'rera_index':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.reraIndex = valueDes;
          break;
        case r'rera_index_reason':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.reraIndexReason = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  DayExperimentalMetrics deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = DayExperimentalMetricsBuilder();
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
