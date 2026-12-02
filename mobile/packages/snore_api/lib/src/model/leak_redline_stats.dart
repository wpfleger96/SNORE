//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/large_leak_span.dart';
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'leak_redline_stats.g.dart';

/// OSCAR's leak redline views of the stored leak channel (24 L/min).  Every field covers the same sessions: those of the parent response with at least one valid leak sample.
///
/// Properties:
/// * [largeLeakPct]
/// * [largeLeakSpanCount] - Number of Large Leak spans, listed or not
/// * [largeLeakSpans] - Stretches of leak at or above 24 L/min, ascending by start; a span never crosses a recording gap. At most 500 are listed: when large_leak_span_count is higher, these are the longest
/// * [leakAbove24Pct] - Percent of the pooled valid leak samples at or above 24 L/min (to 0.1). OSCAR's time over the leak redline is time-weighted over the day's hours, so the two agree only approximately
@BuiltValue()
abstract class LeakRedlineStats
    implements Built<LeakRedlineStats, LeakRedlineStatsBuilder> {
  @BuiltValueField(wireName: r'large_leak_pct')
  num? get largeLeakPct;

  /// Number of Large Leak spans, listed or not
  @BuiltValueField(wireName: r'large_leak_span_count')
  int get largeLeakSpanCount;

  /// Stretches of leak at or above 24 L/min, ascending by start; a span never crosses a recording gap. At most 500 are listed: when large_leak_span_count is higher, these are the longest
  @BuiltValueField(wireName: r'large_leak_spans')
  BuiltList<LargeLeakSpan> get largeLeakSpans;

  /// Percent of the pooled valid leak samples at or above 24 L/min (to 0.1). OSCAR's time over the leak redline is time-weighted over the day's hours, so the two agree only approximately
  @BuiltValueField(wireName: r'leak_above_24_pct')
  num get leakAbove24Pct;

  LeakRedlineStats._();

  factory LeakRedlineStats([void updates(LeakRedlineStatsBuilder b)]) =
      _$LeakRedlineStats;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(LeakRedlineStatsBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<LeakRedlineStats> get serializer =>
      _$LeakRedlineStatsSerializer();
}

class _$LeakRedlineStatsSerializer
    implements PrimitiveSerializer<LeakRedlineStats> {
  @override
  final Iterable<Type> types = const [LeakRedlineStats, _$LeakRedlineStats];

  @override
  final String wireName = r'LeakRedlineStats';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    LeakRedlineStats object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.largeLeakPct != null) {
      yield r'large_leak_pct';
      yield serializers.serialize(
        object.largeLeakPct,
        specifiedType: const FullType.nullable(num),
      );
    }
    yield r'large_leak_span_count';
    yield serializers.serialize(
      object.largeLeakSpanCount,
      specifiedType: const FullType(int),
    );
    yield r'large_leak_spans';
    yield serializers.serialize(
      object.largeLeakSpans,
      specifiedType: const FullType(BuiltList, [FullType(LargeLeakSpan)]),
    );
    yield r'leak_above_24_pct';
    yield serializers.serialize(
      object.leakAbove24Pct,
      specifiedType: const FullType(num),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    LeakRedlineStats object, {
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
    required LeakRedlineStatsBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'large_leak_pct':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.largeLeakPct = valueDes;
          break;
        case r'large_leak_span_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.largeLeakSpanCount = valueDes;
          break;
        case r'large_leak_spans':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(LargeLeakSpan)]),
          ) as BuiltList<LargeLeakSpan>;
          result.largeLeakSpans.replace(valueDes);
          break;
        case r'leak_above_24_pct':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.leakAbove24Pct = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  LeakRedlineStats deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = LeakRedlineStatsBuilder();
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
