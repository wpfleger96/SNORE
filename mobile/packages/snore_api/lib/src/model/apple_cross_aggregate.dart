//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/pair_correlation.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'apple_cross_aggregate.g.dart';

/// Aggregate coverage counters and the four cross-source correlations.  The skip counters below are independent axes over the same nights, not a partition: the SNORE-side counters (``n_analysis_not_run``, ``n_analysis_stale``, ``n_device_ambiguous``) classify why a night's SNORE indices are unusable, while the Apple-side ``n_skipped_no_apple_bd`` counts nights lacking an Apple breathing-disturbance value.  A single night can be counted on both axes, so the counters must not be summed.
///
/// Properties:
/// * [flVsAppleBd] - fl_class_ge4_pct vs Apple breathing disturbances
/// * [flVsSleepEfficiency] - fl_class_ge4_pct vs Apple sleep_efficiency_pct
/// * [nAnalysisNotRun] - Nights skipped: SNORE analysis never ran
/// * [nAnalysisStale] - Nights skipped: SNORE analysis stale / version-mismatched
/// * [nDeviceAmbiguous] - Nights skipped: multiple devices, no device_id pinned
/// * [nSkippedNoAppleBd] - Nights with no Apple breathing-disturbance value (an independent axis from the SNORE-side skip counters; do not sum)
/// * [nWithAppleBd] - Nights carrying an Apple breathing-disturbance value
/// * [reraVsAppleBd] - rera_index vs Apple breathing disturbances
/// * [reraVsAwakeSeconds] - rera_index vs Apple awake_seconds (fragmentation)
/// * [totalNights] - Nights carrying SNORE sessions in range (resolved + device-ambiguous)
@BuiltValue()
abstract class AppleCrossAggregate
    implements Built<AppleCrossAggregate, AppleCrossAggregateBuilder> {
  /// fl_class_ge4_pct vs Apple breathing disturbances
  @BuiltValueField(wireName: r'fl_vs_apple_bd')
  PairCorrelation get flVsAppleBd;

  /// fl_class_ge4_pct vs Apple sleep_efficiency_pct
  @BuiltValueField(wireName: r'fl_vs_sleep_efficiency')
  PairCorrelation get flVsSleepEfficiency;

  /// Nights skipped: SNORE analysis never ran
  @BuiltValueField(wireName: r'n_analysis_not_run')
  int get nAnalysisNotRun;

  /// Nights skipped: SNORE analysis stale / version-mismatched
  @BuiltValueField(wireName: r'n_analysis_stale')
  int get nAnalysisStale;

  /// Nights skipped: multiple devices, no device_id pinned
  @BuiltValueField(wireName: r'n_device_ambiguous')
  int get nDeviceAmbiguous;

  /// Nights with no Apple breathing-disturbance value (an independent axis from the SNORE-side skip counters; do not sum)
  @BuiltValueField(wireName: r'n_skipped_no_apple_bd')
  int get nSkippedNoAppleBd;

  /// Nights carrying an Apple breathing-disturbance value
  @BuiltValueField(wireName: r'n_with_apple_bd')
  int get nWithAppleBd;

  /// rera_index vs Apple breathing disturbances
  @BuiltValueField(wireName: r'rera_vs_apple_bd')
  PairCorrelation get reraVsAppleBd;

  /// rera_index vs Apple awake_seconds (fragmentation)
  @BuiltValueField(wireName: r'rera_vs_awake_seconds')
  PairCorrelation get reraVsAwakeSeconds;

  /// Nights carrying SNORE sessions in range (resolved + device-ambiguous)
  @BuiltValueField(wireName: r'total_nights')
  int get totalNights;

  AppleCrossAggregate._();

  factory AppleCrossAggregate([void updates(AppleCrossAggregateBuilder b)]) =
      _$AppleCrossAggregate;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(AppleCrossAggregateBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<AppleCrossAggregate> get serializer =>
      _$AppleCrossAggregateSerializer();
}

class _$AppleCrossAggregateSerializer
    implements PrimitiveSerializer<AppleCrossAggregate> {
  @override
  final Iterable<Type> types = const [
    AppleCrossAggregate,
    _$AppleCrossAggregate
  ];

  @override
  final String wireName = r'AppleCrossAggregate';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    AppleCrossAggregate object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'fl_vs_apple_bd';
    yield serializers.serialize(
      object.flVsAppleBd,
      specifiedType: const FullType(PairCorrelation),
    );
    yield r'fl_vs_sleep_efficiency';
    yield serializers.serialize(
      object.flVsSleepEfficiency,
      specifiedType: const FullType(PairCorrelation),
    );
    yield r'n_analysis_not_run';
    yield serializers.serialize(
      object.nAnalysisNotRun,
      specifiedType: const FullType(int),
    );
    yield r'n_analysis_stale';
    yield serializers.serialize(
      object.nAnalysisStale,
      specifiedType: const FullType(int),
    );
    yield r'n_device_ambiguous';
    yield serializers.serialize(
      object.nDeviceAmbiguous,
      specifiedType: const FullType(int),
    );
    yield r'n_skipped_no_apple_bd';
    yield serializers.serialize(
      object.nSkippedNoAppleBd,
      specifiedType: const FullType(int),
    );
    yield r'n_with_apple_bd';
    yield serializers.serialize(
      object.nWithAppleBd,
      specifiedType: const FullType(int),
    );
    yield r'rera_vs_apple_bd';
    yield serializers.serialize(
      object.reraVsAppleBd,
      specifiedType: const FullType(PairCorrelation),
    );
    yield r'rera_vs_awake_seconds';
    yield serializers.serialize(
      object.reraVsAwakeSeconds,
      specifiedType: const FullType(PairCorrelation),
    );
    yield r'total_nights';
    yield serializers.serialize(
      object.totalNights,
      specifiedType: const FullType(int),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    AppleCrossAggregate object, {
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
    required AppleCrossAggregateBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'fl_vs_apple_bd':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(PairCorrelation),
          ) as PairCorrelation;
          result.flVsAppleBd.replace(valueDes);
          break;
        case r'fl_vs_sleep_efficiency':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(PairCorrelation),
          ) as PairCorrelation;
          result.flVsSleepEfficiency.replace(valueDes);
          break;
        case r'n_analysis_not_run':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.nAnalysisNotRun = valueDes;
          break;
        case r'n_analysis_stale':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.nAnalysisStale = valueDes;
          break;
        case r'n_device_ambiguous':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.nDeviceAmbiguous = valueDes;
          break;
        case r'n_skipped_no_apple_bd':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.nSkippedNoAppleBd = valueDes;
          break;
        case r'n_with_apple_bd':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.nWithAppleBd = valueDes;
          break;
        case r'rera_vs_apple_bd':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(PairCorrelation),
          ) as PairCorrelation;
          result.reraVsAppleBd.replace(valueDes);
          break;
        case r'rera_vs_awake_seconds':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(PairCorrelation),
          ) as PairCorrelation;
          result.reraVsAwakeSeconds.replace(valueDes);
          break;
        case r'total_nights':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.totalNights = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  AppleCrossAggregate deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = AppleCrossAggregateBuilder();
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
