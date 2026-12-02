//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'channel_comparison.g.dart';

/// Comparison metrics for one device trend channel in one session.
///
/// Properties:
/// * [meanBias]
/// * [medianAbsError]
/// * [nPairs] - Number of (SNORE, device) pairs after dropping NaN and zero-device windows
/// * [skippedReason]
/// * [spearmanP]
/// * [spearmanR]
@BuiltValue()
abstract class ChannelComparison
    implements Built<ChannelComparison, ChannelComparisonBuilder> {
  @BuiltValueField(wireName: r'mean_bias')
  num? get meanBias;

  @BuiltValueField(wireName: r'median_abs_error')
  num? get medianAbsError;

  /// Number of (SNORE, device) pairs after dropping NaN and zero-device windows
  @BuiltValueField(wireName: r'n_pairs')
  int? get nPairs;

  @BuiltValueField(wireName: r'skipped_reason')
  String? get skippedReason;

  @BuiltValueField(wireName: r'spearman_p')
  num? get spearmanP;

  @BuiltValueField(wireName: r'spearman_r')
  num? get spearmanR;

  ChannelComparison._();

  factory ChannelComparison([void updates(ChannelComparisonBuilder b)]) =
      _$ChannelComparison;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(ChannelComparisonBuilder b) => b..nPairs = 0;

  @BuiltValueSerializer(custom: true)
  static Serializer<ChannelComparison> get serializer =>
      _$ChannelComparisonSerializer();
}

class _$ChannelComparisonSerializer
    implements PrimitiveSerializer<ChannelComparison> {
  @override
  final Iterable<Type> types = const [ChannelComparison, _$ChannelComparison];

  @override
  final String wireName = r'ChannelComparison';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    ChannelComparison object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.meanBias != null) {
      yield r'mean_bias';
      yield serializers.serialize(
        object.meanBias,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.medianAbsError != null) {
      yield r'median_abs_error';
      yield serializers.serialize(
        object.medianAbsError,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.nPairs != null) {
      yield r'n_pairs';
      yield serializers.serialize(
        object.nPairs,
        specifiedType: const FullType(int),
      );
    }
    if (object.skippedReason != null) {
      yield r'skipped_reason';
      yield serializers.serialize(
        object.skippedReason,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.spearmanP != null) {
      yield r'spearman_p';
      yield serializers.serialize(
        object.spearmanP,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.spearmanR != null) {
      yield r'spearman_r';
      yield serializers.serialize(
        object.spearmanR,
        specifiedType: const FullType.nullable(num),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    ChannelComparison object, {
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
    required ChannelComparisonBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'mean_bias':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.meanBias = valueDes;
          break;
        case r'median_abs_error':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.medianAbsError = valueDes;
          break;
        case r'n_pairs':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.nPairs = valueDes;
          break;
        case r'skipped_reason':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.skippedReason = valueDes;
          break;
        case r'spearman_p':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.spearmanP = valueDes;
          break;
        case r'spearman_r':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.spearmanR = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  ChannelComparison deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = ChannelComparisonBuilder();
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
