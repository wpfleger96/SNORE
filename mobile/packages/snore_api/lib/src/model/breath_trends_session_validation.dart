//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/channel_comparison.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'breath_trends_session_validation.g.dart';

/// Breath-trends validation results for a single session.
///
/// Properties:
/// * [channels] - Per-channel comparison results keyed by channel name ('rr', 'tv', 'ti', 'ie_ratio').  Empty when skipped_reason is set.
/// * [date] - Session date (YYYY-MM-DD)
/// * [durationHours] - Session duration in hours
/// * [nBreaths] - [EXPERIMENTAL] Count of SNORE-segmented leak-valid breaths with timing columns fetched for this session.  This is the count BEFORE per-channel alignment filtering, so it is an upper bound across all channels; the authoritative per-channel count is each channel's `n_pairs`.  Intentionally differs from FL's `n_breaths_compared`, which counts breaths used in the FL comparison.
/// * [parserVersion] - Waveform parser/import version tag
/// * [sessionId] - Database session ID
/// * [skippedReason]
@BuiltValue()
abstract class BreathTrendsSessionValidation
    implements
        Built<BreathTrendsSessionValidation,
            BreathTrendsSessionValidationBuilder> {
  /// Per-channel comparison results keyed by channel name ('rr', 'tv', 'ti', 'ie_ratio').  Empty when skipped_reason is set.
  @BuiltValueField(wireName: r'channels')
  BuiltMap<String, ChannelComparison>? get channels;

  /// Session date (YYYY-MM-DD)
  @BuiltValueField(wireName: r'date')
  String get date;

  /// Session duration in hours
  @BuiltValueField(wireName: r'duration_hours')
  num get durationHours;

  /// [EXPERIMENTAL] Count of SNORE-segmented leak-valid breaths with timing columns fetched for this session.  This is the count BEFORE per-channel alignment filtering, so it is an upper bound across all channels; the authoritative per-channel count is each channel's `n_pairs`.  Intentionally differs from FL's `n_breaths_compared`, which counts breaths used in the FL comparison.
  @BuiltValueField(wireName: r'n_breaths')
  int? get nBreaths;

  /// Waveform parser/import version tag
  @BuiltValueField(wireName: r'parser_version')
  String get parserVersion;

  /// Database session ID
  @BuiltValueField(wireName: r'session_id')
  int get sessionId;

  @BuiltValueField(wireName: r'skipped_reason')
  String? get skippedReason;

  BreathTrendsSessionValidation._();

  factory BreathTrendsSessionValidation(
          [void updates(BreathTrendsSessionValidationBuilder b)]) =
      _$BreathTrendsSessionValidation;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(BreathTrendsSessionValidationBuilder b) =>
      b..nBreaths = 0;

  @BuiltValueSerializer(custom: true)
  static Serializer<BreathTrendsSessionValidation> get serializer =>
      _$BreathTrendsSessionValidationSerializer();
}

class _$BreathTrendsSessionValidationSerializer
    implements PrimitiveSerializer<BreathTrendsSessionValidation> {
  @override
  final Iterable<Type> types = const [
    BreathTrendsSessionValidation,
    _$BreathTrendsSessionValidation
  ];

  @override
  final String wireName = r'BreathTrendsSessionValidation';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    BreathTrendsSessionValidation object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.channels != null) {
      yield r'channels';
      yield serializers.serialize(
        object.channels,
        specifiedType: const FullType(
            BuiltMap, [FullType(String), FullType(ChannelComparison)]),
      );
    }
    yield r'date';
    yield serializers.serialize(
      object.date,
      specifiedType: const FullType(String),
    );
    yield r'duration_hours';
    yield serializers.serialize(
      object.durationHours,
      specifiedType: const FullType(num),
    );
    if (object.nBreaths != null) {
      yield r'n_breaths';
      yield serializers.serialize(
        object.nBreaths,
        specifiedType: const FullType(int),
      );
    }
    yield r'parser_version';
    yield serializers.serialize(
      object.parserVersion,
      specifiedType: const FullType(String),
    );
    yield r'session_id';
    yield serializers.serialize(
      object.sessionId,
      specifiedType: const FullType(int),
    );
    if (object.skippedReason != null) {
      yield r'skipped_reason';
      yield serializers.serialize(
        object.skippedReason,
        specifiedType: const FullType.nullable(String),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    BreathTrendsSessionValidation object, {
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
    required BreathTrendsSessionValidationBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'channels':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(
                BuiltMap, [FullType(String), FullType(ChannelComparison)]),
          ) as BuiltMap<String, ChannelComparison>;
          result.channels.replace(valueDes);
          break;
        case r'date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.date = valueDes;
          break;
        case r'duration_hours':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.durationHours = valueDes;
          break;
        case r'n_breaths':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.nBreaths = valueDes;
          break;
        case r'parser_version':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.parserVersion = valueDes;
          break;
        case r'session_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionId = valueDes;
          break;
        case r'skipped_reason':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.skippedReason = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  BreathTrendsSessionValidation deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = BreathTrendsSessionValidationBuilder();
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
