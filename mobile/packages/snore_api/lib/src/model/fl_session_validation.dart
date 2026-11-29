//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'fl_session_validation.g.dart';

/// Validation results for a single session's FL signal comparison.
///
/// Properties:
/// * [aucClassT25]
/// * [aucClassT50]
/// * [aucT25]
/// * [aucT50]
/// * [date] - Session date (YYYY-MM-DD)
/// * [deviceFlg95th]
/// * [durationHours] - Session duration in hours
/// * [hasFlgWaveform] - Whether a device FLG waveform row exists for this session
/// * [lowSampleWarning] - [EXPERIMENTAL] True when n_breaths_compared < 20
/// * [nBreathsCompared] - [EXPERIMENTAL] Number of (SNORE-segmented breath, FLG) pairs actually compared after dropping NaN (zero-sample) alignment windows
/// * [nClassBreathsCompared] - [EXPERIMENTAL] Number of breaths entering the flow_class-weight metrics (spearman_class_weight_r, auc_class_t25/t50): the subset of n_breaths_compared that is also rule-matched with a known class. Can be far smaller than n_breaths_compared
/// * [parserVersion] - Waveform parser/import version tag
/// * [sessionId] - Database session ID
/// * [skippedReason]
/// * [snoreFl95th]
/// * [spearmanClassWeightP]
/// * [spearmanClassWeightR]
/// * [spearmanFlatnessP]
/// * [spearmanFlatnessR]
/// * [spearmanFlatteningP]
/// * [spearmanFlatteningR]
@BuiltValue()
abstract class FlSessionValidation
    implements Built<FlSessionValidation, FlSessionValidationBuilder> {
  @BuiltValueField(wireName: r'auc_class_t25')
  num? get aucClassT25;

  @BuiltValueField(wireName: r'auc_class_t50')
  num? get aucClassT50;

  @BuiltValueField(wireName: r'auc_t25')
  num? get aucT25;

  @BuiltValueField(wireName: r'auc_t50')
  num? get aucT50;

  /// Session date (YYYY-MM-DD)
  @BuiltValueField(wireName: r'date')
  String get date;

  @BuiltValueField(wireName: r'device_flg_95th')
  num? get deviceFlg95th;

  /// Session duration in hours
  @BuiltValueField(wireName: r'duration_hours')
  num get durationHours;

  /// Whether a device FLG waveform row exists for this session
  @BuiltValueField(wireName: r'has_flg_waveform')
  bool get hasFlgWaveform;

  /// [EXPERIMENTAL] True when n_breaths_compared < 20
  @BuiltValueField(wireName: r'low_sample_warning')
  bool? get lowSampleWarning;

  /// [EXPERIMENTAL] Number of (SNORE-segmented breath, FLG) pairs actually compared after dropping NaN (zero-sample) alignment windows
  @BuiltValueField(wireName: r'n_breaths_compared')
  int? get nBreathsCompared;

  /// [EXPERIMENTAL] Number of breaths entering the flow_class-weight metrics (spearman_class_weight_r, auc_class_t25/t50): the subset of n_breaths_compared that is also rule-matched with a known class. Can be far smaller than n_breaths_compared
  @BuiltValueField(wireName: r'n_class_breaths_compared')
  int? get nClassBreathsCompared;

  /// Waveform parser/import version tag
  @BuiltValueField(wireName: r'parser_version')
  String get parserVersion;

  /// Database session ID
  @BuiltValueField(wireName: r'session_id')
  int get sessionId;

  @BuiltValueField(wireName: r'skipped_reason')
  String? get skippedReason;

  @BuiltValueField(wireName: r'snore_fl_95th')
  num? get snoreFl95th;

  @BuiltValueField(wireName: r'spearman_class_weight_p')
  num? get spearmanClassWeightP;

  @BuiltValueField(wireName: r'spearman_class_weight_r')
  num? get spearmanClassWeightR;

  @BuiltValueField(wireName: r'spearman_flatness_p')
  num? get spearmanFlatnessP;

  @BuiltValueField(wireName: r'spearman_flatness_r')
  num? get spearmanFlatnessR;

  @BuiltValueField(wireName: r'spearman_flattening_p')
  num? get spearmanFlatteningP;

  @BuiltValueField(wireName: r'spearman_flattening_r')
  num? get spearmanFlatteningR;

  FlSessionValidation._();

  factory FlSessionValidation([void updates(FlSessionValidationBuilder b)]) =
      _$FlSessionValidation;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(FlSessionValidationBuilder b) => b
    ..lowSampleWarning = false
    ..nBreathsCompared = 0
    ..nClassBreathsCompared = 0;

  @BuiltValueSerializer(custom: true)
  static Serializer<FlSessionValidation> get serializer =>
      _$FlSessionValidationSerializer();
}

class _$FlSessionValidationSerializer
    implements PrimitiveSerializer<FlSessionValidation> {
  @override
  final Iterable<Type> types = const [
    FlSessionValidation,
    _$FlSessionValidation
  ];

  @override
  final String wireName = r'FlSessionValidation';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    FlSessionValidation object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.aucClassT25 != null) {
      yield r'auc_class_t25';
      yield serializers.serialize(
        object.aucClassT25,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.aucClassT50 != null) {
      yield r'auc_class_t50';
      yield serializers.serialize(
        object.aucClassT50,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.aucT25 != null) {
      yield r'auc_t25';
      yield serializers.serialize(
        object.aucT25,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.aucT50 != null) {
      yield r'auc_t50';
      yield serializers.serialize(
        object.aucT50,
        specifiedType: const FullType.nullable(num),
      );
    }
    yield r'date';
    yield serializers.serialize(
      object.date,
      specifiedType: const FullType(String),
    );
    if (object.deviceFlg95th != null) {
      yield r'device_flg_95th';
      yield serializers.serialize(
        object.deviceFlg95th,
        specifiedType: const FullType.nullable(num),
      );
    }
    yield r'duration_hours';
    yield serializers.serialize(
      object.durationHours,
      specifiedType: const FullType(num),
    );
    yield r'has_flg_waveform';
    yield serializers.serialize(
      object.hasFlgWaveform,
      specifiedType: const FullType(bool),
    );
    if (object.lowSampleWarning != null) {
      yield r'low_sample_warning';
      yield serializers.serialize(
        object.lowSampleWarning,
        specifiedType: const FullType(bool),
      );
    }
    if (object.nBreathsCompared != null) {
      yield r'n_breaths_compared';
      yield serializers.serialize(
        object.nBreathsCompared,
        specifiedType: const FullType(int),
      );
    }
    if (object.nClassBreathsCompared != null) {
      yield r'n_class_breaths_compared';
      yield serializers.serialize(
        object.nClassBreathsCompared,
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
    if (object.snoreFl95th != null) {
      yield r'snore_fl_95th';
      yield serializers.serialize(
        object.snoreFl95th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.spearmanClassWeightP != null) {
      yield r'spearman_class_weight_p';
      yield serializers.serialize(
        object.spearmanClassWeightP,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.spearmanClassWeightR != null) {
      yield r'spearman_class_weight_r';
      yield serializers.serialize(
        object.spearmanClassWeightR,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.spearmanFlatnessP != null) {
      yield r'spearman_flatness_p';
      yield serializers.serialize(
        object.spearmanFlatnessP,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.spearmanFlatnessR != null) {
      yield r'spearman_flatness_r';
      yield serializers.serialize(
        object.spearmanFlatnessR,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.spearmanFlatteningP != null) {
      yield r'spearman_flattening_p';
      yield serializers.serialize(
        object.spearmanFlatteningP,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.spearmanFlatteningR != null) {
      yield r'spearman_flattening_r';
      yield serializers.serialize(
        object.spearmanFlatteningR,
        specifiedType: const FullType.nullable(num),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    FlSessionValidation object, {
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
    required FlSessionValidationBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'auc_class_t25':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.aucClassT25 = valueDes;
          break;
        case r'auc_class_t50':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.aucClassT50 = valueDes;
          break;
        case r'auc_t25':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.aucT25 = valueDes;
          break;
        case r'auc_t50':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.aucT50 = valueDes;
          break;
        case r'date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.date = valueDes;
          break;
        case r'device_flg_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.deviceFlg95th = valueDes;
          break;
        case r'duration_hours':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.durationHours = valueDes;
          break;
        case r'has_flg_waveform':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.hasFlgWaveform = valueDes;
          break;
        case r'low_sample_warning':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.lowSampleWarning = valueDes;
          break;
        case r'n_breaths_compared':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.nBreathsCompared = valueDes;
          break;
        case r'n_class_breaths_compared':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.nClassBreathsCompared = valueDes;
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
        case r'snore_fl_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.snoreFl95th = valueDes;
          break;
        case r'spearman_class_weight_p':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.spearmanClassWeightP = valueDes;
          break;
        case r'spearman_class_weight_r':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.spearmanClassWeightR = valueDes;
          break;
        case r'spearman_flatness_p':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.spearmanFlatnessP = valueDes;
          break;
        case r'spearman_flatness_r':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.spearmanFlatnessR = valueDes;
          break;
        case r'spearman_flattening_p':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.spearmanFlatteningP = valueDes;
          break;
        case r'spearman_flattening_r':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.spearmanFlatteningR = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  FlSessionValidation deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = FlSessionValidationBuilder();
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
