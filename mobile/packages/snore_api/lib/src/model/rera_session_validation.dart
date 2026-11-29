//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'rera_session_validation.g.dart';

/// RERA validation results for a single session (possibly skipped).
///
/// Properties:
/// * [amplitudeDensity]
/// * [amplitudeDensityReason]
/// * [amplitudeF1]
/// * [amplitudeF1Reason]
/// * [amplitudeMatched]
/// * [amplitudePrecision]
/// * [amplitudePrecisionReason]
/// * [amplitudeReraCount] - [EXPERIMENTAL] Amplitude-detector RERAs (mode_result.reras)
/// * [amplitudeSensitivity]
/// * [amplitudeSensitivityReason]
/// * [date] - Session date (YYYY-MM-DD)
/// * [durationHours] - Session duration in hours
/// * [machineReCount] - Machine-flagged RE (RERA) events for this session
/// * [machineReDensity]
/// * [machineReDensityReason]
/// * [proxyDensity]
/// * [proxyDensityReason]
/// * [proxyF1]
/// * [proxyF1Reason]
/// * [proxyMatched]
/// * [proxyPrecision]
/// * [proxyPrecisionReason]
/// * [proxyReraCount] - [EXPERIMENTAL] FL-run proxy RERAs recomputed from stored breaths
/// * [proxySensitivity]
/// * [proxySensitivityReason]
/// * [sessionId] - Database session ID
/// * [skippedReason]
@BuiltValue()
abstract class ReraSessionValidation
    implements Built<ReraSessionValidation, ReraSessionValidationBuilder> {
  @BuiltValueField(wireName: r'amplitude_density')
  num? get amplitudeDensity;

  @BuiltValueField(wireName: r'amplitude_density_reason')
  String? get amplitudeDensityReason;

  @BuiltValueField(wireName: r'amplitude_f1')
  num? get amplitudeF1;

  @BuiltValueField(wireName: r'amplitude_f1_reason')
  String? get amplitudeF1Reason;

  @BuiltValueField(wireName: r'amplitude_matched')
  int? get amplitudeMatched;

  @BuiltValueField(wireName: r'amplitude_precision')
  num? get amplitudePrecision;

  @BuiltValueField(wireName: r'amplitude_precision_reason')
  String? get amplitudePrecisionReason;

  /// [EXPERIMENTAL] Amplitude-detector RERAs (mode_result.reras)
  @BuiltValueField(wireName: r'amplitude_rera_count')
  int? get amplitudeReraCount;

  @BuiltValueField(wireName: r'amplitude_sensitivity')
  num? get amplitudeSensitivity;

  @BuiltValueField(wireName: r'amplitude_sensitivity_reason')
  String? get amplitudeSensitivityReason;

  /// Session date (YYYY-MM-DD)
  @BuiltValueField(wireName: r'date')
  String get date;

  /// Session duration in hours
  @BuiltValueField(wireName: r'duration_hours')
  num get durationHours;

  /// Machine-flagged RE (RERA) events for this session
  @BuiltValueField(wireName: r'machine_re_count')
  int? get machineReCount;

  @BuiltValueField(wireName: r'machine_re_density')
  num? get machineReDensity;

  @BuiltValueField(wireName: r'machine_re_density_reason')
  String? get machineReDensityReason;

  @BuiltValueField(wireName: r'proxy_density')
  num? get proxyDensity;

  @BuiltValueField(wireName: r'proxy_density_reason')
  String? get proxyDensityReason;

  @BuiltValueField(wireName: r'proxy_f1')
  num? get proxyF1;

  @BuiltValueField(wireName: r'proxy_f1_reason')
  String? get proxyF1Reason;

  @BuiltValueField(wireName: r'proxy_matched')
  int? get proxyMatched;

  @BuiltValueField(wireName: r'proxy_precision')
  num? get proxyPrecision;

  @BuiltValueField(wireName: r'proxy_precision_reason')
  String? get proxyPrecisionReason;

  /// [EXPERIMENTAL] FL-run proxy RERAs recomputed from stored breaths
  @BuiltValueField(wireName: r'proxy_rera_count')
  int? get proxyReraCount;

  @BuiltValueField(wireName: r'proxy_sensitivity')
  num? get proxySensitivity;

  @BuiltValueField(wireName: r'proxy_sensitivity_reason')
  String? get proxySensitivityReason;

  /// Database session ID
  @BuiltValueField(wireName: r'session_id')
  int get sessionId;

  @BuiltValueField(wireName: r'skipped_reason')
  String? get skippedReason;

  ReraSessionValidation._();

  factory ReraSessionValidation(
      [void updates(ReraSessionValidationBuilder b)]) = _$ReraSessionValidation;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(ReraSessionValidationBuilder b) => b
    ..amplitudeReraCount = 0
    ..machineReCount = 0
    ..proxyReraCount = 0;

  @BuiltValueSerializer(custom: true)
  static Serializer<ReraSessionValidation> get serializer =>
      _$ReraSessionValidationSerializer();
}

class _$ReraSessionValidationSerializer
    implements PrimitiveSerializer<ReraSessionValidation> {
  @override
  final Iterable<Type> types = const [
    ReraSessionValidation,
    _$ReraSessionValidation
  ];

  @override
  final String wireName = r'ReraSessionValidation';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    ReraSessionValidation object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.amplitudeDensity != null) {
      yield r'amplitude_density';
      yield serializers.serialize(
        object.amplitudeDensity,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.amplitudeDensityReason != null) {
      yield r'amplitude_density_reason';
      yield serializers.serialize(
        object.amplitudeDensityReason,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.amplitudeF1 != null) {
      yield r'amplitude_f1';
      yield serializers.serialize(
        object.amplitudeF1,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.amplitudeF1Reason != null) {
      yield r'amplitude_f1_reason';
      yield serializers.serialize(
        object.amplitudeF1Reason,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.amplitudeMatched != null) {
      yield r'amplitude_matched';
      yield serializers.serialize(
        object.amplitudeMatched,
        specifiedType: const FullType.nullable(int),
      );
    }
    if (object.amplitudePrecision != null) {
      yield r'amplitude_precision';
      yield serializers.serialize(
        object.amplitudePrecision,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.amplitudePrecisionReason != null) {
      yield r'amplitude_precision_reason';
      yield serializers.serialize(
        object.amplitudePrecisionReason,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.amplitudeReraCount != null) {
      yield r'amplitude_rera_count';
      yield serializers.serialize(
        object.amplitudeReraCount,
        specifiedType: const FullType(int),
      );
    }
    if (object.amplitudeSensitivity != null) {
      yield r'amplitude_sensitivity';
      yield serializers.serialize(
        object.amplitudeSensitivity,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.amplitudeSensitivityReason != null) {
      yield r'amplitude_sensitivity_reason';
      yield serializers.serialize(
        object.amplitudeSensitivityReason,
        specifiedType: const FullType.nullable(String),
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
    if (object.machineReCount != null) {
      yield r'machine_re_count';
      yield serializers.serialize(
        object.machineReCount,
        specifiedType: const FullType(int),
      );
    }
    if (object.machineReDensity != null) {
      yield r'machine_re_density';
      yield serializers.serialize(
        object.machineReDensity,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.machineReDensityReason != null) {
      yield r'machine_re_density_reason';
      yield serializers.serialize(
        object.machineReDensityReason,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.proxyDensity != null) {
      yield r'proxy_density';
      yield serializers.serialize(
        object.proxyDensity,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.proxyDensityReason != null) {
      yield r'proxy_density_reason';
      yield serializers.serialize(
        object.proxyDensityReason,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.proxyF1 != null) {
      yield r'proxy_f1';
      yield serializers.serialize(
        object.proxyF1,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.proxyF1Reason != null) {
      yield r'proxy_f1_reason';
      yield serializers.serialize(
        object.proxyF1Reason,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.proxyMatched != null) {
      yield r'proxy_matched';
      yield serializers.serialize(
        object.proxyMatched,
        specifiedType: const FullType.nullable(int),
      );
    }
    if (object.proxyPrecision != null) {
      yield r'proxy_precision';
      yield serializers.serialize(
        object.proxyPrecision,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.proxyPrecisionReason != null) {
      yield r'proxy_precision_reason';
      yield serializers.serialize(
        object.proxyPrecisionReason,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.proxyReraCount != null) {
      yield r'proxy_rera_count';
      yield serializers.serialize(
        object.proxyReraCount,
        specifiedType: const FullType(int),
      );
    }
    if (object.proxySensitivity != null) {
      yield r'proxy_sensitivity';
      yield serializers.serialize(
        object.proxySensitivity,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.proxySensitivityReason != null) {
      yield r'proxy_sensitivity_reason';
      yield serializers.serialize(
        object.proxySensitivityReason,
        specifiedType: const FullType.nullable(String),
      );
    }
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
    ReraSessionValidation object, {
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
    required ReraSessionValidationBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'amplitude_density':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.amplitudeDensity = valueDes;
          break;
        case r'amplitude_density_reason':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.amplitudeDensityReason = valueDes;
          break;
        case r'amplitude_f1':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.amplitudeF1 = valueDes;
          break;
        case r'amplitude_f1_reason':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.amplitudeF1Reason = valueDes;
          break;
        case r'amplitude_matched':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.amplitudeMatched = valueDes;
          break;
        case r'amplitude_precision':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.amplitudePrecision = valueDes;
          break;
        case r'amplitude_precision_reason':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.amplitudePrecisionReason = valueDes;
          break;
        case r'amplitude_rera_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.amplitudeReraCount = valueDes;
          break;
        case r'amplitude_sensitivity':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.amplitudeSensitivity = valueDes;
          break;
        case r'amplitude_sensitivity_reason':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.amplitudeSensitivityReason = valueDes;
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
        case r'machine_re_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.machineReCount = valueDes;
          break;
        case r'machine_re_density':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.machineReDensity = valueDes;
          break;
        case r'machine_re_density_reason':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.machineReDensityReason = valueDes;
          break;
        case r'proxy_density':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.proxyDensity = valueDes;
          break;
        case r'proxy_density_reason':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.proxyDensityReason = valueDes;
          break;
        case r'proxy_f1':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.proxyF1 = valueDes;
          break;
        case r'proxy_f1_reason':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.proxyF1Reason = valueDes;
          break;
        case r'proxy_matched':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.proxyMatched = valueDes;
          break;
        case r'proxy_precision':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.proxyPrecision = valueDes;
          break;
        case r'proxy_precision_reason':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.proxyPrecisionReason = valueDes;
          break;
        case r'proxy_rera_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.proxyReraCount = valueDes;
          break;
        case r'proxy_sensitivity':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.proxySensitivity = valueDes;
          break;
        case r'proxy_sensitivity_reason':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.proxySensitivityReason = valueDes;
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
  ReraSessionValidation deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = ReraSessionValidationBuilder();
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
