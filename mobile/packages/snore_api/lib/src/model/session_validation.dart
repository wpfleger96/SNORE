//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'session_validation.g.dart';

/// Validation results for a single session.
///
/// Properties:
/// * [apneaF1] - [EXPERIMENTAL] Apnea F1 score (0-1)
/// * [apneaPrecision] - [EXPERIMENTAL] Apnea precision (0-1)
/// * [apneaSensitivity] - [EXPERIMENTAL] Apnea sensitivity (0-1)
/// * [date] - Session date (YYYY-MM-DD)
/// * [deviceAhi]
/// * [deviceCai]
/// * [deviceHi]
/// * [deviceOai]
/// * [deviceUai]
/// * [durationHours] - Flow-waveform coverage (hours)
/// * [hypopneaF1] - [EXPERIMENTAL] Hypopnea F1 score (0-1)
/// * [hypopneaPrecision] - [EXPERIMENTAL] Hypopnea precision (0-1)
/// * [hypopneaSensitivity] - [EXPERIMENTAL] Hypopnea sensitivity (0-1)
/// * [machineEventCount] - Total machine events
/// * [notes]
/// * [programmaticEventCount] - [EXPERIMENTAL] Total programmatic events
/// * [sessionId] - Database session ID
@BuiltValue()
abstract class SessionValidation
    implements Built<SessionValidation, SessionValidationBuilder> {
  /// [EXPERIMENTAL] Apnea F1 score (0-1)
  @BuiltValueField(wireName: r'apnea_f1')
  num get apneaF1;

  /// [EXPERIMENTAL] Apnea precision (0-1)
  @BuiltValueField(wireName: r'apnea_precision')
  num get apneaPrecision;

  /// [EXPERIMENTAL] Apnea sensitivity (0-1)
  @BuiltValueField(wireName: r'apnea_sensitivity')
  num get apneaSensitivity;

  /// Session date (YYYY-MM-DD)
  @BuiltValueField(wireName: r'date')
  String get date;

  @BuiltValueField(wireName: r'device_ahi')
  num? get deviceAhi;

  @BuiltValueField(wireName: r'device_cai')
  num? get deviceCai;

  @BuiltValueField(wireName: r'device_hi')
  num? get deviceHi;

  @BuiltValueField(wireName: r'device_oai')
  num? get deviceOai;

  @BuiltValueField(wireName: r'device_uai')
  num? get deviceUai;

  /// Flow-waveform coverage (hours)
  @BuiltValueField(wireName: r'duration_hours')
  num get durationHours;

  /// [EXPERIMENTAL] Hypopnea F1 score (0-1)
  @BuiltValueField(wireName: r'hypopnea_f1')
  num get hypopneaF1;

  /// [EXPERIMENTAL] Hypopnea precision (0-1)
  @BuiltValueField(wireName: r'hypopnea_precision')
  num get hypopneaPrecision;

  /// [EXPERIMENTAL] Hypopnea sensitivity (0-1)
  @BuiltValueField(wireName: r'hypopnea_sensitivity')
  num get hypopneaSensitivity;

  /// Total machine events
  @BuiltValueField(wireName: r'machine_event_count')
  int get machineEventCount;

  @BuiltValueField(wireName: r'notes')
  String? get notes;

  /// [EXPERIMENTAL] Total programmatic events
  @BuiltValueField(wireName: r'programmatic_event_count')
  int get programmaticEventCount;

  /// Database session ID
  @BuiltValueField(wireName: r'session_id')
  int get sessionId;

  SessionValidation._();

  factory SessionValidation([void updates(SessionValidationBuilder b)]) =
      _$SessionValidation;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(SessionValidationBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<SessionValidation> get serializer =>
      _$SessionValidationSerializer();
}

class _$SessionValidationSerializer
    implements PrimitiveSerializer<SessionValidation> {
  @override
  final Iterable<Type> types = const [SessionValidation, _$SessionValidation];

  @override
  final String wireName = r'SessionValidation';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    SessionValidation object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'apnea_f1';
    yield serializers.serialize(
      object.apneaF1,
      specifiedType: const FullType(num),
    );
    yield r'apnea_precision';
    yield serializers.serialize(
      object.apneaPrecision,
      specifiedType: const FullType(num),
    );
    yield r'apnea_sensitivity';
    yield serializers.serialize(
      object.apneaSensitivity,
      specifiedType: const FullType(num),
    );
    yield r'date';
    yield serializers.serialize(
      object.date,
      specifiedType: const FullType(String),
    );
    if (object.deviceAhi != null) {
      yield r'device_ahi';
      yield serializers.serialize(
        object.deviceAhi,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.deviceCai != null) {
      yield r'device_cai';
      yield serializers.serialize(
        object.deviceCai,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.deviceHi != null) {
      yield r'device_hi';
      yield serializers.serialize(
        object.deviceHi,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.deviceOai != null) {
      yield r'device_oai';
      yield serializers.serialize(
        object.deviceOai,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.deviceUai != null) {
      yield r'device_uai';
      yield serializers.serialize(
        object.deviceUai,
        specifiedType: const FullType.nullable(num),
      );
    }
    yield r'duration_hours';
    yield serializers.serialize(
      object.durationHours,
      specifiedType: const FullType(num),
    );
    yield r'hypopnea_f1';
    yield serializers.serialize(
      object.hypopneaF1,
      specifiedType: const FullType(num),
    );
    yield r'hypopnea_precision';
    yield serializers.serialize(
      object.hypopneaPrecision,
      specifiedType: const FullType(num),
    );
    yield r'hypopnea_sensitivity';
    yield serializers.serialize(
      object.hypopneaSensitivity,
      specifiedType: const FullType(num),
    );
    yield r'machine_event_count';
    yield serializers.serialize(
      object.machineEventCount,
      specifiedType: const FullType(int),
    );
    if (object.notes != null) {
      yield r'notes';
      yield serializers.serialize(
        object.notes,
        specifiedType: const FullType.nullable(String),
      );
    }
    yield r'programmatic_event_count';
    yield serializers.serialize(
      object.programmaticEventCount,
      specifiedType: const FullType(int),
    );
    yield r'session_id';
    yield serializers.serialize(
      object.sessionId,
      specifiedType: const FullType(int),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    SessionValidation object, {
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
    required SessionValidationBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'apnea_f1':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.apneaF1 = valueDes;
          break;
        case r'apnea_precision':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.apneaPrecision = valueDes;
          break;
        case r'apnea_sensitivity':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.apneaSensitivity = valueDes;
          break;
        case r'date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.date = valueDes;
          break;
        case r'device_ahi':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.deviceAhi = valueDes;
          break;
        case r'device_cai':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.deviceCai = valueDes;
          break;
        case r'device_hi':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.deviceHi = valueDes;
          break;
        case r'device_oai':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.deviceOai = valueDes;
          break;
        case r'device_uai':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.deviceUai = valueDes;
          break;
        case r'duration_hours':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.durationHours = valueDes;
          break;
        case r'hypopnea_f1':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.hypopneaF1 = valueDes;
          break;
        case r'hypopnea_precision':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.hypopneaPrecision = valueDes;
          break;
        case r'hypopnea_sensitivity':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.hypopneaSensitivity = valueDes;
          break;
        case r'machine_event_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.machineEventCount = valueDes;
          break;
        case r'notes':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.notes = valueDes;
          break;
        case r'programmatic_event_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.programmaticEventCount = valueDes;
          break;
        case r'session_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionId = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  SessionValidation deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = SessionValidationBuilder();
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
