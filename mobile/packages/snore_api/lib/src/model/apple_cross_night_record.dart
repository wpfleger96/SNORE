//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'apple_cross_night_record.g.dart';

/// One night's SNORE indices, independent Apple signals, and skip status.
///
/// Properties:
/// * [appleBdReason]
/// * [appleBreathingDisturbances]
/// * [awakeSeconds]
/// * [flClassGe4Pct]
/// * [flClassGe4PctReason]
/// * [nightDate] - Therapy night (YYYY-MM-DD, noon-split)
/// * [reraIndex]
/// * [reraIndexReason]
/// * [skipReason]
/// * [sleepEfficiencyPct]
@BuiltValue()
abstract class AppleCrossNightRecord
    implements Built<AppleCrossNightRecord, AppleCrossNightRecordBuilder> {
  @BuiltValueField(wireName: r'apple_bd_reason')
  String? get appleBdReason;

  @BuiltValueField(wireName: r'apple_breathing_disturbances')
  num? get appleBreathingDisturbances;

  @BuiltValueField(wireName: r'awake_seconds')
  num? get awakeSeconds;

  @BuiltValueField(wireName: r'fl_class_ge4_pct')
  num? get flClassGe4Pct;

  @BuiltValueField(wireName: r'fl_class_ge4_pct_reason')
  String? get flClassGe4PctReason;

  /// Therapy night (YYYY-MM-DD, noon-split)
  @BuiltValueField(wireName: r'night_date')
  String get nightDate;

  @BuiltValueField(wireName: r'rera_index')
  num? get reraIndex;

  @BuiltValueField(wireName: r'rera_index_reason')
  String? get reraIndexReason;

  @BuiltValueField(wireName: r'skip_reason')
  String? get skipReason;

  @BuiltValueField(wireName: r'sleep_efficiency_pct')
  num? get sleepEfficiencyPct;

  AppleCrossNightRecord._();

  factory AppleCrossNightRecord(
      [void updates(AppleCrossNightRecordBuilder b)]) = _$AppleCrossNightRecord;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(AppleCrossNightRecordBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<AppleCrossNightRecord> get serializer =>
      _$AppleCrossNightRecordSerializer();
}

class _$AppleCrossNightRecordSerializer
    implements PrimitiveSerializer<AppleCrossNightRecord> {
  @override
  final Iterable<Type> types = const [
    AppleCrossNightRecord,
    _$AppleCrossNightRecord
  ];

  @override
  final String wireName = r'AppleCrossNightRecord';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    AppleCrossNightRecord object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.appleBdReason != null) {
      yield r'apple_bd_reason';
      yield serializers.serialize(
        object.appleBdReason,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.appleBreathingDisturbances != null) {
      yield r'apple_breathing_disturbances';
      yield serializers.serialize(
        object.appleBreathingDisturbances,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.awakeSeconds != null) {
      yield r'awake_seconds';
      yield serializers.serialize(
        object.awakeSeconds,
        specifiedType: const FullType.nullable(num),
      );
    }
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
    yield r'night_date';
    yield serializers.serialize(
      object.nightDate,
      specifiedType: const FullType(String),
    );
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
    if (object.skipReason != null) {
      yield r'skip_reason';
      yield serializers.serialize(
        object.skipReason,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.sleepEfficiencyPct != null) {
      yield r'sleep_efficiency_pct';
      yield serializers.serialize(
        object.sleepEfficiencyPct,
        specifiedType: const FullType.nullable(num),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    AppleCrossNightRecord object, {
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
    required AppleCrossNightRecordBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'apple_bd_reason':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.appleBdReason = valueDes;
          break;
        case r'apple_breathing_disturbances':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.appleBreathingDisturbances = valueDes;
          break;
        case r'awake_seconds':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.awakeSeconds = valueDes;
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
        case r'night_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.nightDate = valueDes;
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
        case r'skip_reason':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.skipReason = valueDes;
          break;
        case r'sleep_efficiency_pct':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.sleepEfficiencyPct = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  AppleCrossNightRecord deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = AppleCrossNightRecordBuilder();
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
