//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'experimental_stats.g.dart';

/// SNORE's own judgements about a therapy range, kept out of ``TherapySummary``.
///
/// Properties:
/// * [ahiTrendDirection]
/// * [effectiveness] - [EXPERIMENTAL] SNORE's therapy effectiveness band from average AHI (excellent, good, fair, poor; unknown without an average AHI).
@BuiltValue()
abstract class ExperimentalStats
    implements Built<ExperimentalStats, ExperimentalStatsBuilder> {
  @BuiltValueField(wireName: r'ahi_trend_direction')
  ExperimentalStatsAhiTrendDirectionEnum? get ahiTrendDirection;
  // enum ahiTrendDirectionEnum {  improving,  worsening,  stable,  };

  /// [EXPERIMENTAL] SNORE's therapy effectiveness band from average AHI (excellent, good, fair, poor; unknown without an average AHI).
  @BuiltValueField(wireName: r'effectiveness')
  ExperimentalStatsEffectivenessEnum get effectiveness;
  // enum effectivenessEnum {  excellent,  good,  fair,  poor,  unknown,  };

  ExperimentalStats._();

  factory ExperimentalStats([void updates(ExperimentalStatsBuilder b)]) =
      _$ExperimentalStats;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(ExperimentalStatsBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<ExperimentalStats> get serializer =>
      _$ExperimentalStatsSerializer();
}

class _$ExperimentalStatsSerializer
    implements PrimitiveSerializer<ExperimentalStats> {
  @override
  final Iterable<Type> types = const [ExperimentalStats, _$ExperimentalStats];

  @override
  final String wireName = r'ExperimentalStats';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    ExperimentalStats object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.ahiTrendDirection != null) {
      yield r'ahi_trend_direction';
      yield serializers.serialize(
        object.ahiTrendDirection,
        specifiedType:
            const FullType.nullable(ExperimentalStatsAhiTrendDirectionEnum),
      );
    }
    yield r'effectiveness';
    yield serializers.serialize(
      object.effectiveness,
      specifiedType: const FullType(ExperimentalStatsEffectivenessEnum),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    ExperimentalStats object, {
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
    required ExperimentalStatsBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'ahi_trend_direction':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType.nullable(ExperimentalStatsAhiTrendDirectionEnum),
          ) as ExperimentalStatsAhiTrendDirectionEnum?;
          if (valueDes == null) continue;
          result.ahiTrendDirection = valueDes;
          break;
        case r'effectiveness':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(ExperimentalStatsEffectivenessEnum),
          ) as ExperimentalStatsEffectivenessEnum;
          result.effectiveness = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  ExperimentalStats deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = ExperimentalStatsBuilder();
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

class ExperimentalStatsAhiTrendDirectionEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'improving')
  static const ExperimentalStatsAhiTrendDirectionEnum improving =
      _$experimentalStatsAhiTrendDirectionEnum_improving;
  @BuiltValueEnumConst(wireName: r'worsening')
  static const ExperimentalStatsAhiTrendDirectionEnum worsening =
      _$experimentalStatsAhiTrendDirectionEnum_worsening;
  @BuiltValueEnumConst(wireName: r'stable')
  static const ExperimentalStatsAhiTrendDirectionEnum stable =
      _$experimentalStatsAhiTrendDirectionEnum_stable;

  static Serializer<ExperimentalStatsAhiTrendDirectionEnum> get serializer =>
      _$experimentalStatsAhiTrendDirectionEnumSerializer;

  const ExperimentalStatsAhiTrendDirectionEnum._(String name) : super(name);

  static BuiltSet<ExperimentalStatsAhiTrendDirectionEnum> get values =>
      _$experimentalStatsAhiTrendDirectionEnumValues;
  static ExperimentalStatsAhiTrendDirectionEnum valueOf(String name) =>
      _$experimentalStatsAhiTrendDirectionEnumValueOf(name);
}

class ExperimentalStatsEffectivenessEnum extends EnumClass {
  /// [EXPERIMENTAL] SNORE's therapy effectiveness band from average AHI (excellent, good, fair, poor; unknown without an average AHI).
  @BuiltValueEnumConst(wireName: r'excellent')
  static const ExperimentalStatsEffectivenessEnum excellent =
      _$experimentalStatsEffectivenessEnum_excellent;

  /// [EXPERIMENTAL] SNORE's therapy effectiveness band from average AHI (excellent, good, fair, poor; unknown without an average AHI).
  @BuiltValueEnumConst(wireName: r'good')
  static const ExperimentalStatsEffectivenessEnum good =
      _$experimentalStatsEffectivenessEnum_good;

  /// [EXPERIMENTAL] SNORE's therapy effectiveness band from average AHI (excellent, good, fair, poor; unknown without an average AHI).
  @BuiltValueEnumConst(wireName: r'fair')
  static const ExperimentalStatsEffectivenessEnum fair =
      _$experimentalStatsEffectivenessEnum_fair;

  /// [EXPERIMENTAL] SNORE's therapy effectiveness band from average AHI (excellent, good, fair, poor; unknown without an average AHI).
  @BuiltValueEnumConst(wireName: r'poor')
  static const ExperimentalStatsEffectivenessEnum poor =
      _$experimentalStatsEffectivenessEnum_poor;

  /// [EXPERIMENTAL] SNORE's therapy effectiveness band from average AHI (excellent, good, fair, poor; unknown without an average AHI).
  @BuiltValueEnumConst(wireName: r'unknown')
  static const ExperimentalStatsEffectivenessEnum unknown =
      _$experimentalStatsEffectivenessEnum_unknown;

  static Serializer<ExperimentalStatsEffectivenessEnum> get serializer =>
      _$experimentalStatsEffectivenessEnumSerializer;

  const ExperimentalStatsEffectivenessEnum._(String name) : super(name);

  static BuiltSet<ExperimentalStatsEffectivenessEnum> get values =>
      _$experimentalStatsEffectivenessEnumValues;
  static ExperimentalStatsEffectivenessEnum valueOf(String name) =>
      _$experimentalStatsEffectivenessEnumValueOf(name);
}
