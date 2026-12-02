//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'pair_correlation.g.dart';

/// Spearman correlation for one SNORE↔Apple metric pair over paired nights.
///
/// Properties:
/// * [nPairedNights] - Nights contributing a value to both series
/// * [pValue]
/// * [reason]
/// * [rho]
@BuiltValue()
abstract class PairCorrelation
    implements Built<PairCorrelation, PairCorrelationBuilder> {
  /// Nights contributing a value to both series
  @BuiltValueField(wireName: r'n_paired_nights')
  int? get nPairedNights;

  @BuiltValueField(wireName: r'p_value')
  num? get pValue;

  @BuiltValueField(wireName: r'reason')
  String? get reason;

  @BuiltValueField(wireName: r'rho')
  num? get rho;

  PairCorrelation._();

  factory PairCorrelation([void updates(PairCorrelationBuilder b)]) =
      _$PairCorrelation;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(PairCorrelationBuilder b) => b..nPairedNights = 0;

  @BuiltValueSerializer(custom: true)
  static Serializer<PairCorrelation> get serializer =>
      _$PairCorrelationSerializer();
}

class _$PairCorrelationSerializer
    implements PrimitiveSerializer<PairCorrelation> {
  @override
  final Iterable<Type> types = const [PairCorrelation, _$PairCorrelation];

  @override
  final String wireName = r'PairCorrelation';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    PairCorrelation object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.nPairedNights != null) {
      yield r'n_paired_nights';
      yield serializers.serialize(
        object.nPairedNights,
        specifiedType: const FullType(int),
      );
    }
    if (object.pValue != null) {
      yield r'p_value';
      yield serializers.serialize(
        object.pValue,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.reason != null) {
      yield r'reason';
      yield serializers.serialize(
        object.reason,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.rho != null) {
      yield r'rho';
      yield serializers.serialize(
        object.rho,
        specifiedType: const FullType.nullable(num),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    PairCorrelation object, {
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
    required PairCorrelationBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'n_paired_nights':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.nPairedNights = valueDes;
          break;
        case r'p_value':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.pValue = valueDes;
          break;
        case r'reason':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.reason = valueDes;
          break;
        case r'rho':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.rho = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  PairCorrelation deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = PairCorrelationBuilder();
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
