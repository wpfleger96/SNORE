//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/date.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'journal_weight.g.dart';

/// A weigh-in, which applies from its own night until the next weigh-in.
///
/// Properties:
/// * [kg]
/// * [nightDate] - Night of the weigh-in; before the night shown when carried forward
/// * [source_]
@BuiltValue()
abstract class JournalWeight
    implements Built<JournalWeight, JournalWeightBuilder> {
  @BuiltValueField(wireName: r'kg')
  num get kg;

  /// Night of the weigh-in; before the night shown when carried forward
  @BuiltValueField(wireName: r'night_date')
  Date get nightDate;

  @BuiltValueField(wireName: r'source')
  JournalWeightSource_Enum get source_;
  // enum source_Enum {  manual,  apple_health,  };

  JournalWeight._();

  factory JournalWeight([void updates(JournalWeightBuilder b)]) =
      _$JournalWeight;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(JournalWeightBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<JournalWeight> get serializer =>
      _$JournalWeightSerializer();
}

class _$JournalWeightSerializer implements PrimitiveSerializer<JournalWeight> {
  @override
  final Iterable<Type> types = const [JournalWeight, _$JournalWeight];

  @override
  final String wireName = r'JournalWeight';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    JournalWeight object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'kg';
    yield serializers.serialize(
      object.kg,
      specifiedType: const FullType(num),
    );
    yield r'night_date';
    yield serializers.serialize(
      object.nightDate,
      specifiedType: const FullType(Date),
    );
    yield r'source';
    yield serializers.serialize(
      object.source_,
      specifiedType: const FullType(JournalWeightSource_Enum),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    JournalWeight object, {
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
    required JournalWeightBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'kg':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.kg = valueDes;
          break;
        case r'night_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(Date),
          ) as Date;
          result.nightDate = valueDes;
          break;
        case r'source':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(JournalWeightSource_Enum),
          ) as JournalWeightSource_Enum;
          result.source_ = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  JournalWeight deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = JournalWeightBuilder();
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

class JournalWeightSource_Enum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'manual')
  static const JournalWeightSource_Enum manual =
      _$journalWeightSourceEnum_manual;
  @BuiltValueEnumConst(wireName: r'apple_health')
  static const JournalWeightSource_Enum appleHealth =
      _$journalWeightSourceEnum_appleHealth;

  static Serializer<JournalWeightSource_Enum> get serializer =>
      _$journalWeightSourceEnumSerializer;

  const JournalWeightSource_Enum._(String name) : super(name);

  static BuiltSet<JournalWeightSource_Enum> get values =>
      _$journalWeightSourceEnumValues;
  static JournalWeightSource_Enum valueOf(String name) =>
      _$journalWeightSourceEnumValueOf(name);
}
