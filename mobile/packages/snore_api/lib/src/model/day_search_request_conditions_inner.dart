//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/text_condition.dart';
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/number_condition.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';
import 'package:one_of/any_of.dart';

part 'day_search_request_conditions_inner.g.dart';

/// DaySearchRequestConditionsInner
///
/// Properties:
/// * [field]
/// * [op]
/// * [value]
@BuiltValue()
abstract class DaySearchRequestConditionsInner
    implements
        Built<DaySearchRequestConditionsInner,
            DaySearchRequestConditionsInnerBuilder> {
  /// Any Of [NumberCondition], [TextCondition]
  AnyOf get anyOf;

  DaySearchRequestConditionsInner._();

  factory DaySearchRequestConditionsInner(
          [void updates(DaySearchRequestConditionsInnerBuilder b)]) =
      _$DaySearchRequestConditionsInner;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(DaySearchRequestConditionsInnerBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<DaySearchRequestConditionsInner> get serializer =>
      _$DaySearchRequestConditionsInnerSerializer();
}

class _$DaySearchRequestConditionsInnerSerializer
    implements PrimitiveSerializer<DaySearchRequestConditionsInner> {
  @override
  final Iterable<Type> types = const [
    DaySearchRequestConditionsInner,
    _$DaySearchRequestConditionsInner
  ];

  @override
  final String wireName = r'DaySearchRequestConditionsInner';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    DaySearchRequestConditionsInner object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {}

  @override
  Object serialize(
    Serializers serializers,
    DaySearchRequestConditionsInner object, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final anyOf = object.anyOf;
    return serializers.serialize(anyOf,
        specifiedType: FullType(
            AnyOf, anyOf.valueTypes.map((type) => FullType(type)).toList()))!;
  }

  @override
  DaySearchRequestConditionsInner deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = DaySearchRequestConditionsInnerBuilder();
    Object? anyOfDataSrc;
    final targetType = const FullType(AnyOf, [
      FullType(NumberCondition),
      FullType(TextCondition),
    ]);
    anyOfDataSrc = serialized;
    result.anyOf = serializers.deserialize(anyOfDataSrc,
        specifiedType: targetType) as AnyOf;
    return result.build();
  }
}

class DaySearchRequestConditionsInnerFieldEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'notes')
  static const DaySearchRequestConditionsInnerFieldEnum notes =
      _$daySearchRequestConditionsInnerFieldEnum_notes;
  @BuiltValueEnumConst(wireName: r'bookmarks')
  static const DaySearchRequestConditionsInnerFieldEnum bookmarks =
      _$daySearchRequestConditionsInnerFieldEnum_bookmarks;

  static Serializer<DaySearchRequestConditionsInnerFieldEnum> get serializer =>
      _$daySearchRequestConditionsInnerFieldEnumSerializer;

  const DaySearchRequestConditionsInnerFieldEnum._(String name) : super(name);

  static BuiltSet<DaySearchRequestConditionsInnerFieldEnum> get values =>
      _$daySearchRequestConditionsInnerFieldEnumValues;
  static DaySearchRequestConditionsInnerFieldEnum valueOf(String name) =>
      _$daySearchRequestConditionsInnerFieldEnumValueOf(name);
}

class DaySearchRequestConditionsInnerOpEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'exists')
  static const DaySearchRequestConditionsInnerOpEnum exists =
      _$daySearchRequestConditionsInnerOpEnum_exists;
  @BuiltValueEnumConst(wireName: r'contains')
  static const DaySearchRequestConditionsInnerOpEnum contains =
      _$daySearchRequestConditionsInnerOpEnum_contains;

  static Serializer<DaySearchRequestConditionsInnerOpEnum> get serializer =>
      _$daySearchRequestConditionsInnerOpEnumSerializer;

  const DaySearchRequestConditionsInnerOpEnum._(String name) : super(name);

  static BuiltSet<DaySearchRequestConditionsInnerOpEnum> get values =>
      _$daySearchRequestConditionsInnerOpEnumValues;
  static DaySearchRequestConditionsInnerOpEnum valueOf(String name) =>
      _$daySearchRequestConditionsInnerOpEnumValueOf(name);
}
