//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'text_condition.g.dart';

/// Notes or bookmark notes that exist, or contain text (case-insensitive).
///
/// Properties:
/// * [field]
/// * [op]
/// * [value]
@BuiltValue()
abstract class TextCondition
    implements Built<TextCondition, TextConditionBuilder> {
  @BuiltValueField(wireName: r'field')
  TextConditionFieldEnum get field;
  // enum fieldEnum {  notes,  bookmarks,  };

  @BuiltValueField(wireName: r'op')
  TextConditionOpEnum get op;
  // enum opEnum {  exists,  contains,  };

  @BuiltValueField(wireName: r'value')
  String? get value;

  TextCondition._();

  factory TextCondition([void updates(TextConditionBuilder b)]) =
      _$TextCondition;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(TextConditionBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<TextCondition> get serializer =>
      _$TextConditionSerializer();
}

class _$TextConditionSerializer implements PrimitiveSerializer<TextCondition> {
  @override
  final Iterable<Type> types = const [TextCondition, _$TextCondition];

  @override
  final String wireName = r'TextCondition';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    TextCondition object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'field';
    yield serializers.serialize(
      object.field,
      specifiedType: const FullType(TextConditionFieldEnum),
    );
    yield r'op';
    yield serializers.serialize(
      object.op,
      specifiedType: const FullType(TextConditionOpEnum),
    );
    if (object.value != null) {
      yield r'value';
      yield serializers.serialize(
        object.value,
        specifiedType: const FullType.nullable(String),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    TextCondition object, {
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
    required TextConditionBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'field':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(TextConditionFieldEnum),
          ) as TextConditionFieldEnum;
          result.field = valueDes;
          break;
        case r'op':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(TextConditionOpEnum),
          ) as TextConditionOpEnum;
          result.op = valueDes;
          break;
        case r'value':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.value = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  TextCondition deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = TextConditionBuilder();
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

class TextConditionFieldEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'notes')
  static const TextConditionFieldEnum notes = _$textConditionFieldEnum_notes;
  @BuiltValueEnumConst(wireName: r'bookmarks')
  static const TextConditionFieldEnum bookmarks =
      _$textConditionFieldEnum_bookmarks;

  static Serializer<TextConditionFieldEnum> get serializer =>
      _$textConditionFieldEnumSerializer;

  const TextConditionFieldEnum._(String name) : super(name);

  static BuiltSet<TextConditionFieldEnum> get values =>
      _$textConditionFieldEnumValues;
  static TextConditionFieldEnum valueOf(String name) =>
      _$textConditionFieldEnumValueOf(name);
}

class TextConditionOpEnum extends EnumClass {
  @BuiltValueEnumConst(wireName: r'exists')
  static const TextConditionOpEnum exists = _$textConditionOpEnum_exists;
  @BuiltValueEnumConst(wireName: r'contains')
  static const TextConditionOpEnum contains = _$textConditionOpEnum_contains;

  static Serializer<TextConditionOpEnum> get serializer =>
      _$textConditionOpEnumSerializer;

  const TextConditionOpEnum._(String name) : super(name);

  static BuiltSet<TextConditionOpEnum> get values =>
      _$textConditionOpEnumValues;
  static TextConditionOpEnum valueOf(String name) =>
      _$textConditionOpEnumValueOf(name);
}
