//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'setting_change_entry.g.dart';

/// A single setting that changed between two consecutive sessions.
///
/// Properties:
/// * [key]
/// * [newValue]
/// * [oldValue]
@BuiltValue()
abstract class SettingChangeEntry
    implements Built<SettingChangeEntry, SettingChangeEntryBuilder> {
  @BuiltValueField(wireName: r'key')
  String get key;

  @BuiltValueField(wireName: r'new_value')
  String? get newValue;

  @BuiltValueField(wireName: r'old_value')
  String? get oldValue;

  SettingChangeEntry._();

  factory SettingChangeEntry([void updates(SettingChangeEntryBuilder b)]) =
      _$SettingChangeEntry;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(SettingChangeEntryBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<SettingChangeEntry> get serializer =>
      _$SettingChangeEntrySerializer();
}

class _$SettingChangeEntrySerializer
    implements PrimitiveSerializer<SettingChangeEntry> {
  @override
  final Iterable<Type> types = const [SettingChangeEntry, _$SettingChangeEntry];

  @override
  final String wireName = r'SettingChangeEntry';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    SettingChangeEntry object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'key';
    yield serializers.serialize(
      object.key,
      specifiedType: const FullType(String),
    );
    yield r'new_value';
    yield object.newValue == null
        ? null
        : serializers.serialize(
            object.newValue,
            specifiedType: const FullType.nullable(String),
          );
    yield r'old_value';
    yield object.oldValue == null
        ? null
        : serializers.serialize(
            object.oldValue,
            specifiedType: const FullType.nullable(String),
          );
  }

  @override
  Object serialize(
    Serializers serializers,
    SettingChangeEntry object, {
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
    required SettingChangeEntryBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'key':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.key = valueDes;
          break;
        case r'new_value':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.newValue = valueDes;
          break;
        case r'old_value':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.oldValue = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  SettingChangeEntry deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = SettingChangeEntryBuilder();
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
