//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/setting_change_entry.dart';
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/date.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'settings_change.g.dart';

/// Settings that changed for a particular session relative to the prior one.
///
/// Properties:
/// * [changes]
/// * [date]
/// * [sessionId]
@BuiltValue()
abstract class SettingsChange
    implements Built<SettingsChange, SettingsChangeBuilder> {
  @BuiltValueField(wireName: r'changes')
  BuiltList<SettingChangeEntry> get changes;

  @BuiltValueField(wireName: r'date')
  Date get date;

  @BuiltValueField(wireName: r'session_id')
  int get sessionId;

  SettingsChange._();

  factory SettingsChange([void updates(SettingsChangeBuilder b)]) =
      _$SettingsChange;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(SettingsChangeBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<SettingsChange> get serializer =>
      _$SettingsChangeSerializer();
}

class _$SettingsChangeSerializer
    implements PrimitiveSerializer<SettingsChange> {
  @override
  final Iterable<Type> types = const [SettingsChange, _$SettingsChange];

  @override
  final String wireName = r'SettingsChange';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    SettingsChange object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'changes';
    yield serializers.serialize(
      object.changes,
      specifiedType: const FullType(BuiltList, [FullType(SettingChangeEntry)]),
    );
    yield r'date';
    yield serializers.serialize(
      object.date,
      specifiedType: const FullType(Date),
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
    SettingsChange object, {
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
    required SettingsChangeBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'changes':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType(BuiltList, [FullType(SettingChangeEntry)]),
          ) as BuiltList<SettingChangeEntry>;
          result.changes.replace(valueDes);
          break;
        case r'date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(Date),
          ) as Date;
          result.date = valueDes;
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
  SettingsChange deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = SettingsChangeBuilder();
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
