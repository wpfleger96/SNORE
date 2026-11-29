//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'precheck_file_entry.g.dart';

/// PrecheckFileEntry
///
/// Properties:
/// * [path]
/// * [size]
@BuiltValue()
abstract class PrecheckFileEntry
    implements Built<PrecheckFileEntry, PrecheckFileEntryBuilder> {
  @BuiltValueField(wireName: r'path')
  String get path;

  @BuiltValueField(wireName: r'size')
  int get size;

  PrecheckFileEntry._();

  factory PrecheckFileEntry([void updates(PrecheckFileEntryBuilder b)]) =
      _$PrecheckFileEntry;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(PrecheckFileEntryBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<PrecheckFileEntry> get serializer =>
      _$PrecheckFileEntrySerializer();
}

class _$PrecheckFileEntrySerializer
    implements PrimitiveSerializer<PrecheckFileEntry> {
  @override
  final Iterable<Type> types = const [PrecheckFileEntry, _$PrecheckFileEntry];

  @override
  final String wireName = r'PrecheckFileEntry';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    PrecheckFileEntry object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'path';
    yield serializers.serialize(
      object.path,
      specifiedType: const FullType(String),
    );
    yield r'size';
    yield serializers.serialize(
      object.size,
      specifiedType: const FullType(int),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    PrecheckFileEntry object, {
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
    required PrecheckFileEntryBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'path':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.path = valueDes;
          break;
        case r'size':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.size = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  PrecheckFileEntry deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = PrecheckFileEntryBuilder();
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
