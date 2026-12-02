//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'import_source.g.dart';

/// Detected data source for import.
///
/// Properties:
/// * [dataRoot]
/// * [deviceSerial]
/// * [parserName] - Parser identifier (e.g., 'resmed')
/// * [profileName]
/// * [rootPath] - Root path of data source
/// * [structureType]
@BuiltValue()
abstract class ImportSource
    implements Built<ImportSource, ImportSourceBuilder> {
  @BuiltValueField(wireName: r'data_root')
  String? get dataRoot;

  @BuiltValueField(wireName: r'device_serial')
  String? get deviceSerial;

  /// Parser identifier (e.g., 'resmed')
  @BuiltValueField(wireName: r'parser_name')
  String get parserName;

  @BuiltValueField(wireName: r'profile_name')
  String? get profileName;

  /// Root path of data source
  @BuiltValueField(wireName: r'root_path')
  String get rootPath;

  @BuiltValueField(wireName: r'structure_type')
  String? get structureType;

  ImportSource._();

  factory ImportSource([void updates(ImportSourceBuilder b)]) = _$ImportSource;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(ImportSourceBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<ImportSource> get serializer => _$ImportSourceSerializer();
}

class _$ImportSourceSerializer implements PrimitiveSerializer<ImportSource> {
  @override
  final Iterable<Type> types = const [ImportSource, _$ImportSource];

  @override
  final String wireName = r'ImportSource';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    ImportSource object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.dataRoot != null) {
      yield r'data_root';
      yield serializers.serialize(
        object.dataRoot,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.deviceSerial != null) {
      yield r'device_serial';
      yield serializers.serialize(
        object.deviceSerial,
        specifiedType: const FullType.nullable(String),
      );
    }
    yield r'parser_name';
    yield serializers.serialize(
      object.parserName,
      specifiedType: const FullType(String),
    );
    if (object.profileName != null) {
      yield r'profile_name';
      yield serializers.serialize(
        object.profileName,
        specifiedType: const FullType.nullable(String),
      );
    }
    yield r'root_path';
    yield serializers.serialize(
      object.rootPath,
      specifiedType: const FullType(String),
    );
    if (object.structureType != null) {
      yield r'structure_type';
      yield serializers.serialize(
        object.structureType,
        specifiedType: const FullType.nullable(String),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    ImportSource object, {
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
    required ImportSourceBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'data_root':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.dataRoot = valueDes;
          break;
        case r'device_serial':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.deviceSerial = valueDes;
          break;
        case r'parser_name':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.parserName = valueDes;
          break;
        case r'profile_name':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.profileName = valueDes;
          break;
        case r'root_path':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.rootPath = valueDes;
          break;
        case r'structure_type':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.structureType = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  ImportSource deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = ImportSourceBuilder();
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
