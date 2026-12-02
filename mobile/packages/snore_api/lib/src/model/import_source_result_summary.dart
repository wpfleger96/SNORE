//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/import_source.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'import_source_result_summary.g.dart';

/// ImportSourceResultSummary
///
/// Properties:
/// * [failed]
/// * [imported]
/// * [skipped]
/// * [source_]
/// * [warnings]
@BuiltValue()
abstract class ImportSourceResultSummary
    implements
        Built<ImportSourceResultSummary, ImportSourceResultSummaryBuilder> {
  @BuiltValueField(wireName: r'failed')
  int get failed;

  @BuiltValueField(wireName: r'imported')
  int get imported;

  @BuiltValueField(wireName: r'skipped')
  int get skipped;

  @BuiltValueField(wireName: r'source')
  ImportSource get source_;

  @BuiltValueField(wireName: r'warnings')
  BuiltList<String> get warnings;

  ImportSourceResultSummary._();

  factory ImportSourceResultSummary(
          [void updates(ImportSourceResultSummaryBuilder b)]) =
      _$ImportSourceResultSummary;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(ImportSourceResultSummaryBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<ImportSourceResultSummary> get serializer =>
      _$ImportSourceResultSummarySerializer();
}

class _$ImportSourceResultSummarySerializer
    implements PrimitiveSerializer<ImportSourceResultSummary> {
  @override
  final Iterable<Type> types = const [
    ImportSourceResultSummary,
    _$ImportSourceResultSummary
  ];

  @override
  final String wireName = r'ImportSourceResultSummary';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    ImportSourceResultSummary object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'failed';
    yield serializers.serialize(
      object.failed,
      specifiedType: const FullType(int),
    );
    yield r'imported';
    yield serializers.serialize(
      object.imported,
      specifiedType: const FullType(int),
    );
    yield r'skipped';
    yield serializers.serialize(
      object.skipped,
      specifiedType: const FullType(int),
    );
    yield r'source';
    yield serializers.serialize(
      object.source_,
      specifiedType: const FullType(ImportSource),
    );
    yield r'warnings';
    yield serializers.serialize(
      object.warnings,
      specifiedType: const FullType(BuiltList, [FullType(String)]),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    ImportSourceResultSummary object, {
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
    required ImportSourceResultSummaryBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'failed':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.failed = valueDes;
          break;
        case r'imported':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.imported = valueDes;
          break;
        case r'skipped':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.skipped = valueDes;
          break;
        case r'source':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(ImportSource),
          ) as ImportSource;
          result.source_.replace(valueDes);
          break;
        case r'warnings':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(String)]),
          ) as BuiltList<String>;
          result.warnings.replace(valueDes);
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  ImportSourceResultSummary deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = ImportSourceResultSummaryBuilder();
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
