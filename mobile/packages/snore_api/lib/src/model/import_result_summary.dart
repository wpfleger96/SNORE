//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/import_source_result_summary.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'import_result_summary.g.dart';

/// Trimmed ImportResult excluding imported_session_ids (poll-bandwidth).
///
/// Properties:
/// * [sources]
/// * [totalFailed]
/// * [totalImported]
/// * [totalSkipped]
/// * [warnings]
@BuiltValue()
abstract class ImportResultSummary
    implements Built<ImportResultSummary, ImportResultSummaryBuilder> {
  @BuiltValueField(wireName: r'sources')
  BuiltList<ImportSourceResultSummary> get sources;

  @BuiltValueField(wireName: r'total_failed')
  int get totalFailed;

  @BuiltValueField(wireName: r'total_imported')
  int get totalImported;

  @BuiltValueField(wireName: r'total_skipped')
  int get totalSkipped;

  @BuiltValueField(wireName: r'warnings')
  BuiltList<String> get warnings;

  ImportResultSummary._();

  factory ImportResultSummary([void updates(ImportResultSummaryBuilder b)]) =
      _$ImportResultSummary;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(ImportResultSummaryBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<ImportResultSummary> get serializer =>
      _$ImportResultSummarySerializer();
}

class _$ImportResultSummarySerializer
    implements PrimitiveSerializer<ImportResultSummary> {
  @override
  final Iterable<Type> types = const [
    ImportResultSummary,
    _$ImportResultSummary
  ];

  @override
  final String wireName = r'ImportResultSummary';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    ImportResultSummary object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'sources';
    yield serializers.serialize(
      object.sources,
      specifiedType:
          const FullType(BuiltList, [FullType(ImportSourceResultSummary)]),
    );
    yield r'total_failed';
    yield serializers.serialize(
      object.totalFailed,
      specifiedType: const FullType(int),
    );
    yield r'total_imported';
    yield serializers.serialize(
      object.totalImported,
      specifiedType: const FullType(int),
    );
    yield r'total_skipped';
    yield serializers.serialize(
      object.totalSkipped,
      specifiedType: const FullType(int),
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
    ImportResultSummary object, {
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
    required ImportResultSummaryBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'sources':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(
                BuiltList, [FullType(ImportSourceResultSummary)]),
          ) as BuiltList<ImportSourceResultSummary>;
          result.sources.replace(valueDes);
          break;
        case r'total_failed':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.totalFailed = valueDes;
          break;
        case r'total_imported':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.totalImported = valueDes;
          break;
        case r'total_skipped':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.totalSkipped = valueDes;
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
  ImportResultSummary deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = ImportResultSummaryBuilder();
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
