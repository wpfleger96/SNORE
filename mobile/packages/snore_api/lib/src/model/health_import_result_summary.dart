//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'health_import_result_summary.g.dart';

/// Summary of an Apple Health import result attached to a pipeline job.
///
/// Properties:
/// * [inserted]
/// * [nightsRecomputed]
/// * [skipped]
@BuiltValue()
abstract class HealthImportResultSummary
    implements
        Built<HealthImportResultSummary, HealthImportResultSummaryBuilder> {
  @BuiltValueField(wireName: r'inserted')
  int get inserted;

  @BuiltValueField(wireName: r'nights_recomputed')
  int get nightsRecomputed;

  @BuiltValueField(wireName: r'skipped')
  int get skipped;

  HealthImportResultSummary._();

  factory HealthImportResultSummary(
          [void updates(HealthImportResultSummaryBuilder b)]) =
      _$HealthImportResultSummary;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(HealthImportResultSummaryBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<HealthImportResultSummary> get serializer =>
      _$HealthImportResultSummarySerializer();
}

class _$HealthImportResultSummarySerializer
    implements PrimitiveSerializer<HealthImportResultSummary> {
  @override
  final Iterable<Type> types = const [
    HealthImportResultSummary,
    _$HealthImportResultSummary
  ];

  @override
  final String wireName = r'HealthImportResultSummary';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    HealthImportResultSummary object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'inserted';
    yield serializers.serialize(
      object.inserted,
      specifiedType: const FullType(int),
    );
    yield r'nights_recomputed';
    yield serializers.serialize(
      object.nightsRecomputed,
      specifiedType: const FullType(int),
    );
    yield r'skipped';
    yield serializers.serialize(
      object.skipped,
      specifiedType: const FullType(int),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    HealthImportResultSummary object, {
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
    required HealthImportResultSummaryBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'inserted':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.inserted = valueDes;
          break;
        case r'nights_recomputed':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.nightsRecomputed = valueDes;
          break;
        case r'skipped':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.skipped = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  HealthImportResultSummary deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = HealthImportResultSummaryBuilder();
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
