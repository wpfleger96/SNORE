//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/date.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'health_kit_batch_result.g.dart';

/// Result of applying one HealthKit sync batch (``POST /health/samples``).  ``inserted`` and ``deleted`` count rows; ``adopted`` and ``skipped_duplicates`` count samples.
///
/// Properties:
/// * [adopted] - Samples newly linked to a row stored before this batch, such as an export.zip row with the same content
/// * [affectedNights] - Nights whose sleep summary was recomputed
/// * [deleted] - Sample rows removed because no UUID maps to them any longer: deleted samples, or the old content of resent samples
/// * [inserted] - Sample rows created for content not stored yet
/// * [skippedDuplicates] - Samples already stored under their UUID with this content
@BuiltValue()
abstract class HealthKitBatchResult
    implements Built<HealthKitBatchResult, HealthKitBatchResultBuilder> {
  /// Samples newly linked to a row stored before this batch, such as an export.zip row with the same content
  @BuiltValueField(wireName: r'adopted')
  int get adopted;

  /// Nights whose sleep summary was recomputed
  @BuiltValueField(wireName: r'affected_nights')
  BuiltList<Date> get affectedNights;

  /// Sample rows removed because no UUID maps to them any longer: deleted samples, or the old content of resent samples
  @BuiltValueField(wireName: r'deleted')
  int get deleted;

  /// Sample rows created for content not stored yet
  @BuiltValueField(wireName: r'inserted')
  int get inserted;

  /// Samples already stored under their UUID with this content
  @BuiltValueField(wireName: r'skipped_duplicates')
  int get skippedDuplicates;

  HealthKitBatchResult._();

  factory HealthKitBatchResult([void updates(HealthKitBatchResultBuilder b)]) =
      _$HealthKitBatchResult;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(HealthKitBatchResultBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<HealthKitBatchResult> get serializer =>
      _$HealthKitBatchResultSerializer();
}

class _$HealthKitBatchResultSerializer
    implements PrimitiveSerializer<HealthKitBatchResult> {
  @override
  final Iterable<Type> types = const [
    HealthKitBatchResult,
    _$HealthKitBatchResult
  ];

  @override
  final String wireName = r'HealthKitBatchResult';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    HealthKitBatchResult object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'adopted';
    yield serializers.serialize(
      object.adopted,
      specifiedType: const FullType(int),
    );
    yield r'affected_nights';
    yield serializers.serialize(
      object.affectedNights,
      specifiedType: const FullType(BuiltList, [FullType(Date)]),
    );
    yield r'deleted';
    yield serializers.serialize(
      object.deleted,
      specifiedType: const FullType(int),
    );
    yield r'inserted';
    yield serializers.serialize(
      object.inserted,
      specifiedType: const FullType(int),
    );
    yield r'skipped_duplicates';
    yield serializers.serialize(
      object.skippedDuplicates,
      specifiedType: const FullType(int),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    HealthKitBatchResult object, {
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
    required HealthKitBatchResultBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'adopted':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.adopted = valueDes;
          break;
        case r'affected_nights':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(Date)]),
          ) as BuiltList<Date>;
          result.affectedNights.replace(valueDes);
          break;
        case r'deleted':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.deleted = valueDes;
          break;
        case r'inserted':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.inserted = valueDes;
          break;
        case r'skipped_duplicates':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.skippedDuplicates = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  HealthKitBatchResult deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = HealthKitBatchResultBuilder();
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
