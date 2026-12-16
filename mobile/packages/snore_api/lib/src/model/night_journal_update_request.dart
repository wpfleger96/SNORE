//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'night_journal_update_request.g.dart';

/// PATCH body: omitted fields are unchanged; explicit null clears a field.
///
/// Properties:
/// * [feeling]
/// * [notes]
/// * [weightKg]
@BuiltValue()
abstract class NightJournalUpdateRequest
    implements
        Built<NightJournalUpdateRequest, NightJournalUpdateRequestBuilder> {
  @BuiltValueField(wireName: r'feeling')
  int? get feeling;

  @BuiltValueField(wireName: r'notes')
  String? get notes;

  @BuiltValueField(wireName: r'weight_kg')
  num? get weightKg;

  NightJournalUpdateRequest._();

  factory NightJournalUpdateRequest(
          [void updates(NightJournalUpdateRequestBuilder b)]) =
      _$NightJournalUpdateRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(NightJournalUpdateRequestBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<NightJournalUpdateRequest> get serializer =>
      _$NightJournalUpdateRequestSerializer();
}

class _$NightJournalUpdateRequestSerializer
    implements PrimitiveSerializer<NightJournalUpdateRequest> {
  @override
  final Iterable<Type> types = const [
    NightJournalUpdateRequest,
    _$NightJournalUpdateRequest
  ];

  @override
  final String wireName = r'NightJournalUpdateRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    NightJournalUpdateRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.feeling != null) {
      yield r'feeling';
      yield serializers.serialize(
        object.feeling,
        specifiedType: const FullType.nullable(int),
      );
    }
    if (object.notes != null) {
      yield r'notes';
      yield serializers.serialize(
        object.notes,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.weightKg != null) {
      yield r'weight_kg';
      yield serializers.serialize(
        object.weightKg,
        specifiedType: const FullType.nullable(num),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    NightJournalUpdateRequest object, {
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
    required NightJournalUpdateRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'feeling':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.feeling = valueDes;
          break;
        case r'notes':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.notes = valueDes;
          break;
        case r'weight_kg':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.weightKg = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  NightJournalUpdateRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = NightJournalUpdateRequestBuilder();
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
