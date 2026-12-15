//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/journal_weight.dart';
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/night_bookmark_read.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'night_journal_read.g.dart';

/// The user's own data for one night.
///
/// Properties:
/// * [bmi]
/// * [bookmarks]
/// * [feeling]
/// * [notes]
/// * [weight]
@BuiltValue()
abstract class NightJournalRead
    implements Built<NightJournalRead, NightJournalReadBuilder> {
  @BuiltValueField(wireName: r'bmi')
  num? get bmi;

  @BuiltValueField(wireName: r'bookmarks')
  BuiltList<NightBookmarkRead>? get bookmarks;

  @BuiltValueField(wireName: r'feeling')
  int? get feeling;

  @BuiltValueField(wireName: r'notes')
  String? get notes;

  @BuiltValueField(wireName: r'weight')
  JournalWeight? get weight;

  NightJournalRead._();

  factory NightJournalRead([void updates(NightJournalReadBuilder b)]) =
      _$NightJournalRead;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(NightJournalReadBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<NightJournalRead> get serializer =>
      _$NightJournalReadSerializer();
}

class _$NightJournalReadSerializer
    implements PrimitiveSerializer<NightJournalRead> {
  @override
  final Iterable<Type> types = const [NightJournalRead, _$NightJournalRead];

  @override
  final String wireName = r'NightJournalRead';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    NightJournalRead object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.bmi != null) {
      yield r'bmi';
      yield serializers.serialize(
        object.bmi,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.bookmarks != null) {
      yield r'bookmarks';
      yield serializers.serialize(
        object.bookmarks,
        specifiedType: const FullType(BuiltList, [FullType(NightBookmarkRead)]),
      );
    }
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
    if (object.weight != null) {
      yield r'weight';
      yield serializers.serialize(
        object.weight,
        specifiedType: const FullType.nullable(JournalWeight),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    NightJournalRead object, {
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
    required NightJournalReadBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'bmi':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.bmi = valueDes;
          break;
        case r'bookmarks':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType(BuiltList, [FullType(NightBookmarkRead)]),
          ) as BuiltList<NightBookmarkRead>;
          result.bookmarks.replace(valueDes);
          break;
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
        case r'weight':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(JournalWeight),
          ) as JournalWeight?;
          if (valueDes == null) continue;
          result.weight.replace(valueDes);
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  NightJournalRead deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = NightJournalReadBuilder();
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
