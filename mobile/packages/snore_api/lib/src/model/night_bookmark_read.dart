//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/date.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'night_bookmark_read.g.dart';

/// A user-marked time range in one night.
///
/// Properties:
/// * [endTime] - Device wall-clock end
/// * [id]
/// * [nightDate]
/// * [note]
/// * [startTime] - Device wall-clock start
@BuiltValue()
abstract class NightBookmarkRead
    implements Built<NightBookmarkRead, NightBookmarkReadBuilder> {
  /// Device wall-clock end
  @BuiltValueField(wireName: r'end_time')
  DateTime get endTime;

  @BuiltValueField(wireName: r'id')
  int get id;

  @BuiltValueField(wireName: r'night_date')
  Date get nightDate;

  @BuiltValueField(wireName: r'note')
  String? get note;

  /// Device wall-clock start
  @BuiltValueField(wireName: r'start_time')
  DateTime get startTime;

  NightBookmarkRead._();

  factory NightBookmarkRead([void updates(NightBookmarkReadBuilder b)]) =
      _$NightBookmarkRead;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(NightBookmarkReadBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<NightBookmarkRead> get serializer =>
      _$NightBookmarkReadSerializer();
}

class _$NightBookmarkReadSerializer
    implements PrimitiveSerializer<NightBookmarkRead> {
  @override
  final Iterable<Type> types = const [NightBookmarkRead, _$NightBookmarkRead];

  @override
  final String wireName = r'NightBookmarkRead';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    NightBookmarkRead object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'end_time';
    yield serializers.serialize(
      object.endTime,
      specifiedType: const FullType(DateTime),
    );
    yield r'id';
    yield serializers.serialize(
      object.id,
      specifiedType: const FullType(int),
    );
    yield r'night_date';
    yield serializers.serialize(
      object.nightDate,
      specifiedType: const FullType(Date),
    );
    if (object.note != null) {
      yield r'note';
      yield serializers.serialize(
        object.note,
        specifiedType: const FullType.nullable(String),
      );
    }
    yield r'start_time';
    yield serializers.serialize(
      object.startTime,
      specifiedType: const FullType(DateTime),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    NightBookmarkRead object, {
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
    required NightBookmarkReadBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'end_time':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(DateTime),
          ) as DateTime;
          result.endTime = valueDes;
          break;
        case r'id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.id = valueDes;
          break;
        case r'night_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(Date),
          ) as Date;
          result.nightDate = valueDes;
          break;
        case r'note':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.note = valueDes;
          break;
        case r'start_time':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(DateTime),
          ) as DateTime;
          result.startTime = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  NightBookmarkRead deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = NightBookmarkReadBuilder();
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
