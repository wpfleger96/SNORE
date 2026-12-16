//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'night_bookmark_update_request.g.dart';

/// PATCH body: omitted fields are unchanged; explicit null clears the note.
///
/// Properties:
/// * [endTime]
/// * [note]
/// * [startTime]
@BuiltValue()
abstract class NightBookmarkUpdateRequest
    implements
        Built<NightBookmarkUpdateRequest, NightBookmarkUpdateRequestBuilder> {
  @BuiltValueField(wireName: r'end_time')
  DateTime? get endTime;

  @BuiltValueField(wireName: r'note')
  String? get note;

  @BuiltValueField(wireName: r'start_time')
  DateTime? get startTime;

  NightBookmarkUpdateRequest._();

  factory NightBookmarkUpdateRequest(
          [void updates(NightBookmarkUpdateRequestBuilder b)]) =
      _$NightBookmarkUpdateRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(NightBookmarkUpdateRequestBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<NightBookmarkUpdateRequest> get serializer =>
      _$NightBookmarkUpdateRequestSerializer();
}

class _$NightBookmarkUpdateRequestSerializer
    implements PrimitiveSerializer<NightBookmarkUpdateRequest> {
  @override
  final Iterable<Type> types = const [
    NightBookmarkUpdateRequest,
    _$NightBookmarkUpdateRequest
  ];

  @override
  final String wireName = r'NightBookmarkUpdateRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    NightBookmarkUpdateRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.endTime != null) {
      yield r'end_time';
      yield serializers.serialize(
        object.endTime,
        specifiedType: const FullType.nullable(DateTime),
      );
    }
    if (object.note != null) {
      yield r'note';
      yield serializers.serialize(
        object.note,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.startTime != null) {
      yield r'start_time';
      yield serializers.serialize(
        object.startTime,
        specifiedType: const FullType.nullable(DateTime),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    NightBookmarkUpdateRequest object, {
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
    required NightBookmarkUpdateRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'end_time':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(DateTime),
          ) as DateTime?;
          if (valueDes == null) continue;
          result.endTime = valueDes;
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
            specifiedType: const FullType.nullable(DateTime),
          ) as DateTime?;
          if (valueDes == null) continue;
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
  NightBookmarkUpdateRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = NightBookmarkUpdateRequestBuilder();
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
