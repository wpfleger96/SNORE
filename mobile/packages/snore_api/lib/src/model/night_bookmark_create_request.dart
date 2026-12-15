//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'night_bookmark_create_request.g.dart';

/// NightBookmarkCreateRequest
///
/// Properties:
/// * [endTime] - Device wall-clock end
/// * [note]
/// * [startTime] - Device wall-clock start
@BuiltValue()
abstract class NightBookmarkCreateRequest
    implements
        Built<NightBookmarkCreateRequest, NightBookmarkCreateRequestBuilder> {
  /// Device wall-clock end
  @BuiltValueField(wireName: r'end_time')
  DateTime get endTime;

  @BuiltValueField(wireName: r'note')
  String? get note;

  /// Device wall-clock start
  @BuiltValueField(wireName: r'start_time')
  DateTime get startTime;

  NightBookmarkCreateRequest._();

  factory NightBookmarkCreateRequest(
          [void updates(NightBookmarkCreateRequestBuilder b)]) =
      _$NightBookmarkCreateRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(NightBookmarkCreateRequestBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<NightBookmarkCreateRequest> get serializer =>
      _$NightBookmarkCreateRequestSerializer();
}

class _$NightBookmarkCreateRequestSerializer
    implements PrimitiveSerializer<NightBookmarkCreateRequest> {
  @override
  final Iterable<Type> types = const [
    NightBookmarkCreateRequest,
    _$NightBookmarkCreateRequest
  ];

  @override
  final String wireName = r'NightBookmarkCreateRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    NightBookmarkCreateRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'end_time';
    yield serializers.serialize(
      object.endTime,
      specifiedType: const FullType(DateTime),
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
    NightBookmarkCreateRequest object, {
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
    required NightBookmarkCreateRequestBuilder result,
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
  NightBookmarkCreateRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = NightBookmarkCreateRequestBuilder();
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
