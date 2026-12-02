//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'display_name_request.g.dart';

/// DisplayNameRequest
///
/// Properties:
/// * [displayName]
@BuiltValue()
abstract class DisplayNameRequest
    implements Built<DisplayNameRequest, DisplayNameRequestBuilder> {
  @BuiltValueField(wireName: r'display_name')
  String? get displayName;

  DisplayNameRequest._();

  factory DisplayNameRequest([void updates(DisplayNameRequestBuilder b)]) =
      _$DisplayNameRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(DisplayNameRequestBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<DisplayNameRequest> get serializer =>
      _$DisplayNameRequestSerializer();
}

class _$DisplayNameRequestSerializer
    implements PrimitiveSerializer<DisplayNameRequest> {
  @override
  final Iterable<Type> types = const [DisplayNameRequest, _$DisplayNameRequest];

  @override
  final String wireName = r'DisplayNameRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    DisplayNameRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'display_name';
    yield object.displayName == null
        ? null
        : serializers.serialize(
            object.displayName,
            specifiedType: const FullType.nullable(String),
          );
  }

  @override
  Object serialize(
    Serializers serializers,
    DisplayNameRequest object, {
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
    required DisplayNameRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'display_name':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.displayName = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  DisplayNameRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = DisplayNameRequestBuilder();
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
