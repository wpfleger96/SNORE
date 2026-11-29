//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'connect_ticket_response.g.dart';

/// ConnectTicketResponse
///
/// Properties:
/// * [ticket]
@BuiltValue()
abstract class ConnectTicketResponse
    implements Built<ConnectTicketResponse, ConnectTicketResponseBuilder> {
  @BuiltValueField(wireName: r'ticket')
  String get ticket;

  ConnectTicketResponse._();

  factory ConnectTicketResponse(
      [void updates(ConnectTicketResponseBuilder b)]) = _$ConnectTicketResponse;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(ConnectTicketResponseBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<ConnectTicketResponse> get serializer =>
      _$ConnectTicketResponseSerializer();
}

class _$ConnectTicketResponseSerializer
    implements PrimitiveSerializer<ConnectTicketResponse> {
  @override
  final Iterable<Type> types = const [
    ConnectTicketResponse,
    _$ConnectTicketResponse
  ];

  @override
  final String wireName = r'ConnectTicketResponse';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    ConnectTicketResponse object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'ticket';
    yield serializers.serialize(
      object.ticket,
      specifiedType: const FullType(String),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    ConnectTicketResponse object, {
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
    required ConnectTicketResponseBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'ticket':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.ticket = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  ConnectTicketResponse deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = ConnectTicketResponseBuilder();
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
