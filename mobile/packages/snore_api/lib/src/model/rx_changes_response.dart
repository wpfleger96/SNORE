//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/rx_setting_change.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'rx_changes_response.g.dart';

/// All settings changes across all devices, sorted by (date, device_id, key).
///
/// Properties:
/// * [changes]
@BuiltValue()
abstract class RxChangesResponse
    implements Built<RxChangesResponse, RxChangesResponseBuilder> {
  @BuiltValueField(wireName: r'changes')
  BuiltList<RxSettingChange> get changes;

  RxChangesResponse._();

  factory RxChangesResponse([void updates(RxChangesResponseBuilder b)]) =
      _$RxChangesResponse;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(RxChangesResponseBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<RxChangesResponse> get serializer =>
      _$RxChangesResponseSerializer();
}

class _$RxChangesResponseSerializer
    implements PrimitiveSerializer<RxChangesResponse> {
  @override
  final Iterable<Type> types = const [RxChangesResponse, _$RxChangesResponse];

  @override
  final String wireName = r'RxChangesResponse';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    RxChangesResponse object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'changes';
    yield serializers.serialize(
      object.changes,
      specifiedType: const FullType(BuiltList, [FullType(RxSettingChange)]),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    RxChangesResponse object, {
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
    required RxChangesResponseBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'changes':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType(BuiltList, [FullType(RxSettingChange)]),
          ) as BuiltList<RxSettingChange>;
          result.changes.replace(valueDes);
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  RxChangesResponse deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = RxChangesResponseBuilder();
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
