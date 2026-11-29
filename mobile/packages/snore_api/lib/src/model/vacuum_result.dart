//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'vacuum_result.g.dart';

/// Result of a database vacuum operation.
///
/// Properties:
/// * [sizeAfterMb] - Database size after vacuum in MB
/// * [sizeBeforeMb] - Database size before vacuum in MB
/// * [status] - Operation status ('success')
@BuiltValue()
abstract class VacuumResult
    implements Built<VacuumResult, VacuumResultBuilder> {
  /// Database size after vacuum in MB
  @BuiltValueField(wireName: r'size_after_mb')
  num get sizeAfterMb;

  /// Database size before vacuum in MB
  @BuiltValueField(wireName: r'size_before_mb')
  num get sizeBeforeMb;

  /// Operation status ('success')
  @BuiltValueField(wireName: r'status')
  String get status;

  VacuumResult._();

  factory VacuumResult([void updates(VacuumResultBuilder b)]) = _$VacuumResult;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(VacuumResultBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<VacuumResult> get serializer => _$VacuumResultSerializer();
}

class _$VacuumResultSerializer implements PrimitiveSerializer<VacuumResult> {
  @override
  final Iterable<Type> types = const [VacuumResult, _$VacuumResult];

  @override
  final String wireName = r'VacuumResult';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    VacuumResult object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'size_after_mb';
    yield serializers.serialize(
      object.sizeAfterMb,
      specifiedType: const FullType(num),
    );
    yield r'size_before_mb';
    yield serializers.serialize(
      object.sizeBeforeMb,
      specifiedType: const FullType(num),
    );
    yield r'status';
    yield serializers.serialize(
      object.status,
      specifiedType: const FullType(String),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    VacuumResult object, {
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
    required VacuumResultBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'size_after_mb':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.sizeAfterMb = valueDes;
          break;
        case r'size_before_mb':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.sizeBeforeMb = valueDes;
          break;
        case r'status':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.status = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  VacuumResult deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = VacuumResultBuilder();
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
