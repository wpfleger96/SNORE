//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/date.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'rescan_request.g.dart';

/// RescanRequest
///
/// Properties:
/// * [analyze] - Queue analysis for the imported sessions
/// * [force] - Delete and recreate every matched session that already exists, including its analysis and breath rows. Disabled sessions stay disabled.
/// * [fromDate]
/// * [profileId]
/// * [toDate]
@BuiltValue()
abstract class RescanRequest
    implements Built<RescanRequest, RescanRequestBuilder> {
  /// Queue analysis for the imported sessions
  @BuiltValueField(wireName: r'analyze')
  bool? get analyze;

  /// Delete and recreate every matched session that already exists, including its analysis and breath rows. Disabled sessions stay disabled.
  @BuiltValueField(wireName: r'force')
  bool? get force;

  @BuiltValueField(wireName: r'from_date')
  Date? get fromDate;

  @BuiltValueField(wireName: r'profile_id')
  int? get profileId;

  @BuiltValueField(wireName: r'to_date')
  Date? get toDate;

  RescanRequest._();

  factory RescanRequest([void updates(RescanRequestBuilder b)]) =
      _$RescanRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(RescanRequestBuilder b) => b
    ..analyze = true
    ..force = false;

  @BuiltValueSerializer(custom: true)
  static Serializer<RescanRequest> get serializer =>
      _$RescanRequestSerializer();
}

class _$RescanRequestSerializer implements PrimitiveSerializer<RescanRequest> {
  @override
  final Iterable<Type> types = const [RescanRequest, _$RescanRequest];

  @override
  final String wireName = r'RescanRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    RescanRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.analyze != null) {
      yield r'analyze';
      yield serializers.serialize(
        object.analyze,
        specifiedType: const FullType(bool),
      );
    }
    if (object.force != null) {
      yield r'force';
      yield serializers.serialize(
        object.force,
        specifiedType: const FullType(bool),
      );
    }
    if (object.fromDate != null) {
      yield r'from_date';
      yield serializers.serialize(
        object.fromDate,
        specifiedType: const FullType.nullable(Date),
      );
    }
    if (object.profileId != null) {
      yield r'profile_id';
      yield serializers.serialize(
        object.profileId,
        specifiedType: const FullType.nullable(int),
      );
    }
    if (object.toDate != null) {
      yield r'to_date';
      yield serializers.serialize(
        object.toDate,
        specifiedType: const FullType.nullable(Date),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    RescanRequest object, {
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
    required RescanRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'analyze':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.analyze = valueDes;
          break;
        case r'force':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.force = valueDes;
          break;
        case r'from_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(Date),
          ) as Date?;
          if (valueDes == null) continue;
          result.fromDate = valueDes;
          break;
        case r'profile_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.profileId = valueDes;
          break;
        case r'to_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(Date),
          ) as Date?;
          if (valueDes == null) continue;
          result.toDate = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  RescanRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = RescanRequestBuilder();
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
