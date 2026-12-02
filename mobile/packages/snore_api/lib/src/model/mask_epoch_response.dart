//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/date.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'mask_epoch_response.g.dart';

/// A contiguous run of nights sharing one device-reported mask type.  style is the normalized mask_log-style value (None when the device value is unrecognized).  device_id identifies the reporting device for multi-device installs.
///
/// Properties:
/// * [daysCount]
/// * [deviceId]
/// * [deviceName]
/// * [endDate]
/// * [maskType]
/// * [startDate]
/// * [style]
@BuiltValue()
abstract class MaskEpochResponse
    implements Built<MaskEpochResponse, MaskEpochResponseBuilder> {
  @BuiltValueField(wireName: r'days_count')
  int get daysCount;

  @BuiltValueField(wireName: r'device_id')
  int? get deviceId;

  @BuiltValueField(wireName: r'device_name')
  String? get deviceName;

  @BuiltValueField(wireName: r'end_date')
  Date get endDate;

  @BuiltValueField(wireName: r'mask_type')
  String get maskType;

  @BuiltValueField(wireName: r'start_date')
  Date get startDate;

  @BuiltValueField(wireName: r'style')
  String? get style;

  MaskEpochResponse._();

  factory MaskEpochResponse([void updates(MaskEpochResponseBuilder b)]) =
      _$MaskEpochResponse;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(MaskEpochResponseBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<MaskEpochResponse> get serializer =>
      _$MaskEpochResponseSerializer();
}

class _$MaskEpochResponseSerializer
    implements PrimitiveSerializer<MaskEpochResponse> {
  @override
  final Iterable<Type> types = const [MaskEpochResponse, _$MaskEpochResponse];

  @override
  final String wireName = r'MaskEpochResponse';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    MaskEpochResponse object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'days_count';
    yield serializers.serialize(
      object.daysCount,
      specifiedType: const FullType(int),
    );
    yield r'device_id';
    yield object.deviceId == null
        ? null
        : serializers.serialize(
            object.deviceId,
            specifiedType: const FullType.nullable(int),
          );
    yield r'device_name';
    yield object.deviceName == null
        ? null
        : serializers.serialize(
            object.deviceName,
            specifiedType: const FullType.nullable(String),
          );
    yield r'end_date';
    yield serializers.serialize(
      object.endDate,
      specifiedType: const FullType(Date),
    );
    yield r'mask_type';
    yield serializers.serialize(
      object.maskType,
      specifiedType: const FullType(String),
    );
    yield r'start_date';
    yield serializers.serialize(
      object.startDate,
      specifiedType: const FullType(Date),
    );
    yield r'style';
    yield object.style == null
        ? null
        : serializers.serialize(
            object.style,
            specifiedType: const FullType.nullable(String),
          );
  }

  @override
  Object serialize(
    Serializers serializers,
    MaskEpochResponse object, {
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
    required MaskEpochResponseBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'days_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.daysCount = valueDes;
          break;
        case r'device_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.deviceId = valueDes;
          break;
        case r'device_name':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.deviceName = valueDes;
          break;
        case r'end_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(Date),
          ) as Date;
          result.endDate = valueDes;
          break;
        case r'mask_type':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.maskType = valueDes;
          break;
        case r'start_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(Date),
          ) as Date;
          result.startDate = valueDes;
          break;
        case r'style':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.style = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  MaskEpochResponse deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = MaskEpochResponseBuilder();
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
