//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/night_segment.dart';
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'night_channel.g.dart';

/// One channel across a night's enabled sessions.
///
/// Properties:
/// * [categorical] - Codes: draw as steps with integer ticks
/// * [deviceId]
/// * [returnedSamples]
/// * [sampleRate]
/// * [segments] - One per enabled session that recorded the channel, by start
/// * [thinning] - none: every sample; lttb: thinned; run_starts: each code change kept (exact as steps); unavailable: too many code changes for max_points, no samples returned
/// * [tooDense] - thinning is unavailable
/// * [totalSamples] - Samples inside the window
/// * [unit]
@BuiltValue()
abstract class NightChannel
    implements Built<NightChannel, NightChannelBuilder> {
  /// Codes: draw as steps with integer ticks
  @BuiltValueField(wireName: r'categorical')
  bool get categorical;

  @BuiltValueField(wireName: r'device_id')
  int get deviceId;

  @BuiltValueField(wireName: r'returned_samples')
  int get returnedSamples;

  @BuiltValueField(wireName: r'sample_rate')
  num get sampleRate;

  /// One per enabled session that recorded the channel, by start
  @BuiltValueField(wireName: r'segments')
  BuiltList<NightSegment> get segments;

  /// none: every sample; lttb: thinned; run_starts: each code change kept (exact as steps); unavailable: too many code changes for max_points, no samples returned
  @BuiltValueField(wireName: r'thinning')
  NightChannelThinningEnum get thinning;
  // enum thinningEnum {  none,  lttb,  run_starts,  unavailable,  };

  /// thinning is unavailable
  @BuiltValueField(wireName: r'too_dense')
  bool get tooDense;

  /// Samples inside the window
  @BuiltValueField(wireName: r'total_samples')
  int get totalSamples;

  @BuiltValueField(wireName: r'unit')
  String get unit;

  NightChannel._();

  factory NightChannel([void updates(NightChannelBuilder b)]) = _$NightChannel;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(NightChannelBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<NightChannel> get serializer => _$NightChannelSerializer();
}

class _$NightChannelSerializer implements PrimitiveSerializer<NightChannel> {
  @override
  final Iterable<Type> types = const [NightChannel, _$NightChannel];

  @override
  final String wireName = r'NightChannel';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    NightChannel object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'categorical';
    yield serializers.serialize(
      object.categorical,
      specifiedType: const FullType(bool),
    );
    yield r'device_id';
    yield serializers.serialize(
      object.deviceId,
      specifiedType: const FullType(int),
    );
    yield r'returned_samples';
    yield serializers.serialize(
      object.returnedSamples,
      specifiedType: const FullType(int),
    );
    yield r'sample_rate';
    yield serializers.serialize(
      object.sampleRate,
      specifiedType: const FullType(num),
    );
    yield r'segments';
    yield serializers.serialize(
      object.segments,
      specifiedType: const FullType(BuiltList, [FullType(NightSegment)]),
    );
    yield r'thinning';
    yield serializers.serialize(
      object.thinning,
      specifiedType: const FullType(NightChannelThinningEnum),
    );
    yield r'too_dense';
    yield serializers.serialize(
      object.tooDense,
      specifiedType: const FullType(bool),
    );
    yield r'total_samples';
    yield serializers.serialize(
      object.totalSamples,
      specifiedType: const FullType(int),
    );
    yield r'unit';
    yield serializers.serialize(
      object.unit,
      specifiedType: const FullType(String),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    NightChannel object, {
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
    required NightChannelBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'categorical':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.categorical = valueDes;
          break;
        case r'device_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.deviceId = valueDes;
          break;
        case r'returned_samples':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.returnedSamples = valueDes;
          break;
        case r'sample_rate':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.sampleRate = valueDes;
          break;
        case r'segments':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(NightSegment)]),
          ) as BuiltList<NightSegment>;
          result.segments.replace(valueDes);
          break;
        case r'thinning':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(NightChannelThinningEnum),
          ) as NightChannelThinningEnum;
          result.thinning = valueDes;
          break;
        case r'too_dense':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.tooDense = valueDes;
          break;
        case r'total_samples':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.totalSamples = valueDes;
          break;
        case r'unit':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.unit = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  NightChannel deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = NightChannelBuilder();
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

class NightChannelThinningEnum extends EnumClass {
  /// none: every sample; lttb: thinned; run_starts: each code change kept (exact as steps); unavailable: too many code changes for max_points, no samples returned
  @BuiltValueEnumConst(wireName: r'none')
  static const NightChannelThinningEnum none = _$nightChannelThinningEnum_none;

  /// none: every sample; lttb: thinned; run_starts: each code change kept (exact as steps); unavailable: too many code changes for max_points, no samples returned
  @BuiltValueEnumConst(wireName: r'lttb')
  static const NightChannelThinningEnum lttb = _$nightChannelThinningEnum_lttb;

  /// none: every sample; lttb: thinned; run_starts: each code change kept (exact as steps); unavailable: too many code changes for max_points, no samples returned
  @BuiltValueEnumConst(wireName: r'run_starts')
  static const NightChannelThinningEnum runStarts =
      _$nightChannelThinningEnum_runStarts;

  /// none: every sample; lttb: thinned; run_starts: each code change kept (exact as steps); unavailable: too many code changes for max_points, no samples returned
  @BuiltValueEnumConst(wireName: r'unavailable')
  static const NightChannelThinningEnum unavailable =
      _$nightChannelThinningEnum_unavailable;

  static Serializer<NightChannelThinningEnum> get serializer =>
      _$nightChannelThinningEnumSerializer;

  const NightChannelThinningEnum._(String name) : super(name);

  static BuiltSet<NightChannelThinningEnum> get values =>
      _$nightChannelThinningEnumValues;
  static NightChannelThinningEnum valueOf(String name) =>
      _$nightChannelThinningEnumValueOf(name);
}
