//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'waveform_info.g.dart';

/// Waveform metadata for listing.
///
/// Properties:
/// * [durationHours] - Recorded duration in hours
/// * [sampleCount] - Number of samples
/// * [sampleRate] - Sample rate (Hz)
/// * [unit]
/// * [waveformType]
@BuiltValue()
abstract class WaveformInfo
    implements Built<WaveformInfo, WaveformInfoBuilder> {
  /// Recorded duration in hours
  @BuiltValueField(wireName: r'duration_hours')
  num get durationHours;

  /// Number of samples
  @BuiltValueField(wireName: r'sample_count')
  int get sampleCount;

  /// Sample rate (Hz)
  @BuiltValueField(wireName: r'sample_rate')
  num get sampleRate;

  @BuiltValueField(wireName: r'unit')
  String? get unit;

  @BuiltValueField(wireName: r'waveform_type')
  String get waveformType;

  WaveformInfo._();

  factory WaveformInfo([void updates(WaveformInfoBuilder b)]) = _$WaveformInfo;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(WaveformInfoBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<WaveformInfo> get serializer => _$WaveformInfoSerializer();
}

class _$WaveformInfoSerializer implements PrimitiveSerializer<WaveformInfo> {
  @override
  final Iterable<Type> types = const [WaveformInfo, _$WaveformInfo];

  @override
  final String wireName = r'WaveformInfo';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    WaveformInfo object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'duration_hours';
    yield serializers.serialize(
      object.durationHours,
      specifiedType: const FullType(num),
    );
    yield r'sample_count';
    yield serializers.serialize(
      object.sampleCount,
      specifiedType: const FullType(int),
    );
    yield r'sample_rate';
    yield serializers.serialize(
      object.sampleRate,
      specifiedType: const FullType(num),
    );
    if (object.unit != null) {
      yield r'unit';
      yield serializers.serialize(
        object.unit,
        specifiedType: const FullType.nullable(String),
      );
    }
    yield r'waveform_type';
    yield serializers.serialize(
      object.waveformType,
      specifiedType: const FullType(String),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    WaveformInfo object, {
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
    required WaveformInfoBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'duration_hours':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.durationHours = valueDes;
          break;
        case r'sample_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sampleCount = valueDes;
          break;
        case r'sample_rate':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.sampleRate = valueDes;
          break;
        case r'unit':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.unit = valueDes;
          break;
        case r'waveform_type':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.waveformType = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  WaveformInfo deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = WaveformInfoBuilder();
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
