//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'waveform_data_response.g.dart';

/// WaveformDataResponse
///
/// Properties:
/// * [categorical] - Codes: draw as steps with integer ticks
/// * [downsampled] - Fewer samples returned than the whole channel holds, including when a window was requested; see thinning for whether LTTB ran
/// * [returnedSamples]
/// * [sampleRate] - Sample rate (Hz)
/// * [thinning] - none: every sample in the window; lttb: thinned; run_starts: each code change kept (exact as steps); unavailable: too many code changes for max_points, no samples returned
/// * [timestamps]
/// * [totalSamples]
/// * [unit]
/// * [values] - Waveform samples (possibly LTTB-downsampled)
@BuiltValue()
abstract class WaveformDataResponse
    implements Built<WaveformDataResponse, WaveformDataResponseBuilder> {
  /// Codes: draw as steps with integer ticks
  @BuiltValueField(wireName: r'categorical')
  bool get categorical;

  /// Fewer samples returned than the whole channel holds, including when a window was requested; see thinning for whether LTTB ran
  @BuiltValueField(wireName: r'downsampled')
  bool get downsampled;

  @BuiltValueField(wireName: r'returned_samples')
  int get returnedSamples;

  /// Sample rate (Hz)
  @BuiltValueField(wireName: r'sample_rate')
  num get sampleRate;

  /// none: every sample in the window; lttb: thinned; run_starts: each code change kept (exact as steps); unavailable: too many code changes for max_points, no samples returned
  @BuiltValueField(wireName: r'thinning')
  WaveformDataResponseThinningEnum get thinning;
  // enum thinningEnum {  none,  lttb,  run_starts,  unavailable,  };

  @BuiltValueField(wireName: r'timestamps')
  BuiltList<num> get timestamps;

  @BuiltValueField(wireName: r'total_samples')
  int get totalSamples;

  @BuiltValueField(wireName: r'unit')
  String get unit;

  /// Waveform samples (possibly LTTB-downsampled)
  @BuiltValueField(wireName: r'values')
  BuiltList<num> get values;

  WaveformDataResponse._();

  factory WaveformDataResponse([void updates(WaveformDataResponseBuilder b)]) =
      _$WaveformDataResponse;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(WaveformDataResponseBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<WaveformDataResponse> get serializer =>
      _$WaveformDataResponseSerializer();
}

class _$WaveformDataResponseSerializer
    implements PrimitiveSerializer<WaveformDataResponse> {
  @override
  final Iterable<Type> types = const [
    WaveformDataResponse,
    _$WaveformDataResponse
  ];

  @override
  final String wireName = r'WaveformDataResponse';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    WaveformDataResponse object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'categorical';
    yield serializers.serialize(
      object.categorical,
      specifiedType: const FullType(bool),
    );
    yield r'downsampled';
    yield serializers.serialize(
      object.downsampled,
      specifiedType: const FullType(bool),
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
    yield r'thinning';
    yield serializers.serialize(
      object.thinning,
      specifiedType: const FullType(WaveformDataResponseThinningEnum),
    );
    yield r'timestamps';
    yield serializers.serialize(
      object.timestamps,
      specifiedType: const FullType(BuiltList, [FullType(num)]),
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
    yield r'values';
    yield serializers.serialize(
      object.values,
      specifiedType: const FullType(BuiltList, [FullType(num)]),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    WaveformDataResponse object, {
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
    required WaveformDataResponseBuilder result,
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
        case r'downsampled':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.downsampled = valueDes;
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
        case r'thinning':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(WaveformDataResponseThinningEnum),
          ) as WaveformDataResponseThinningEnum;
          result.thinning = valueDes;
          break;
        case r'timestamps':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(num)]),
          ) as BuiltList<num>;
          result.timestamps.replace(valueDes);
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
        case r'values':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(num)]),
          ) as BuiltList<num>;
          result.values.replace(valueDes);
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  WaveformDataResponse deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = WaveformDataResponseBuilder();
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

class WaveformDataResponseThinningEnum extends EnumClass {
  /// none: every sample in the window; lttb: thinned; run_starts: each code change kept (exact as steps); unavailable: too many code changes for max_points, no samples returned
  @BuiltValueEnumConst(wireName: r'none')
  static const WaveformDataResponseThinningEnum none =
      _$waveformDataResponseThinningEnum_none;

  /// none: every sample in the window; lttb: thinned; run_starts: each code change kept (exact as steps); unavailable: too many code changes for max_points, no samples returned
  @BuiltValueEnumConst(wireName: r'lttb')
  static const WaveformDataResponseThinningEnum lttb =
      _$waveformDataResponseThinningEnum_lttb;

  /// none: every sample in the window; lttb: thinned; run_starts: each code change kept (exact as steps); unavailable: too many code changes for max_points, no samples returned
  @BuiltValueEnumConst(wireName: r'run_starts')
  static const WaveformDataResponseThinningEnum runStarts =
      _$waveformDataResponseThinningEnum_runStarts;

  /// none: every sample in the window; lttb: thinned; run_starts: each code change kept (exact as steps); unavailable: too many code changes for max_points, no samples returned
  @BuiltValueEnumConst(wireName: r'unavailable')
  static const WaveformDataResponseThinningEnum unavailable =
      _$waveformDataResponseThinningEnum_unavailable;

  static Serializer<WaveformDataResponseThinningEnum> get serializer =>
      _$waveformDataResponseThinningEnumSerializer;

  const WaveformDataResponseThinningEnum._(String name) : super(name);

  static BuiltSet<WaveformDataResponseThinningEnum> get values =>
      _$waveformDataResponseThinningEnumValues;
  static WaveformDataResponseThinningEnum valueOf(String name) =>
      _$waveformDataResponseThinningEnumValueOf(name);
}
