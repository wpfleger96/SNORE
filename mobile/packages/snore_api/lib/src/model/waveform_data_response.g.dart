// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'waveform_data_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const WaveformDataResponseThinningEnum _$waveformDataResponseThinningEnum_none =
    const WaveformDataResponseThinningEnum._('none');
const WaveformDataResponseThinningEnum _$waveformDataResponseThinningEnum_lttb =
    const WaveformDataResponseThinningEnum._('lttb');
const WaveformDataResponseThinningEnum
    _$waveformDataResponseThinningEnum_runStarts =
    const WaveformDataResponseThinningEnum._('runStarts');
const WaveformDataResponseThinningEnum
    _$waveformDataResponseThinningEnum_unavailable =
    const WaveformDataResponseThinningEnum._('unavailable');

WaveformDataResponseThinningEnum _$waveformDataResponseThinningEnumValueOf(
    String name) {
  switch (name) {
    case 'none':
      return _$waveformDataResponseThinningEnum_none;
    case 'lttb':
      return _$waveformDataResponseThinningEnum_lttb;
    case 'runStarts':
      return _$waveformDataResponseThinningEnum_runStarts;
    case 'unavailable':
      return _$waveformDataResponseThinningEnum_unavailable;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<WaveformDataResponseThinningEnum>
    _$waveformDataResponseThinningEnumValues = BuiltSet<
        WaveformDataResponseThinningEnum>(const <WaveformDataResponseThinningEnum>[
  _$waveformDataResponseThinningEnum_none,
  _$waveformDataResponseThinningEnum_lttb,
  _$waveformDataResponseThinningEnum_runStarts,
  _$waveformDataResponseThinningEnum_unavailable,
]);

Serializer<WaveformDataResponseThinningEnum>
    _$waveformDataResponseThinningEnumSerializer =
    _$WaveformDataResponseThinningEnumSerializer();

class _$WaveformDataResponseThinningEnumSerializer
    implements PrimitiveSerializer<WaveformDataResponseThinningEnum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'none': 'none',
    'lttb': 'lttb',
    'runStarts': 'run_starts',
    'unavailable': 'unavailable',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'none': 'none',
    'lttb': 'lttb',
    'run_starts': 'runStarts',
    'unavailable': 'unavailable',
  };

  @override
  final Iterable<Type> types = const <Type>[WaveformDataResponseThinningEnum];
  @override
  final String wireName = 'WaveformDataResponseThinningEnum';

  @override
  Object serialize(
          Serializers serializers, WaveformDataResponseThinningEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  WaveformDataResponseThinningEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      WaveformDataResponseThinningEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$WaveformDataResponse extends WaveformDataResponse {
  @override
  final bool categorical;
  @override
  final bool downsampled;
  @override
  final int returnedSamples;
  @override
  final num sampleRate;
  @override
  final WaveformDataResponseThinningEnum thinning;
  @override
  final BuiltList<num> timestamps;
  @override
  final int totalSamples;
  @override
  final String unit;
  @override
  final BuiltList<num> values;

  factory _$WaveformDataResponse(
          [void Function(WaveformDataResponseBuilder)? updates]) =>
      (WaveformDataResponseBuilder()..update(updates))._build();

  _$WaveformDataResponse._(
      {required this.categorical,
      required this.downsampled,
      required this.returnedSamples,
      required this.sampleRate,
      required this.thinning,
      required this.timestamps,
      required this.totalSamples,
      required this.unit,
      required this.values})
      : super._();
  @override
  WaveformDataResponse rebuild(
          void Function(WaveformDataResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  WaveformDataResponseBuilder toBuilder() =>
      WaveformDataResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is WaveformDataResponse &&
        categorical == other.categorical &&
        downsampled == other.downsampled &&
        returnedSamples == other.returnedSamples &&
        sampleRate == other.sampleRate &&
        thinning == other.thinning &&
        timestamps == other.timestamps &&
        totalSamples == other.totalSamples &&
        unit == other.unit &&
        values == other.values;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, categorical.hashCode);
    _$hash = $jc(_$hash, downsampled.hashCode);
    _$hash = $jc(_$hash, returnedSamples.hashCode);
    _$hash = $jc(_$hash, sampleRate.hashCode);
    _$hash = $jc(_$hash, thinning.hashCode);
    _$hash = $jc(_$hash, timestamps.hashCode);
    _$hash = $jc(_$hash, totalSamples.hashCode);
    _$hash = $jc(_$hash, unit.hashCode);
    _$hash = $jc(_$hash, values.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'WaveformDataResponse')
          ..add('categorical', categorical)
          ..add('downsampled', downsampled)
          ..add('returnedSamples', returnedSamples)
          ..add('sampleRate', sampleRate)
          ..add('thinning', thinning)
          ..add('timestamps', timestamps)
          ..add('totalSamples', totalSamples)
          ..add('unit', unit)
          ..add('values', values))
        .toString();
  }
}

class WaveformDataResponseBuilder
    implements Builder<WaveformDataResponse, WaveformDataResponseBuilder> {
  _$WaveformDataResponse? _$v;

  bool? _categorical;
  bool? get categorical => _$this._categorical;
  set categorical(bool? categorical) => _$this._categorical = categorical;

  bool? _downsampled;
  bool? get downsampled => _$this._downsampled;
  set downsampled(bool? downsampled) => _$this._downsampled = downsampled;

  int? _returnedSamples;
  int? get returnedSamples => _$this._returnedSamples;
  set returnedSamples(int? returnedSamples) =>
      _$this._returnedSamples = returnedSamples;

  num? _sampleRate;
  num? get sampleRate => _$this._sampleRate;
  set sampleRate(num? sampleRate) => _$this._sampleRate = sampleRate;

  WaveformDataResponseThinningEnum? _thinning;
  WaveformDataResponseThinningEnum? get thinning => _$this._thinning;
  set thinning(WaveformDataResponseThinningEnum? thinning) =>
      _$this._thinning = thinning;

  ListBuilder<num>? _timestamps;
  ListBuilder<num> get timestamps => _$this._timestamps ??= ListBuilder<num>();
  set timestamps(ListBuilder<num>? timestamps) =>
      _$this._timestamps = timestamps;

  int? _totalSamples;
  int? get totalSamples => _$this._totalSamples;
  set totalSamples(int? totalSamples) => _$this._totalSamples = totalSamples;

  String? _unit;
  String? get unit => _$this._unit;
  set unit(String? unit) => _$this._unit = unit;

  ListBuilder<num>? _values;
  ListBuilder<num> get values => _$this._values ??= ListBuilder<num>();
  set values(ListBuilder<num>? values) => _$this._values = values;

  WaveformDataResponseBuilder() {
    WaveformDataResponse._defaults(this);
  }

  WaveformDataResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _categorical = $v.categorical;
      _downsampled = $v.downsampled;
      _returnedSamples = $v.returnedSamples;
      _sampleRate = $v.sampleRate;
      _thinning = $v.thinning;
      _timestamps = $v.timestamps.toBuilder();
      _totalSamples = $v.totalSamples;
      _unit = $v.unit;
      _values = $v.values.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(WaveformDataResponse other) {
    _$v = other as _$WaveformDataResponse;
  }

  @override
  void update(void Function(WaveformDataResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  WaveformDataResponse build() => _build();

  _$WaveformDataResponse _build() {
    _$WaveformDataResponse _$result;
    try {
      _$result = _$v ??
          _$WaveformDataResponse._(
            categorical: BuiltValueNullFieldError.checkNotNull(
                categorical, r'WaveformDataResponse', 'categorical'),
            downsampled: BuiltValueNullFieldError.checkNotNull(
                downsampled, r'WaveformDataResponse', 'downsampled'),
            returnedSamples: BuiltValueNullFieldError.checkNotNull(
                returnedSamples, r'WaveformDataResponse', 'returnedSamples'),
            sampleRate: BuiltValueNullFieldError.checkNotNull(
                sampleRate, r'WaveformDataResponse', 'sampleRate'),
            thinning: BuiltValueNullFieldError.checkNotNull(
                thinning, r'WaveformDataResponse', 'thinning'),
            timestamps: timestamps.build(),
            totalSamples: BuiltValueNullFieldError.checkNotNull(
                totalSamples, r'WaveformDataResponse', 'totalSamples'),
            unit: BuiltValueNullFieldError.checkNotNull(
                unit, r'WaveformDataResponse', 'unit'),
            values: values.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'timestamps';
        timestamps.build();

        _$failedField = 'values';
        values.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'WaveformDataResponse', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
