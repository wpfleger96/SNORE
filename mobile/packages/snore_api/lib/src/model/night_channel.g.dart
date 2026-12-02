// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'night_channel.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const NightChannelThinningEnum _$nightChannelThinningEnum_none =
    const NightChannelThinningEnum._('none');
const NightChannelThinningEnum _$nightChannelThinningEnum_lttb =
    const NightChannelThinningEnum._('lttb');
const NightChannelThinningEnum _$nightChannelThinningEnum_runStarts =
    const NightChannelThinningEnum._('runStarts');
const NightChannelThinningEnum _$nightChannelThinningEnum_unavailable =
    const NightChannelThinningEnum._('unavailable');

NightChannelThinningEnum _$nightChannelThinningEnumValueOf(String name) {
  switch (name) {
    case 'none':
      return _$nightChannelThinningEnum_none;
    case 'lttb':
      return _$nightChannelThinningEnum_lttb;
    case 'runStarts':
      return _$nightChannelThinningEnum_runStarts;
    case 'unavailable':
      return _$nightChannelThinningEnum_unavailable;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<NightChannelThinningEnum> _$nightChannelThinningEnumValues =
    BuiltSet<NightChannelThinningEnum>(const <NightChannelThinningEnum>[
  _$nightChannelThinningEnum_none,
  _$nightChannelThinningEnum_lttb,
  _$nightChannelThinningEnum_runStarts,
  _$nightChannelThinningEnum_unavailable,
]);

Serializer<NightChannelThinningEnum> _$nightChannelThinningEnumSerializer =
    _$NightChannelThinningEnumSerializer();

class _$NightChannelThinningEnumSerializer
    implements PrimitiveSerializer<NightChannelThinningEnum> {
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
  final Iterable<Type> types = const <Type>[NightChannelThinningEnum];
  @override
  final String wireName = 'NightChannelThinningEnum';

  @override
  Object serialize(Serializers serializers, NightChannelThinningEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  NightChannelThinningEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      NightChannelThinningEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$NightChannel extends NightChannel {
  @override
  final bool categorical;
  @override
  final int deviceId;
  @override
  final int returnedSamples;
  @override
  final num sampleRate;
  @override
  final BuiltList<NightSegment> segments;
  @override
  final NightChannelThinningEnum thinning;
  @override
  final bool tooDense;
  @override
  final int totalSamples;
  @override
  final String unit;

  factory _$NightChannel([void Function(NightChannelBuilder)? updates]) =>
      (NightChannelBuilder()..update(updates))._build();

  _$NightChannel._(
      {required this.categorical,
      required this.deviceId,
      required this.returnedSamples,
      required this.sampleRate,
      required this.segments,
      required this.thinning,
      required this.tooDense,
      required this.totalSamples,
      required this.unit})
      : super._();
  @override
  NightChannel rebuild(void Function(NightChannelBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  NightChannelBuilder toBuilder() => NightChannelBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is NightChannel &&
        categorical == other.categorical &&
        deviceId == other.deviceId &&
        returnedSamples == other.returnedSamples &&
        sampleRate == other.sampleRate &&
        segments == other.segments &&
        thinning == other.thinning &&
        tooDense == other.tooDense &&
        totalSamples == other.totalSamples &&
        unit == other.unit;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, categorical.hashCode);
    _$hash = $jc(_$hash, deviceId.hashCode);
    _$hash = $jc(_$hash, returnedSamples.hashCode);
    _$hash = $jc(_$hash, sampleRate.hashCode);
    _$hash = $jc(_$hash, segments.hashCode);
    _$hash = $jc(_$hash, thinning.hashCode);
    _$hash = $jc(_$hash, tooDense.hashCode);
    _$hash = $jc(_$hash, totalSamples.hashCode);
    _$hash = $jc(_$hash, unit.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'NightChannel')
          ..add('categorical', categorical)
          ..add('deviceId', deviceId)
          ..add('returnedSamples', returnedSamples)
          ..add('sampleRate', sampleRate)
          ..add('segments', segments)
          ..add('thinning', thinning)
          ..add('tooDense', tooDense)
          ..add('totalSamples', totalSamples)
          ..add('unit', unit))
        .toString();
  }
}

class NightChannelBuilder
    implements Builder<NightChannel, NightChannelBuilder> {
  _$NightChannel? _$v;

  bool? _categorical;
  bool? get categorical => _$this._categorical;
  set categorical(bool? categorical) => _$this._categorical = categorical;

  int? _deviceId;
  int? get deviceId => _$this._deviceId;
  set deviceId(int? deviceId) => _$this._deviceId = deviceId;

  int? _returnedSamples;
  int? get returnedSamples => _$this._returnedSamples;
  set returnedSamples(int? returnedSamples) =>
      _$this._returnedSamples = returnedSamples;

  num? _sampleRate;
  num? get sampleRate => _$this._sampleRate;
  set sampleRate(num? sampleRate) => _$this._sampleRate = sampleRate;

  ListBuilder<NightSegment>? _segments;
  ListBuilder<NightSegment> get segments =>
      _$this._segments ??= ListBuilder<NightSegment>();
  set segments(ListBuilder<NightSegment>? segments) =>
      _$this._segments = segments;

  NightChannelThinningEnum? _thinning;
  NightChannelThinningEnum? get thinning => _$this._thinning;
  set thinning(NightChannelThinningEnum? thinning) =>
      _$this._thinning = thinning;

  bool? _tooDense;
  bool? get tooDense => _$this._tooDense;
  set tooDense(bool? tooDense) => _$this._tooDense = tooDense;

  int? _totalSamples;
  int? get totalSamples => _$this._totalSamples;
  set totalSamples(int? totalSamples) => _$this._totalSamples = totalSamples;

  String? _unit;
  String? get unit => _$this._unit;
  set unit(String? unit) => _$this._unit = unit;

  NightChannelBuilder() {
    NightChannel._defaults(this);
  }

  NightChannelBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _categorical = $v.categorical;
      _deviceId = $v.deviceId;
      _returnedSamples = $v.returnedSamples;
      _sampleRate = $v.sampleRate;
      _segments = $v.segments.toBuilder();
      _thinning = $v.thinning;
      _tooDense = $v.tooDense;
      _totalSamples = $v.totalSamples;
      _unit = $v.unit;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(NightChannel other) {
    _$v = other as _$NightChannel;
  }

  @override
  void update(void Function(NightChannelBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  NightChannel build() => _build();

  _$NightChannel _build() {
    _$NightChannel _$result;
    try {
      _$result = _$v ??
          _$NightChannel._(
            categorical: BuiltValueNullFieldError.checkNotNull(
                categorical, r'NightChannel', 'categorical'),
            deviceId: BuiltValueNullFieldError.checkNotNull(
                deviceId, r'NightChannel', 'deviceId'),
            returnedSamples: BuiltValueNullFieldError.checkNotNull(
                returnedSamples, r'NightChannel', 'returnedSamples'),
            sampleRate: BuiltValueNullFieldError.checkNotNull(
                sampleRate, r'NightChannel', 'sampleRate'),
            segments: segments.build(),
            thinning: BuiltValueNullFieldError.checkNotNull(
                thinning, r'NightChannel', 'thinning'),
            tooDense: BuiltValueNullFieldError.checkNotNull(
                tooDense, r'NightChannel', 'tooDense'),
            totalSamples: BuiltValueNullFieldError.checkNotNull(
                totalSamples, r'NightChannel', 'totalSamples'),
            unit: BuiltValueNullFieldError.checkNotNull(
                unit, r'NightChannel', 'unit'),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'segments';
        segments.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'NightChannel', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
