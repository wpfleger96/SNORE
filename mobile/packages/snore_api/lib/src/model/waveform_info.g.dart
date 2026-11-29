// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'waveform_info.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$WaveformInfo extends WaveformInfo {
  @override
  final num durationHours;
  @override
  final int sampleCount;
  @override
  final num sampleRate;
  @override
  final String? unit;
  @override
  final String waveformType;

  factory _$WaveformInfo([void Function(WaveformInfoBuilder)? updates]) =>
      (WaveformInfoBuilder()..update(updates))._build();

  _$WaveformInfo._(
      {required this.durationHours,
      required this.sampleCount,
      required this.sampleRate,
      this.unit,
      required this.waveformType})
      : super._();
  @override
  WaveformInfo rebuild(void Function(WaveformInfoBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  WaveformInfoBuilder toBuilder() => WaveformInfoBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is WaveformInfo &&
        durationHours == other.durationHours &&
        sampleCount == other.sampleCount &&
        sampleRate == other.sampleRate &&
        unit == other.unit &&
        waveformType == other.waveformType;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, durationHours.hashCode);
    _$hash = $jc(_$hash, sampleCount.hashCode);
    _$hash = $jc(_$hash, sampleRate.hashCode);
    _$hash = $jc(_$hash, unit.hashCode);
    _$hash = $jc(_$hash, waveformType.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'WaveformInfo')
          ..add('durationHours', durationHours)
          ..add('sampleCount', sampleCount)
          ..add('sampleRate', sampleRate)
          ..add('unit', unit)
          ..add('waveformType', waveformType))
        .toString();
  }
}

class WaveformInfoBuilder
    implements Builder<WaveformInfo, WaveformInfoBuilder> {
  _$WaveformInfo? _$v;

  num? _durationHours;
  num? get durationHours => _$this._durationHours;
  set durationHours(num? durationHours) =>
      _$this._durationHours = durationHours;

  int? _sampleCount;
  int? get sampleCount => _$this._sampleCount;
  set sampleCount(int? sampleCount) => _$this._sampleCount = sampleCount;

  num? _sampleRate;
  num? get sampleRate => _$this._sampleRate;
  set sampleRate(num? sampleRate) => _$this._sampleRate = sampleRate;

  String? _unit;
  String? get unit => _$this._unit;
  set unit(String? unit) => _$this._unit = unit;

  String? _waveformType;
  String? get waveformType => _$this._waveformType;
  set waveformType(String? waveformType) => _$this._waveformType = waveformType;

  WaveformInfoBuilder() {
    WaveformInfo._defaults(this);
  }

  WaveformInfoBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _durationHours = $v.durationHours;
      _sampleCount = $v.sampleCount;
      _sampleRate = $v.sampleRate;
      _unit = $v.unit;
      _waveformType = $v.waveformType;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(WaveformInfo other) {
    _$v = other as _$WaveformInfo;
  }

  @override
  void update(void Function(WaveformInfoBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  WaveformInfo build() => _build();

  _$WaveformInfo _build() {
    final _$result = _$v ??
        _$WaveformInfo._(
          durationHours: BuiltValueNullFieldError.checkNotNull(
              durationHours, r'WaveformInfo', 'durationHours'),
          sampleCount: BuiltValueNullFieldError.checkNotNull(
              sampleCount, r'WaveformInfo', 'sampleCount'),
          sampleRate: BuiltValueNullFieldError.checkNotNull(
              sampleRate, r'WaveformInfo', 'sampleRate'),
          unit: unit,
          waveformType: BuiltValueNullFieldError.checkNotNull(
              waveformType, r'WaveformInfo', 'waveformType'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
