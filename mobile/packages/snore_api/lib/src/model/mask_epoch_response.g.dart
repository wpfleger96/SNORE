// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'mask_epoch_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$MaskEpochResponse extends MaskEpochResponse {
  @override
  final int daysCount;
  @override
  final int? deviceId;
  @override
  final String? deviceName;
  @override
  final Date endDate;
  @override
  final String maskType;
  @override
  final Date startDate;
  @override
  final String? style;

  factory _$MaskEpochResponse(
          [void Function(MaskEpochResponseBuilder)? updates]) =>
      (MaskEpochResponseBuilder()..update(updates))._build();

  _$MaskEpochResponse._(
      {required this.daysCount,
      this.deviceId,
      this.deviceName,
      required this.endDate,
      required this.maskType,
      required this.startDate,
      this.style})
      : super._();
  @override
  MaskEpochResponse rebuild(void Function(MaskEpochResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  MaskEpochResponseBuilder toBuilder() =>
      MaskEpochResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is MaskEpochResponse &&
        daysCount == other.daysCount &&
        deviceId == other.deviceId &&
        deviceName == other.deviceName &&
        endDate == other.endDate &&
        maskType == other.maskType &&
        startDate == other.startDate &&
        style == other.style;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, daysCount.hashCode);
    _$hash = $jc(_$hash, deviceId.hashCode);
    _$hash = $jc(_$hash, deviceName.hashCode);
    _$hash = $jc(_$hash, endDate.hashCode);
    _$hash = $jc(_$hash, maskType.hashCode);
    _$hash = $jc(_$hash, startDate.hashCode);
    _$hash = $jc(_$hash, style.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'MaskEpochResponse')
          ..add('daysCount', daysCount)
          ..add('deviceId', deviceId)
          ..add('deviceName', deviceName)
          ..add('endDate', endDate)
          ..add('maskType', maskType)
          ..add('startDate', startDate)
          ..add('style', style))
        .toString();
  }
}

class MaskEpochResponseBuilder
    implements Builder<MaskEpochResponse, MaskEpochResponseBuilder> {
  _$MaskEpochResponse? _$v;

  int? _daysCount;
  int? get daysCount => _$this._daysCount;
  set daysCount(int? daysCount) => _$this._daysCount = daysCount;

  int? _deviceId;
  int? get deviceId => _$this._deviceId;
  set deviceId(int? deviceId) => _$this._deviceId = deviceId;

  String? _deviceName;
  String? get deviceName => _$this._deviceName;
  set deviceName(String? deviceName) => _$this._deviceName = deviceName;

  Date? _endDate;
  Date? get endDate => _$this._endDate;
  set endDate(Date? endDate) => _$this._endDate = endDate;

  String? _maskType;
  String? get maskType => _$this._maskType;
  set maskType(String? maskType) => _$this._maskType = maskType;

  Date? _startDate;
  Date? get startDate => _$this._startDate;
  set startDate(Date? startDate) => _$this._startDate = startDate;

  String? _style;
  String? get style => _$this._style;
  set style(String? style) => _$this._style = style;

  MaskEpochResponseBuilder() {
    MaskEpochResponse._defaults(this);
  }

  MaskEpochResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _daysCount = $v.daysCount;
      _deviceId = $v.deviceId;
      _deviceName = $v.deviceName;
      _endDate = $v.endDate;
      _maskType = $v.maskType;
      _startDate = $v.startDate;
      _style = $v.style;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(MaskEpochResponse other) {
    _$v = other as _$MaskEpochResponse;
  }

  @override
  void update(void Function(MaskEpochResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  MaskEpochResponse build() => _build();

  _$MaskEpochResponse _build() {
    final _$result = _$v ??
        _$MaskEpochResponse._(
          daysCount: BuiltValueNullFieldError.checkNotNull(
              daysCount, r'MaskEpochResponse', 'daysCount'),
          deviceId: deviceId,
          deviceName: deviceName,
          endDate: BuiltValueNullFieldError.checkNotNull(
              endDate, r'MaskEpochResponse', 'endDate'),
          maskType: BuiltValueNullFieldError.checkNotNull(
              maskType, r'MaskEpochResponse', 'maskType'),
          startDate: BuiltValueNullFieldError.checkNotNull(
              startDate, r'MaskEpochResponse', 'startDate'),
          style: style,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
