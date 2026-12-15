// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'records_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$RecordsResponse extends RecordsResponse {
  @override
  final RecordExtremes? ahi;
  @override
  final RecordExtremes? flowLimitation;
  @override
  final RecordExtremes? leak;
  @override
  final RecordExtremes? spo2Min;
  @override
  final RecordExtremes? therapyHours;
  @override
  final RecordExtremes? totalSleepHours;

  factory _$RecordsResponse([void Function(RecordsResponseBuilder)? updates]) =>
      (RecordsResponseBuilder()..update(updates))._build();

  _$RecordsResponse._(
      {this.ahi,
      this.flowLimitation,
      this.leak,
      this.spo2Min,
      this.therapyHours,
      this.totalSleepHours})
      : super._();
  @override
  RecordsResponse rebuild(void Function(RecordsResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  RecordsResponseBuilder toBuilder() => RecordsResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is RecordsResponse &&
        ahi == other.ahi &&
        flowLimitation == other.flowLimitation &&
        leak == other.leak &&
        spo2Min == other.spo2Min &&
        therapyHours == other.therapyHours &&
        totalSleepHours == other.totalSleepHours;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, ahi.hashCode);
    _$hash = $jc(_$hash, flowLimitation.hashCode);
    _$hash = $jc(_$hash, leak.hashCode);
    _$hash = $jc(_$hash, spo2Min.hashCode);
    _$hash = $jc(_$hash, therapyHours.hashCode);
    _$hash = $jc(_$hash, totalSleepHours.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'RecordsResponse')
          ..add('ahi', ahi)
          ..add('flowLimitation', flowLimitation)
          ..add('leak', leak)
          ..add('spo2Min', spo2Min)
          ..add('therapyHours', therapyHours)
          ..add('totalSleepHours', totalSleepHours))
        .toString();
  }
}

class RecordsResponseBuilder
    implements Builder<RecordsResponse, RecordsResponseBuilder> {
  _$RecordsResponse? _$v;

  RecordExtremesBuilder? _ahi;
  RecordExtremesBuilder get ahi => _$this._ahi ??= RecordExtremesBuilder();
  set ahi(RecordExtremesBuilder? ahi) => _$this._ahi = ahi;

  RecordExtremesBuilder? _flowLimitation;
  RecordExtremesBuilder get flowLimitation =>
      _$this._flowLimitation ??= RecordExtremesBuilder();
  set flowLimitation(RecordExtremesBuilder? flowLimitation) =>
      _$this._flowLimitation = flowLimitation;

  RecordExtremesBuilder? _leak;
  RecordExtremesBuilder get leak => _$this._leak ??= RecordExtremesBuilder();
  set leak(RecordExtremesBuilder? leak) => _$this._leak = leak;

  RecordExtremesBuilder? _spo2Min;
  RecordExtremesBuilder get spo2Min =>
      _$this._spo2Min ??= RecordExtremesBuilder();
  set spo2Min(RecordExtremesBuilder? spo2Min) => _$this._spo2Min = spo2Min;

  RecordExtremesBuilder? _therapyHours;
  RecordExtremesBuilder get therapyHours =>
      _$this._therapyHours ??= RecordExtremesBuilder();
  set therapyHours(RecordExtremesBuilder? therapyHours) =>
      _$this._therapyHours = therapyHours;

  RecordExtremesBuilder? _totalSleepHours;
  RecordExtremesBuilder get totalSleepHours =>
      _$this._totalSleepHours ??= RecordExtremesBuilder();
  set totalSleepHours(RecordExtremesBuilder? totalSleepHours) =>
      _$this._totalSleepHours = totalSleepHours;

  RecordsResponseBuilder() {
    RecordsResponse._defaults(this);
  }

  RecordsResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _ahi = $v.ahi?.toBuilder();
      _flowLimitation = $v.flowLimitation?.toBuilder();
      _leak = $v.leak?.toBuilder();
      _spo2Min = $v.spo2Min?.toBuilder();
      _therapyHours = $v.therapyHours?.toBuilder();
      _totalSleepHours = $v.totalSleepHours?.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(RecordsResponse other) {
    _$v = other as _$RecordsResponse;
  }

  @override
  void update(void Function(RecordsResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  RecordsResponse build() => _build();

  _$RecordsResponse _build() {
    _$RecordsResponse _$result;
    try {
      _$result = _$v ??
          _$RecordsResponse._(
            ahi: _ahi?.build(),
            flowLimitation: _flowLimitation?.build(),
            leak: _leak?.build(),
            spo2Min: _spo2Min?.build(),
            therapyHours: _therapyHours?.build(),
            totalSleepHours: _totalSleepHours?.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'ahi';
        _ahi?.build();
        _$failedField = 'flowLimitation';
        _flowLimitation?.build();
        _$failedField = 'leak';
        _leak?.build();
        _$failedField = 'spo2Min';
        _spo2Min?.build();
        _$failedField = 'therapyHours';
        _therapyHours?.build();
        _$failedField = 'totalSleepHours';
        _totalSleepHours?.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'RecordsResponse', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
