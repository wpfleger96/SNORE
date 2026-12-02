// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'health_sample_read.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$HealthSampleRead extends HealthSampleRead {
  @override
  final DateTime endTime;
  @override
  final int id;
  @override
  final Date nightDate;
  @override
  final String recordType;
  @override
  final String sourceName;
  @override
  final DateTime startTime;
  @override
  final String? unit;
  @override
  final num? valueNum;
  @override
  final String? valueText;

  factory _$HealthSampleRead(
          [void Function(HealthSampleReadBuilder)? updates]) =>
      (HealthSampleReadBuilder()..update(updates))._build();

  _$HealthSampleRead._(
      {required this.endTime,
      required this.id,
      required this.nightDate,
      required this.recordType,
      required this.sourceName,
      required this.startTime,
      this.unit,
      this.valueNum,
      this.valueText})
      : super._();
  @override
  HealthSampleRead rebuild(void Function(HealthSampleReadBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  HealthSampleReadBuilder toBuilder() =>
      HealthSampleReadBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is HealthSampleRead &&
        endTime == other.endTime &&
        id == other.id &&
        nightDate == other.nightDate &&
        recordType == other.recordType &&
        sourceName == other.sourceName &&
        startTime == other.startTime &&
        unit == other.unit &&
        valueNum == other.valueNum &&
        valueText == other.valueText;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, endTime.hashCode);
    _$hash = $jc(_$hash, id.hashCode);
    _$hash = $jc(_$hash, nightDate.hashCode);
    _$hash = $jc(_$hash, recordType.hashCode);
    _$hash = $jc(_$hash, sourceName.hashCode);
    _$hash = $jc(_$hash, startTime.hashCode);
    _$hash = $jc(_$hash, unit.hashCode);
    _$hash = $jc(_$hash, valueNum.hashCode);
    _$hash = $jc(_$hash, valueText.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'HealthSampleRead')
          ..add('endTime', endTime)
          ..add('id', id)
          ..add('nightDate', nightDate)
          ..add('recordType', recordType)
          ..add('sourceName', sourceName)
          ..add('startTime', startTime)
          ..add('unit', unit)
          ..add('valueNum', valueNum)
          ..add('valueText', valueText))
        .toString();
  }
}

class HealthSampleReadBuilder
    implements Builder<HealthSampleRead, HealthSampleReadBuilder> {
  _$HealthSampleRead? _$v;

  DateTime? _endTime;
  DateTime? get endTime => _$this._endTime;
  set endTime(DateTime? endTime) => _$this._endTime = endTime;

  int? _id;
  int? get id => _$this._id;
  set id(int? id) => _$this._id = id;

  Date? _nightDate;
  Date? get nightDate => _$this._nightDate;
  set nightDate(Date? nightDate) => _$this._nightDate = nightDate;

  String? _recordType;
  String? get recordType => _$this._recordType;
  set recordType(String? recordType) => _$this._recordType = recordType;

  String? _sourceName;
  String? get sourceName => _$this._sourceName;
  set sourceName(String? sourceName) => _$this._sourceName = sourceName;

  DateTime? _startTime;
  DateTime? get startTime => _$this._startTime;
  set startTime(DateTime? startTime) => _$this._startTime = startTime;

  String? _unit;
  String? get unit => _$this._unit;
  set unit(String? unit) => _$this._unit = unit;

  num? _valueNum;
  num? get valueNum => _$this._valueNum;
  set valueNum(num? valueNum) => _$this._valueNum = valueNum;

  String? _valueText;
  String? get valueText => _$this._valueText;
  set valueText(String? valueText) => _$this._valueText = valueText;

  HealthSampleReadBuilder() {
    HealthSampleRead._defaults(this);
  }

  HealthSampleReadBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _endTime = $v.endTime;
      _id = $v.id;
      _nightDate = $v.nightDate;
      _recordType = $v.recordType;
      _sourceName = $v.sourceName;
      _startTime = $v.startTime;
      _unit = $v.unit;
      _valueNum = $v.valueNum;
      _valueText = $v.valueText;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(HealthSampleRead other) {
    _$v = other as _$HealthSampleRead;
  }

  @override
  void update(void Function(HealthSampleReadBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  HealthSampleRead build() => _build();

  _$HealthSampleRead _build() {
    final _$result = _$v ??
        _$HealthSampleRead._(
          endTime: BuiltValueNullFieldError.checkNotNull(
              endTime, r'HealthSampleRead', 'endTime'),
          id: BuiltValueNullFieldError.checkNotNull(
              id, r'HealthSampleRead', 'id'),
          nightDate: BuiltValueNullFieldError.checkNotNull(
              nightDate, r'HealthSampleRead', 'nightDate'),
          recordType: BuiltValueNullFieldError.checkNotNull(
              recordType, r'HealthSampleRead', 'recordType'),
          sourceName: BuiltValueNullFieldError.checkNotNull(
              sourceName, r'HealthSampleRead', 'sourceName'),
          startTime: BuiltValueNullFieldError.checkNotNull(
              startTime, r'HealthSampleRead', 'startTime'),
          unit: unit,
          valueNum: valueNum,
          valueText: valueText,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
