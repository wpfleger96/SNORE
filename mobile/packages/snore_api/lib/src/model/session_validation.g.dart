// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'session_validation.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$SessionValidation extends SessionValidation {
  @override
  final num apneaF1;
  @override
  final num apneaPrecision;
  @override
  final num apneaSensitivity;
  @override
  final String date;
  @override
  final num? deviceAhi;
  @override
  final num? deviceCai;
  @override
  final num? deviceHi;
  @override
  final num? deviceOai;
  @override
  final num? deviceUai;
  @override
  final num durationHours;
  @override
  final num hypopneaF1;
  @override
  final num hypopneaPrecision;
  @override
  final num hypopneaSensitivity;
  @override
  final int machineEventCount;
  @override
  final String? notes;
  @override
  final int programmaticEventCount;
  @override
  final int sessionId;

  factory _$SessionValidation(
          [void Function(SessionValidationBuilder)? updates]) =>
      (SessionValidationBuilder()..update(updates))._build();

  _$SessionValidation._(
      {required this.apneaF1,
      required this.apneaPrecision,
      required this.apneaSensitivity,
      required this.date,
      this.deviceAhi,
      this.deviceCai,
      this.deviceHi,
      this.deviceOai,
      this.deviceUai,
      required this.durationHours,
      required this.hypopneaF1,
      required this.hypopneaPrecision,
      required this.hypopneaSensitivity,
      required this.machineEventCount,
      this.notes,
      required this.programmaticEventCount,
      required this.sessionId})
      : super._();
  @override
  SessionValidation rebuild(void Function(SessionValidationBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  SessionValidationBuilder toBuilder() =>
      SessionValidationBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is SessionValidation &&
        apneaF1 == other.apneaF1 &&
        apneaPrecision == other.apneaPrecision &&
        apneaSensitivity == other.apneaSensitivity &&
        date == other.date &&
        deviceAhi == other.deviceAhi &&
        deviceCai == other.deviceCai &&
        deviceHi == other.deviceHi &&
        deviceOai == other.deviceOai &&
        deviceUai == other.deviceUai &&
        durationHours == other.durationHours &&
        hypopneaF1 == other.hypopneaF1 &&
        hypopneaPrecision == other.hypopneaPrecision &&
        hypopneaSensitivity == other.hypopneaSensitivity &&
        machineEventCount == other.machineEventCount &&
        notes == other.notes &&
        programmaticEventCount == other.programmaticEventCount &&
        sessionId == other.sessionId;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, apneaF1.hashCode);
    _$hash = $jc(_$hash, apneaPrecision.hashCode);
    _$hash = $jc(_$hash, apneaSensitivity.hashCode);
    _$hash = $jc(_$hash, date.hashCode);
    _$hash = $jc(_$hash, deviceAhi.hashCode);
    _$hash = $jc(_$hash, deviceCai.hashCode);
    _$hash = $jc(_$hash, deviceHi.hashCode);
    _$hash = $jc(_$hash, deviceOai.hashCode);
    _$hash = $jc(_$hash, deviceUai.hashCode);
    _$hash = $jc(_$hash, durationHours.hashCode);
    _$hash = $jc(_$hash, hypopneaF1.hashCode);
    _$hash = $jc(_$hash, hypopneaPrecision.hashCode);
    _$hash = $jc(_$hash, hypopneaSensitivity.hashCode);
    _$hash = $jc(_$hash, machineEventCount.hashCode);
    _$hash = $jc(_$hash, notes.hashCode);
    _$hash = $jc(_$hash, programmaticEventCount.hashCode);
    _$hash = $jc(_$hash, sessionId.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'SessionValidation')
          ..add('apneaF1', apneaF1)
          ..add('apneaPrecision', apneaPrecision)
          ..add('apneaSensitivity', apneaSensitivity)
          ..add('date', date)
          ..add('deviceAhi', deviceAhi)
          ..add('deviceCai', deviceCai)
          ..add('deviceHi', deviceHi)
          ..add('deviceOai', deviceOai)
          ..add('deviceUai', deviceUai)
          ..add('durationHours', durationHours)
          ..add('hypopneaF1', hypopneaF1)
          ..add('hypopneaPrecision', hypopneaPrecision)
          ..add('hypopneaSensitivity', hypopneaSensitivity)
          ..add('machineEventCount', machineEventCount)
          ..add('notes', notes)
          ..add('programmaticEventCount', programmaticEventCount)
          ..add('sessionId', sessionId))
        .toString();
  }
}

class SessionValidationBuilder
    implements Builder<SessionValidation, SessionValidationBuilder> {
  _$SessionValidation? _$v;

  num? _apneaF1;
  num? get apneaF1 => _$this._apneaF1;
  set apneaF1(num? apneaF1) => _$this._apneaF1 = apneaF1;

  num? _apneaPrecision;
  num? get apneaPrecision => _$this._apneaPrecision;
  set apneaPrecision(num? apneaPrecision) =>
      _$this._apneaPrecision = apneaPrecision;

  num? _apneaSensitivity;
  num? get apneaSensitivity => _$this._apneaSensitivity;
  set apneaSensitivity(num? apneaSensitivity) =>
      _$this._apneaSensitivity = apneaSensitivity;

  String? _date;
  String? get date => _$this._date;
  set date(String? date) => _$this._date = date;

  num? _deviceAhi;
  num? get deviceAhi => _$this._deviceAhi;
  set deviceAhi(num? deviceAhi) => _$this._deviceAhi = deviceAhi;

  num? _deviceCai;
  num? get deviceCai => _$this._deviceCai;
  set deviceCai(num? deviceCai) => _$this._deviceCai = deviceCai;

  num? _deviceHi;
  num? get deviceHi => _$this._deviceHi;
  set deviceHi(num? deviceHi) => _$this._deviceHi = deviceHi;

  num? _deviceOai;
  num? get deviceOai => _$this._deviceOai;
  set deviceOai(num? deviceOai) => _$this._deviceOai = deviceOai;

  num? _deviceUai;
  num? get deviceUai => _$this._deviceUai;
  set deviceUai(num? deviceUai) => _$this._deviceUai = deviceUai;

  num? _durationHours;
  num? get durationHours => _$this._durationHours;
  set durationHours(num? durationHours) =>
      _$this._durationHours = durationHours;

  num? _hypopneaF1;
  num? get hypopneaF1 => _$this._hypopneaF1;
  set hypopneaF1(num? hypopneaF1) => _$this._hypopneaF1 = hypopneaF1;

  num? _hypopneaPrecision;
  num? get hypopneaPrecision => _$this._hypopneaPrecision;
  set hypopneaPrecision(num? hypopneaPrecision) =>
      _$this._hypopneaPrecision = hypopneaPrecision;

  num? _hypopneaSensitivity;
  num? get hypopneaSensitivity => _$this._hypopneaSensitivity;
  set hypopneaSensitivity(num? hypopneaSensitivity) =>
      _$this._hypopneaSensitivity = hypopneaSensitivity;

  int? _machineEventCount;
  int? get machineEventCount => _$this._machineEventCount;
  set machineEventCount(int? machineEventCount) =>
      _$this._machineEventCount = machineEventCount;

  String? _notes;
  String? get notes => _$this._notes;
  set notes(String? notes) => _$this._notes = notes;

  int? _programmaticEventCount;
  int? get programmaticEventCount => _$this._programmaticEventCount;
  set programmaticEventCount(int? programmaticEventCount) =>
      _$this._programmaticEventCount = programmaticEventCount;

  int? _sessionId;
  int? get sessionId => _$this._sessionId;
  set sessionId(int? sessionId) => _$this._sessionId = sessionId;

  SessionValidationBuilder() {
    SessionValidation._defaults(this);
  }

  SessionValidationBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _apneaF1 = $v.apneaF1;
      _apneaPrecision = $v.apneaPrecision;
      _apneaSensitivity = $v.apneaSensitivity;
      _date = $v.date;
      _deviceAhi = $v.deviceAhi;
      _deviceCai = $v.deviceCai;
      _deviceHi = $v.deviceHi;
      _deviceOai = $v.deviceOai;
      _deviceUai = $v.deviceUai;
      _durationHours = $v.durationHours;
      _hypopneaF1 = $v.hypopneaF1;
      _hypopneaPrecision = $v.hypopneaPrecision;
      _hypopneaSensitivity = $v.hypopneaSensitivity;
      _machineEventCount = $v.machineEventCount;
      _notes = $v.notes;
      _programmaticEventCount = $v.programmaticEventCount;
      _sessionId = $v.sessionId;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(SessionValidation other) {
    _$v = other as _$SessionValidation;
  }

  @override
  void update(void Function(SessionValidationBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  SessionValidation build() => _build();

  _$SessionValidation _build() {
    final _$result = _$v ??
        _$SessionValidation._(
          apneaF1: BuiltValueNullFieldError.checkNotNull(
              apneaF1, r'SessionValidation', 'apneaF1'),
          apneaPrecision: BuiltValueNullFieldError.checkNotNull(
              apneaPrecision, r'SessionValidation', 'apneaPrecision'),
          apneaSensitivity: BuiltValueNullFieldError.checkNotNull(
              apneaSensitivity, r'SessionValidation', 'apneaSensitivity'),
          date: BuiltValueNullFieldError.checkNotNull(
              date, r'SessionValidation', 'date'),
          deviceAhi: deviceAhi,
          deviceCai: deviceCai,
          deviceHi: deviceHi,
          deviceOai: deviceOai,
          deviceUai: deviceUai,
          durationHours: BuiltValueNullFieldError.checkNotNull(
              durationHours, r'SessionValidation', 'durationHours'),
          hypopneaF1: BuiltValueNullFieldError.checkNotNull(
              hypopneaF1, r'SessionValidation', 'hypopneaF1'),
          hypopneaPrecision: BuiltValueNullFieldError.checkNotNull(
              hypopneaPrecision, r'SessionValidation', 'hypopneaPrecision'),
          hypopneaSensitivity: BuiltValueNullFieldError.checkNotNull(
              hypopneaSensitivity, r'SessionValidation', 'hypopneaSensitivity'),
          machineEventCount: BuiltValueNullFieldError.checkNotNull(
              machineEventCount, r'SessionValidation', 'machineEventCount'),
          notes: notes,
          programmaticEventCount: BuiltValueNullFieldError.checkNotNull(
              programmaticEventCount,
              r'SessionValidation',
              'programmaticEventCount'),
          sessionId: BuiltValueNullFieldError.checkNotNull(
              sessionId, r'SessionValidation', 'sessionId'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
