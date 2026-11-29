// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'fl_session_validation.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$FlSessionValidation extends FlSessionValidation {
  @override
  final num? aucClassT25;
  @override
  final num? aucClassT50;
  @override
  final num? aucT25;
  @override
  final num? aucT50;
  @override
  final String date;
  @override
  final num? deviceFlg95th;
  @override
  final num durationHours;
  @override
  final bool hasFlgWaveform;
  @override
  final bool? lowSampleWarning;
  @override
  final int? nBreathsCompared;
  @override
  final int? nClassBreathsCompared;
  @override
  final String parserVersion;
  @override
  final int sessionId;
  @override
  final String? skippedReason;
  @override
  final num? snoreFl95th;
  @override
  final num? spearmanClassWeightP;
  @override
  final num? spearmanClassWeightR;
  @override
  final num? spearmanFlatnessP;
  @override
  final num? spearmanFlatnessR;
  @override
  final num? spearmanFlatteningP;
  @override
  final num? spearmanFlatteningR;

  factory _$FlSessionValidation(
          [void Function(FlSessionValidationBuilder)? updates]) =>
      (FlSessionValidationBuilder()..update(updates))._build();

  _$FlSessionValidation._(
      {this.aucClassT25,
      this.aucClassT50,
      this.aucT25,
      this.aucT50,
      required this.date,
      this.deviceFlg95th,
      required this.durationHours,
      required this.hasFlgWaveform,
      this.lowSampleWarning,
      this.nBreathsCompared,
      this.nClassBreathsCompared,
      required this.parserVersion,
      required this.sessionId,
      this.skippedReason,
      this.snoreFl95th,
      this.spearmanClassWeightP,
      this.spearmanClassWeightR,
      this.spearmanFlatnessP,
      this.spearmanFlatnessR,
      this.spearmanFlatteningP,
      this.spearmanFlatteningR})
      : super._();
  @override
  FlSessionValidation rebuild(
          void Function(FlSessionValidationBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  FlSessionValidationBuilder toBuilder() =>
      FlSessionValidationBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is FlSessionValidation &&
        aucClassT25 == other.aucClassT25 &&
        aucClassT50 == other.aucClassT50 &&
        aucT25 == other.aucT25 &&
        aucT50 == other.aucT50 &&
        date == other.date &&
        deviceFlg95th == other.deviceFlg95th &&
        durationHours == other.durationHours &&
        hasFlgWaveform == other.hasFlgWaveform &&
        lowSampleWarning == other.lowSampleWarning &&
        nBreathsCompared == other.nBreathsCompared &&
        nClassBreathsCompared == other.nClassBreathsCompared &&
        parserVersion == other.parserVersion &&
        sessionId == other.sessionId &&
        skippedReason == other.skippedReason &&
        snoreFl95th == other.snoreFl95th &&
        spearmanClassWeightP == other.spearmanClassWeightP &&
        spearmanClassWeightR == other.spearmanClassWeightR &&
        spearmanFlatnessP == other.spearmanFlatnessP &&
        spearmanFlatnessR == other.spearmanFlatnessR &&
        spearmanFlatteningP == other.spearmanFlatteningP &&
        spearmanFlatteningR == other.spearmanFlatteningR;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, aucClassT25.hashCode);
    _$hash = $jc(_$hash, aucClassT50.hashCode);
    _$hash = $jc(_$hash, aucT25.hashCode);
    _$hash = $jc(_$hash, aucT50.hashCode);
    _$hash = $jc(_$hash, date.hashCode);
    _$hash = $jc(_$hash, deviceFlg95th.hashCode);
    _$hash = $jc(_$hash, durationHours.hashCode);
    _$hash = $jc(_$hash, hasFlgWaveform.hashCode);
    _$hash = $jc(_$hash, lowSampleWarning.hashCode);
    _$hash = $jc(_$hash, nBreathsCompared.hashCode);
    _$hash = $jc(_$hash, nClassBreathsCompared.hashCode);
    _$hash = $jc(_$hash, parserVersion.hashCode);
    _$hash = $jc(_$hash, sessionId.hashCode);
    _$hash = $jc(_$hash, skippedReason.hashCode);
    _$hash = $jc(_$hash, snoreFl95th.hashCode);
    _$hash = $jc(_$hash, spearmanClassWeightP.hashCode);
    _$hash = $jc(_$hash, spearmanClassWeightR.hashCode);
    _$hash = $jc(_$hash, spearmanFlatnessP.hashCode);
    _$hash = $jc(_$hash, spearmanFlatnessR.hashCode);
    _$hash = $jc(_$hash, spearmanFlatteningP.hashCode);
    _$hash = $jc(_$hash, spearmanFlatteningR.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'FlSessionValidation')
          ..add('aucClassT25', aucClassT25)
          ..add('aucClassT50', aucClassT50)
          ..add('aucT25', aucT25)
          ..add('aucT50', aucT50)
          ..add('date', date)
          ..add('deviceFlg95th', deviceFlg95th)
          ..add('durationHours', durationHours)
          ..add('hasFlgWaveform', hasFlgWaveform)
          ..add('lowSampleWarning', lowSampleWarning)
          ..add('nBreathsCompared', nBreathsCompared)
          ..add('nClassBreathsCompared', nClassBreathsCompared)
          ..add('parserVersion', parserVersion)
          ..add('sessionId', sessionId)
          ..add('skippedReason', skippedReason)
          ..add('snoreFl95th', snoreFl95th)
          ..add('spearmanClassWeightP', spearmanClassWeightP)
          ..add('spearmanClassWeightR', spearmanClassWeightR)
          ..add('spearmanFlatnessP', spearmanFlatnessP)
          ..add('spearmanFlatnessR', spearmanFlatnessR)
          ..add('spearmanFlatteningP', spearmanFlatteningP)
          ..add('spearmanFlatteningR', spearmanFlatteningR))
        .toString();
  }
}

class FlSessionValidationBuilder
    implements Builder<FlSessionValidation, FlSessionValidationBuilder> {
  _$FlSessionValidation? _$v;

  num? _aucClassT25;
  num? get aucClassT25 => _$this._aucClassT25;
  set aucClassT25(num? aucClassT25) => _$this._aucClassT25 = aucClassT25;

  num? _aucClassT50;
  num? get aucClassT50 => _$this._aucClassT50;
  set aucClassT50(num? aucClassT50) => _$this._aucClassT50 = aucClassT50;

  num? _aucT25;
  num? get aucT25 => _$this._aucT25;
  set aucT25(num? aucT25) => _$this._aucT25 = aucT25;

  num? _aucT50;
  num? get aucT50 => _$this._aucT50;
  set aucT50(num? aucT50) => _$this._aucT50 = aucT50;

  String? _date;
  String? get date => _$this._date;
  set date(String? date) => _$this._date = date;

  num? _deviceFlg95th;
  num? get deviceFlg95th => _$this._deviceFlg95th;
  set deviceFlg95th(num? deviceFlg95th) =>
      _$this._deviceFlg95th = deviceFlg95th;

  num? _durationHours;
  num? get durationHours => _$this._durationHours;
  set durationHours(num? durationHours) =>
      _$this._durationHours = durationHours;

  bool? _hasFlgWaveform;
  bool? get hasFlgWaveform => _$this._hasFlgWaveform;
  set hasFlgWaveform(bool? hasFlgWaveform) =>
      _$this._hasFlgWaveform = hasFlgWaveform;

  bool? _lowSampleWarning;
  bool? get lowSampleWarning => _$this._lowSampleWarning;
  set lowSampleWarning(bool? lowSampleWarning) =>
      _$this._lowSampleWarning = lowSampleWarning;

  int? _nBreathsCompared;
  int? get nBreathsCompared => _$this._nBreathsCompared;
  set nBreathsCompared(int? nBreathsCompared) =>
      _$this._nBreathsCompared = nBreathsCompared;

  int? _nClassBreathsCompared;
  int? get nClassBreathsCompared => _$this._nClassBreathsCompared;
  set nClassBreathsCompared(int? nClassBreathsCompared) =>
      _$this._nClassBreathsCompared = nClassBreathsCompared;

  String? _parserVersion;
  String? get parserVersion => _$this._parserVersion;
  set parserVersion(String? parserVersion) =>
      _$this._parserVersion = parserVersion;

  int? _sessionId;
  int? get sessionId => _$this._sessionId;
  set sessionId(int? sessionId) => _$this._sessionId = sessionId;

  String? _skippedReason;
  String? get skippedReason => _$this._skippedReason;
  set skippedReason(String? skippedReason) =>
      _$this._skippedReason = skippedReason;

  num? _snoreFl95th;
  num? get snoreFl95th => _$this._snoreFl95th;
  set snoreFl95th(num? snoreFl95th) => _$this._snoreFl95th = snoreFl95th;

  num? _spearmanClassWeightP;
  num? get spearmanClassWeightP => _$this._spearmanClassWeightP;
  set spearmanClassWeightP(num? spearmanClassWeightP) =>
      _$this._spearmanClassWeightP = spearmanClassWeightP;

  num? _spearmanClassWeightR;
  num? get spearmanClassWeightR => _$this._spearmanClassWeightR;
  set spearmanClassWeightR(num? spearmanClassWeightR) =>
      _$this._spearmanClassWeightR = spearmanClassWeightR;

  num? _spearmanFlatnessP;
  num? get spearmanFlatnessP => _$this._spearmanFlatnessP;
  set spearmanFlatnessP(num? spearmanFlatnessP) =>
      _$this._spearmanFlatnessP = spearmanFlatnessP;

  num? _spearmanFlatnessR;
  num? get spearmanFlatnessR => _$this._spearmanFlatnessR;
  set spearmanFlatnessR(num? spearmanFlatnessR) =>
      _$this._spearmanFlatnessR = spearmanFlatnessR;

  num? _spearmanFlatteningP;
  num? get spearmanFlatteningP => _$this._spearmanFlatteningP;
  set spearmanFlatteningP(num? spearmanFlatteningP) =>
      _$this._spearmanFlatteningP = spearmanFlatteningP;

  num? _spearmanFlatteningR;
  num? get spearmanFlatteningR => _$this._spearmanFlatteningR;
  set spearmanFlatteningR(num? spearmanFlatteningR) =>
      _$this._spearmanFlatteningR = spearmanFlatteningR;

  FlSessionValidationBuilder() {
    FlSessionValidation._defaults(this);
  }

  FlSessionValidationBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _aucClassT25 = $v.aucClassT25;
      _aucClassT50 = $v.aucClassT50;
      _aucT25 = $v.aucT25;
      _aucT50 = $v.aucT50;
      _date = $v.date;
      _deviceFlg95th = $v.deviceFlg95th;
      _durationHours = $v.durationHours;
      _hasFlgWaveform = $v.hasFlgWaveform;
      _lowSampleWarning = $v.lowSampleWarning;
      _nBreathsCompared = $v.nBreathsCompared;
      _nClassBreathsCompared = $v.nClassBreathsCompared;
      _parserVersion = $v.parserVersion;
      _sessionId = $v.sessionId;
      _skippedReason = $v.skippedReason;
      _snoreFl95th = $v.snoreFl95th;
      _spearmanClassWeightP = $v.spearmanClassWeightP;
      _spearmanClassWeightR = $v.spearmanClassWeightR;
      _spearmanFlatnessP = $v.spearmanFlatnessP;
      _spearmanFlatnessR = $v.spearmanFlatnessR;
      _spearmanFlatteningP = $v.spearmanFlatteningP;
      _spearmanFlatteningR = $v.spearmanFlatteningR;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(FlSessionValidation other) {
    _$v = other as _$FlSessionValidation;
  }

  @override
  void update(void Function(FlSessionValidationBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  FlSessionValidation build() => _build();

  _$FlSessionValidation _build() {
    final _$result = _$v ??
        _$FlSessionValidation._(
          aucClassT25: aucClassT25,
          aucClassT50: aucClassT50,
          aucT25: aucT25,
          aucT50: aucT50,
          date: BuiltValueNullFieldError.checkNotNull(
              date, r'FlSessionValidation', 'date'),
          deviceFlg95th: deviceFlg95th,
          durationHours: BuiltValueNullFieldError.checkNotNull(
              durationHours, r'FlSessionValidation', 'durationHours'),
          hasFlgWaveform: BuiltValueNullFieldError.checkNotNull(
              hasFlgWaveform, r'FlSessionValidation', 'hasFlgWaveform'),
          lowSampleWarning: lowSampleWarning,
          nBreathsCompared: nBreathsCompared,
          nClassBreathsCompared: nClassBreathsCompared,
          parserVersion: BuiltValueNullFieldError.checkNotNull(
              parserVersion, r'FlSessionValidation', 'parserVersion'),
          sessionId: BuiltValueNullFieldError.checkNotNull(
              sessionId, r'FlSessionValidation', 'sessionId'),
          skippedReason: skippedReason,
          snoreFl95th: snoreFl95th,
          spearmanClassWeightP: spearmanClassWeightP,
          spearmanClassWeightR: spearmanClassWeightR,
          spearmanFlatnessP: spearmanFlatnessP,
          spearmanFlatnessR: spearmanFlatnessR,
          spearmanFlatteningP: spearmanFlatteningP,
          spearmanFlatteningR: spearmanFlatteningR,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
