// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'trends_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$TrendsResponse extends TrendsResponse {
  @override
  final BuiltList<BuiltList<JsonObject?>> ahi;
  @override
  final BuiltList<BuiltList<JsonObject?>> bedtime;
  @override
  final BuiltList<BuiltList<JsonObject?>>? bmi;
  @override
  final BuiltList<BuiltList<JsonObject?>> cai;
  @override
  final BuiltList<BuiltList<JsonObject?>> epap;
  @override
  final BuiltList<BuiltList<JsonObject?>> hi;
  @override
  final BuiltList<BuiltList<JsonObject?>> leak;
  @override
  final BuiltList<BuiltList<JsonObject?>> mv;
  @override
  final BuiltList<BuiltList<JsonObject?>> oai;
  @override
  final BuiltList<BuiltList<JsonObject?>> pressure;
  @override
  final BuiltList<BuiltList<JsonObject?>> pulse;
  @override
  final BuiltList<BuiltList<JsonObject?>> rera;
  @override
  final BuiltList<BuiltList<JsonObject?>> rr;
  @override
  final BuiltList<BuiltList<JsonObject?>>? sleepEfficiency;
  @override
  final BuiltList<BuiltList<JsonObject?>> spo2;
  @override
  final BuiltList<BuiltList<JsonObject?>> timeInApnea;
  @override
  final BuiltList<BuiltList<JsonObject?>>? totalSleepHours;
  @override
  final BuiltList<BuiltList<JsonObject?>> tv;
  @override
  final BuiltList<BuiltList<JsonObject?>> uai;
  @override
  final BuiltList<BuiltList<JsonObject?>> usage;
  @override
  final BuiltList<BuiltList<JsonObject?>> wakeTime;
  @override
  final BuiltList<BuiltList<JsonObject?>>? weight;

  factory _$TrendsResponse([void Function(TrendsResponseBuilder)? updates]) =>
      (TrendsResponseBuilder()..update(updates))._build();

  _$TrendsResponse._(
      {required this.ahi,
      required this.bedtime,
      this.bmi,
      required this.cai,
      required this.epap,
      required this.hi,
      required this.leak,
      required this.mv,
      required this.oai,
      required this.pressure,
      required this.pulse,
      required this.rera,
      required this.rr,
      this.sleepEfficiency,
      required this.spo2,
      required this.timeInApnea,
      this.totalSleepHours,
      required this.tv,
      required this.uai,
      required this.usage,
      required this.wakeTime,
      this.weight})
      : super._();
  @override
  TrendsResponse rebuild(void Function(TrendsResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  TrendsResponseBuilder toBuilder() => TrendsResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is TrendsResponse &&
        ahi == other.ahi &&
        bedtime == other.bedtime &&
        bmi == other.bmi &&
        cai == other.cai &&
        epap == other.epap &&
        hi == other.hi &&
        leak == other.leak &&
        mv == other.mv &&
        oai == other.oai &&
        pressure == other.pressure &&
        pulse == other.pulse &&
        rera == other.rera &&
        rr == other.rr &&
        sleepEfficiency == other.sleepEfficiency &&
        spo2 == other.spo2 &&
        timeInApnea == other.timeInApnea &&
        totalSleepHours == other.totalSleepHours &&
        tv == other.tv &&
        uai == other.uai &&
        usage == other.usage &&
        wakeTime == other.wakeTime &&
        weight == other.weight;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, ahi.hashCode);
    _$hash = $jc(_$hash, bedtime.hashCode);
    _$hash = $jc(_$hash, bmi.hashCode);
    _$hash = $jc(_$hash, cai.hashCode);
    _$hash = $jc(_$hash, epap.hashCode);
    _$hash = $jc(_$hash, hi.hashCode);
    _$hash = $jc(_$hash, leak.hashCode);
    _$hash = $jc(_$hash, mv.hashCode);
    _$hash = $jc(_$hash, oai.hashCode);
    _$hash = $jc(_$hash, pressure.hashCode);
    _$hash = $jc(_$hash, pulse.hashCode);
    _$hash = $jc(_$hash, rera.hashCode);
    _$hash = $jc(_$hash, rr.hashCode);
    _$hash = $jc(_$hash, sleepEfficiency.hashCode);
    _$hash = $jc(_$hash, spo2.hashCode);
    _$hash = $jc(_$hash, timeInApnea.hashCode);
    _$hash = $jc(_$hash, totalSleepHours.hashCode);
    _$hash = $jc(_$hash, tv.hashCode);
    _$hash = $jc(_$hash, uai.hashCode);
    _$hash = $jc(_$hash, usage.hashCode);
    _$hash = $jc(_$hash, wakeTime.hashCode);
    _$hash = $jc(_$hash, weight.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'TrendsResponse')
          ..add('ahi', ahi)
          ..add('bedtime', bedtime)
          ..add('bmi', bmi)
          ..add('cai', cai)
          ..add('epap', epap)
          ..add('hi', hi)
          ..add('leak', leak)
          ..add('mv', mv)
          ..add('oai', oai)
          ..add('pressure', pressure)
          ..add('pulse', pulse)
          ..add('rera', rera)
          ..add('rr', rr)
          ..add('sleepEfficiency', sleepEfficiency)
          ..add('spo2', spo2)
          ..add('timeInApnea', timeInApnea)
          ..add('totalSleepHours', totalSleepHours)
          ..add('tv', tv)
          ..add('uai', uai)
          ..add('usage', usage)
          ..add('wakeTime', wakeTime)
          ..add('weight', weight))
        .toString();
  }
}

class TrendsResponseBuilder
    implements Builder<TrendsResponse, TrendsResponseBuilder> {
  _$TrendsResponse? _$v;

  ListBuilder<BuiltList<JsonObject?>>? _ahi;
  ListBuilder<BuiltList<JsonObject?>> get ahi =>
      _$this._ahi ??= ListBuilder<BuiltList<JsonObject?>>();
  set ahi(ListBuilder<BuiltList<JsonObject?>>? ahi) => _$this._ahi = ahi;

  ListBuilder<BuiltList<JsonObject?>>? _bedtime;
  ListBuilder<BuiltList<JsonObject?>> get bedtime =>
      _$this._bedtime ??= ListBuilder<BuiltList<JsonObject?>>();
  set bedtime(ListBuilder<BuiltList<JsonObject?>>? bedtime) =>
      _$this._bedtime = bedtime;

  ListBuilder<BuiltList<JsonObject?>>? _bmi;
  ListBuilder<BuiltList<JsonObject?>> get bmi =>
      _$this._bmi ??= ListBuilder<BuiltList<JsonObject?>>();
  set bmi(ListBuilder<BuiltList<JsonObject?>>? bmi) => _$this._bmi = bmi;

  ListBuilder<BuiltList<JsonObject?>>? _cai;
  ListBuilder<BuiltList<JsonObject?>> get cai =>
      _$this._cai ??= ListBuilder<BuiltList<JsonObject?>>();
  set cai(ListBuilder<BuiltList<JsonObject?>>? cai) => _$this._cai = cai;

  ListBuilder<BuiltList<JsonObject?>>? _epap;
  ListBuilder<BuiltList<JsonObject?>> get epap =>
      _$this._epap ??= ListBuilder<BuiltList<JsonObject?>>();
  set epap(ListBuilder<BuiltList<JsonObject?>>? epap) => _$this._epap = epap;

  ListBuilder<BuiltList<JsonObject?>>? _hi;
  ListBuilder<BuiltList<JsonObject?>> get hi =>
      _$this._hi ??= ListBuilder<BuiltList<JsonObject?>>();
  set hi(ListBuilder<BuiltList<JsonObject?>>? hi) => _$this._hi = hi;

  ListBuilder<BuiltList<JsonObject?>>? _leak;
  ListBuilder<BuiltList<JsonObject?>> get leak =>
      _$this._leak ??= ListBuilder<BuiltList<JsonObject?>>();
  set leak(ListBuilder<BuiltList<JsonObject?>>? leak) => _$this._leak = leak;

  ListBuilder<BuiltList<JsonObject?>>? _mv;
  ListBuilder<BuiltList<JsonObject?>> get mv =>
      _$this._mv ??= ListBuilder<BuiltList<JsonObject?>>();
  set mv(ListBuilder<BuiltList<JsonObject?>>? mv) => _$this._mv = mv;

  ListBuilder<BuiltList<JsonObject?>>? _oai;
  ListBuilder<BuiltList<JsonObject?>> get oai =>
      _$this._oai ??= ListBuilder<BuiltList<JsonObject?>>();
  set oai(ListBuilder<BuiltList<JsonObject?>>? oai) => _$this._oai = oai;

  ListBuilder<BuiltList<JsonObject?>>? _pressure;
  ListBuilder<BuiltList<JsonObject?>> get pressure =>
      _$this._pressure ??= ListBuilder<BuiltList<JsonObject?>>();
  set pressure(ListBuilder<BuiltList<JsonObject?>>? pressure) =>
      _$this._pressure = pressure;

  ListBuilder<BuiltList<JsonObject?>>? _pulse;
  ListBuilder<BuiltList<JsonObject?>> get pulse =>
      _$this._pulse ??= ListBuilder<BuiltList<JsonObject?>>();
  set pulse(ListBuilder<BuiltList<JsonObject?>>? pulse) =>
      _$this._pulse = pulse;

  ListBuilder<BuiltList<JsonObject?>>? _rera;
  ListBuilder<BuiltList<JsonObject?>> get rera =>
      _$this._rera ??= ListBuilder<BuiltList<JsonObject?>>();
  set rera(ListBuilder<BuiltList<JsonObject?>>? rera) => _$this._rera = rera;

  ListBuilder<BuiltList<JsonObject?>>? _rr;
  ListBuilder<BuiltList<JsonObject?>> get rr =>
      _$this._rr ??= ListBuilder<BuiltList<JsonObject?>>();
  set rr(ListBuilder<BuiltList<JsonObject?>>? rr) => _$this._rr = rr;

  ListBuilder<BuiltList<JsonObject?>>? _sleepEfficiency;
  ListBuilder<BuiltList<JsonObject?>> get sleepEfficiency =>
      _$this._sleepEfficiency ??= ListBuilder<BuiltList<JsonObject?>>();
  set sleepEfficiency(ListBuilder<BuiltList<JsonObject?>>? sleepEfficiency) =>
      _$this._sleepEfficiency = sleepEfficiency;

  ListBuilder<BuiltList<JsonObject?>>? _spo2;
  ListBuilder<BuiltList<JsonObject?>> get spo2 =>
      _$this._spo2 ??= ListBuilder<BuiltList<JsonObject?>>();
  set spo2(ListBuilder<BuiltList<JsonObject?>>? spo2) => _$this._spo2 = spo2;

  ListBuilder<BuiltList<JsonObject?>>? _timeInApnea;
  ListBuilder<BuiltList<JsonObject?>> get timeInApnea =>
      _$this._timeInApnea ??= ListBuilder<BuiltList<JsonObject?>>();
  set timeInApnea(ListBuilder<BuiltList<JsonObject?>>? timeInApnea) =>
      _$this._timeInApnea = timeInApnea;

  ListBuilder<BuiltList<JsonObject?>>? _totalSleepHours;
  ListBuilder<BuiltList<JsonObject?>> get totalSleepHours =>
      _$this._totalSleepHours ??= ListBuilder<BuiltList<JsonObject?>>();
  set totalSleepHours(ListBuilder<BuiltList<JsonObject?>>? totalSleepHours) =>
      _$this._totalSleepHours = totalSleepHours;

  ListBuilder<BuiltList<JsonObject?>>? _tv;
  ListBuilder<BuiltList<JsonObject?>> get tv =>
      _$this._tv ??= ListBuilder<BuiltList<JsonObject?>>();
  set tv(ListBuilder<BuiltList<JsonObject?>>? tv) => _$this._tv = tv;

  ListBuilder<BuiltList<JsonObject?>>? _uai;
  ListBuilder<BuiltList<JsonObject?>> get uai =>
      _$this._uai ??= ListBuilder<BuiltList<JsonObject?>>();
  set uai(ListBuilder<BuiltList<JsonObject?>>? uai) => _$this._uai = uai;

  ListBuilder<BuiltList<JsonObject?>>? _usage;
  ListBuilder<BuiltList<JsonObject?>> get usage =>
      _$this._usage ??= ListBuilder<BuiltList<JsonObject?>>();
  set usage(ListBuilder<BuiltList<JsonObject?>>? usage) =>
      _$this._usage = usage;

  ListBuilder<BuiltList<JsonObject?>>? _wakeTime;
  ListBuilder<BuiltList<JsonObject?>> get wakeTime =>
      _$this._wakeTime ??= ListBuilder<BuiltList<JsonObject?>>();
  set wakeTime(ListBuilder<BuiltList<JsonObject?>>? wakeTime) =>
      _$this._wakeTime = wakeTime;

  ListBuilder<BuiltList<JsonObject?>>? _weight;
  ListBuilder<BuiltList<JsonObject?>> get weight =>
      _$this._weight ??= ListBuilder<BuiltList<JsonObject?>>();
  set weight(ListBuilder<BuiltList<JsonObject?>>? weight) =>
      _$this._weight = weight;

  TrendsResponseBuilder() {
    TrendsResponse._defaults(this);
  }

  TrendsResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _ahi = $v.ahi.toBuilder();
      _bedtime = $v.bedtime.toBuilder();
      _bmi = $v.bmi?.toBuilder();
      _cai = $v.cai.toBuilder();
      _epap = $v.epap.toBuilder();
      _hi = $v.hi.toBuilder();
      _leak = $v.leak.toBuilder();
      _mv = $v.mv.toBuilder();
      _oai = $v.oai.toBuilder();
      _pressure = $v.pressure.toBuilder();
      _pulse = $v.pulse.toBuilder();
      _rera = $v.rera.toBuilder();
      _rr = $v.rr.toBuilder();
      _sleepEfficiency = $v.sleepEfficiency?.toBuilder();
      _spo2 = $v.spo2.toBuilder();
      _timeInApnea = $v.timeInApnea.toBuilder();
      _totalSleepHours = $v.totalSleepHours?.toBuilder();
      _tv = $v.tv.toBuilder();
      _uai = $v.uai.toBuilder();
      _usage = $v.usage.toBuilder();
      _wakeTime = $v.wakeTime.toBuilder();
      _weight = $v.weight?.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(TrendsResponse other) {
    _$v = other as _$TrendsResponse;
  }

  @override
  void update(void Function(TrendsResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  TrendsResponse build() => _build();

  _$TrendsResponse _build() {
    _$TrendsResponse _$result;
    try {
      _$result = _$v ??
          _$TrendsResponse._(
            ahi: ahi.build(),
            bedtime: bedtime.build(),
            bmi: _bmi?.build(),
            cai: cai.build(),
            epap: epap.build(),
            hi: hi.build(),
            leak: leak.build(),
            mv: mv.build(),
            oai: oai.build(),
            pressure: pressure.build(),
            pulse: pulse.build(),
            rera: rera.build(),
            rr: rr.build(),
            sleepEfficiency: _sleepEfficiency?.build(),
            spo2: spo2.build(),
            timeInApnea: timeInApnea.build(),
            totalSleepHours: _totalSleepHours?.build(),
            tv: tv.build(),
            uai: uai.build(),
            usage: usage.build(),
            wakeTime: wakeTime.build(),
            weight: _weight?.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'ahi';
        ahi.build();
        _$failedField = 'bedtime';
        bedtime.build();
        _$failedField = 'bmi';
        _bmi?.build();
        _$failedField = 'cai';
        cai.build();
        _$failedField = 'epap';
        epap.build();
        _$failedField = 'hi';
        hi.build();
        _$failedField = 'leak';
        leak.build();
        _$failedField = 'mv';
        mv.build();
        _$failedField = 'oai';
        oai.build();
        _$failedField = 'pressure';
        pressure.build();
        _$failedField = 'pulse';
        pulse.build();
        _$failedField = 'rera';
        rera.build();
        _$failedField = 'rr';
        rr.build();
        _$failedField = 'sleepEfficiency';
        _sleepEfficiency?.build();
        _$failedField = 'spo2';
        spo2.build();
        _$failedField = 'timeInApnea';
        timeInApnea.build();
        _$failedField = 'totalSleepHours';
        _totalSleepHours?.build();
        _$failedField = 'tv';
        tv.build();
        _$failedField = 'uai';
        uai.build();
        _$failedField = 'usage';
        usage.build();
        _$failedField = 'wakeTime';
        wakeTime.build();
        _$failedField = 'weight';
        _weight?.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'TrendsResponse', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
