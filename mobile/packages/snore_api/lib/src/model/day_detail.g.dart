// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'day_detail.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$DayDetail extends DayDetail {
  @override
  final num? ahi;
  @override
  final num? ahiComputed;
  @override
  final num? avgLeak;
  @override
  final num? avgPressure;
  @override
  final num? avgSpo2;
  @override
  final num? cai;
  @override
  final num? caiComputed;
  @override
  final int? centralApneas;
  @override
  final DeviceChannelStats? channelStats;
  @override
  final Date date;
  @override
  final int deviceId;
  @override
  final num? epap95th;
  @override
  final num? epap995th;
  @override
  final num? epapMax;
  @override
  final num? epapMean;
  @override
  final num? epapMedian;
  @override
  final num? epapMin;
  @override
  final int? feeling;
  @override
  final bool? hasBookmarks;
  @override
  final bool? hasNotes;
  @override
  final HealthNightSummaryRead? healthSleep;
  @override
  final num? hi;
  @override
  final num? hiComputed;
  @override
  final int? hypopneas;
  @override
  final IndexSource? indexSource;
  @override
  final NightJournalRead? journal;
  @override
  final num? leak95th;
  @override
  final num? leak995th;
  @override
  final num? leakMax;
  @override
  final num? leakMean;
  @override
  final num? leakMin;
  @override
  final LeakRedlineStats? leakRedline;
  @override
  final BuiltList<MaskOnSpan>? maskOnSpans;
  @override
  final num? oai;
  @override
  final num? oaiComputed;
  @override
  final int? obstructiveApneas;
  @override
  final num? pressure95th;
  @override
  final num? pressure995th;
  @override
  final num? pressureMax;
  @override
  final num? pressureMedian;
  @override
  final num? pressureMin;
  @override
  final int? reras;
  @override
  final BuiltList<RunningAhiSegment>? runningAhi;
  @override
  final int sessionCount;
  @override
  final BuiltList<int>? sessionIds;
  @override
  final num? spo2Max;
  @override
  final num? spo2Min;
  @override
  final TimeAtPressure? timeAtPressure;
  @override
  final num? timeInApneaSeconds;
  @override
  final num? totalTherapyHours;
  @override
  final int? unclassifiedApneas;

  factory _$DayDetail([void Function(DayDetailBuilder)? updates]) =>
      (DayDetailBuilder()..update(updates))._build();

  _$DayDetail._(
      {this.ahi,
      this.ahiComputed,
      this.avgLeak,
      this.avgPressure,
      this.avgSpo2,
      this.cai,
      this.caiComputed,
      this.centralApneas,
      this.channelStats,
      required this.date,
      required this.deviceId,
      this.epap95th,
      this.epap995th,
      this.epapMax,
      this.epapMean,
      this.epapMedian,
      this.epapMin,
      this.feeling,
      this.hasBookmarks,
      this.hasNotes,
      this.healthSleep,
      this.hi,
      this.hiComputed,
      this.hypopneas,
      this.indexSource,
      this.journal,
      this.leak95th,
      this.leak995th,
      this.leakMax,
      this.leakMean,
      this.leakMin,
      this.leakRedline,
      this.maskOnSpans,
      this.oai,
      this.oaiComputed,
      this.obstructiveApneas,
      this.pressure95th,
      this.pressure995th,
      this.pressureMax,
      this.pressureMedian,
      this.pressureMin,
      this.reras,
      this.runningAhi,
      required this.sessionCount,
      this.sessionIds,
      this.spo2Max,
      this.spo2Min,
      this.timeAtPressure,
      this.timeInApneaSeconds,
      this.totalTherapyHours,
      this.unclassifiedApneas})
      : super._();
  @override
  DayDetail rebuild(void Function(DayDetailBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  DayDetailBuilder toBuilder() => DayDetailBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is DayDetail &&
        ahi == other.ahi &&
        ahiComputed == other.ahiComputed &&
        avgLeak == other.avgLeak &&
        avgPressure == other.avgPressure &&
        avgSpo2 == other.avgSpo2 &&
        cai == other.cai &&
        caiComputed == other.caiComputed &&
        centralApneas == other.centralApneas &&
        channelStats == other.channelStats &&
        date == other.date &&
        deviceId == other.deviceId &&
        epap95th == other.epap95th &&
        epap995th == other.epap995th &&
        epapMax == other.epapMax &&
        epapMean == other.epapMean &&
        epapMedian == other.epapMedian &&
        epapMin == other.epapMin &&
        feeling == other.feeling &&
        hasBookmarks == other.hasBookmarks &&
        hasNotes == other.hasNotes &&
        healthSleep == other.healthSleep &&
        hi == other.hi &&
        hiComputed == other.hiComputed &&
        hypopneas == other.hypopneas &&
        indexSource == other.indexSource &&
        journal == other.journal &&
        leak95th == other.leak95th &&
        leak995th == other.leak995th &&
        leakMax == other.leakMax &&
        leakMean == other.leakMean &&
        leakMin == other.leakMin &&
        leakRedline == other.leakRedline &&
        maskOnSpans == other.maskOnSpans &&
        oai == other.oai &&
        oaiComputed == other.oaiComputed &&
        obstructiveApneas == other.obstructiveApneas &&
        pressure95th == other.pressure95th &&
        pressure995th == other.pressure995th &&
        pressureMax == other.pressureMax &&
        pressureMedian == other.pressureMedian &&
        pressureMin == other.pressureMin &&
        reras == other.reras &&
        runningAhi == other.runningAhi &&
        sessionCount == other.sessionCount &&
        sessionIds == other.sessionIds &&
        spo2Max == other.spo2Max &&
        spo2Min == other.spo2Min &&
        timeAtPressure == other.timeAtPressure &&
        timeInApneaSeconds == other.timeInApneaSeconds &&
        totalTherapyHours == other.totalTherapyHours &&
        unclassifiedApneas == other.unclassifiedApneas;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, ahi.hashCode);
    _$hash = $jc(_$hash, ahiComputed.hashCode);
    _$hash = $jc(_$hash, avgLeak.hashCode);
    _$hash = $jc(_$hash, avgPressure.hashCode);
    _$hash = $jc(_$hash, avgSpo2.hashCode);
    _$hash = $jc(_$hash, cai.hashCode);
    _$hash = $jc(_$hash, caiComputed.hashCode);
    _$hash = $jc(_$hash, centralApneas.hashCode);
    _$hash = $jc(_$hash, channelStats.hashCode);
    _$hash = $jc(_$hash, date.hashCode);
    _$hash = $jc(_$hash, deviceId.hashCode);
    _$hash = $jc(_$hash, epap95th.hashCode);
    _$hash = $jc(_$hash, epap995th.hashCode);
    _$hash = $jc(_$hash, epapMax.hashCode);
    _$hash = $jc(_$hash, epapMean.hashCode);
    _$hash = $jc(_$hash, epapMedian.hashCode);
    _$hash = $jc(_$hash, epapMin.hashCode);
    _$hash = $jc(_$hash, feeling.hashCode);
    _$hash = $jc(_$hash, hasBookmarks.hashCode);
    _$hash = $jc(_$hash, hasNotes.hashCode);
    _$hash = $jc(_$hash, healthSleep.hashCode);
    _$hash = $jc(_$hash, hi.hashCode);
    _$hash = $jc(_$hash, hiComputed.hashCode);
    _$hash = $jc(_$hash, hypopneas.hashCode);
    _$hash = $jc(_$hash, indexSource.hashCode);
    _$hash = $jc(_$hash, journal.hashCode);
    _$hash = $jc(_$hash, leak95th.hashCode);
    _$hash = $jc(_$hash, leak995th.hashCode);
    _$hash = $jc(_$hash, leakMax.hashCode);
    _$hash = $jc(_$hash, leakMean.hashCode);
    _$hash = $jc(_$hash, leakMin.hashCode);
    _$hash = $jc(_$hash, leakRedline.hashCode);
    _$hash = $jc(_$hash, maskOnSpans.hashCode);
    _$hash = $jc(_$hash, oai.hashCode);
    _$hash = $jc(_$hash, oaiComputed.hashCode);
    _$hash = $jc(_$hash, obstructiveApneas.hashCode);
    _$hash = $jc(_$hash, pressure95th.hashCode);
    _$hash = $jc(_$hash, pressure995th.hashCode);
    _$hash = $jc(_$hash, pressureMax.hashCode);
    _$hash = $jc(_$hash, pressureMedian.hashCode);
    _$hash = $jc(_$hash, pressureMin.hashCode);
    _$hash = $jc(_$hash, reras.hashCode);
    _$hash = $jc(_$hash, runningAhi.hashCode);
    _$hash = $jc(_$hash, sessionCount.hashCode);
    _$hash = $jc(_$hash, sessionIds.hashCode);
    _$hash = $jc(_$hash, spo2Max.hashCode);
    _$hash = $jc(_$hash, spo2Min.hashCode);
    _$hash = $jc(_$hash, timeAtPressure.hashCode);
    _$hash = $jc(_$hash, timeInApneaSeconds.hashCode);
    _$hash = $jc(_$hash, totalTherapyHours.hashCode);
    _$hash = $jc(_$hash, unclassifiedApneas.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'DayDetail')
          ..add('ahi', ahi)
          ..add('ahiComputed', ahiComputed)
          ..add('avgLeak', avgLeak)
          ..add('avgPressure', avgPressure)
          ..add('avgSpo2', avgSpo2)
          ..add('cai', cai)
          ..add('caiComputed', caiComputed)
          ..add('centralApneas', centralApneas)
          ..add('channelStats', channelStats)
          ..add('date', date)
          ..add('deviceId', deviceId)
          ..add('epap95th', epap95th)
          ..add('epap995th', epap995th)
          ..add('epapMax', epapMax)
          ..add('epapMean', epapMean)
          ..add('epapMedian', epapMedian)
          ..add('epapMin', epapMin)
          ..add('feeling', feeling)
          ..add('hasBookmarks', hasBookmarks)
          ..add('hasNotes', hasNotes)
          ..add('healthSleep', healthSleep)
          ..add('hi', hi)
          ..add('hiComputed', hiComputed)
          ..add('hypopneas', hypopneas)
          ..add('indexSource', indexSource)
          ..add('journal', journal)
          ..add('leak95th', leak95th)
          ..add('leak995th', leak995th)
          ..add('leakMax', leakMax)
          ..add('leakMean', leakMean)
          ..add('leakMin', leakMin)
          ..add('leakRedline', leakRedline)
          ..add('maskOnSpans', maskOnSpans)
          ..add('oai', oai)
          ..add('oaiComputed', oaiComputed)
          ..add('obstructiveApneas', obstructiveApneas)
          ..add('pressure95th', pressure95th)
          ..add('pressure995th', pressure995th)
          ..add('pressureMax', pressureMax)
          ..add('pressureMedian', pressureMedian)
          ..add('pressureMin', pressureMin)
          ..add('reras', reras)
          ..add('runningAhi', runningAhi)
          ..add('sessionCount', sessionCount)
          ..add('sessionIds', sessionIds)
          ..add('spo2Max', spo2Max)
          ..add('spo2Min', spo2Min)
          ..add('timeAtPressure', timeAtPressure)
          ..add('timeInApneaSeconds', timeInApneaSeconds)
          ..add('totalTherapyHours', totalTherapyHours)
          ..add('unclassifiedApneas', unclassifiedApneas))
        .toString();
  }
}

class DayDetailBuilder implements Builder<DayDetail, DayDetailBuilder> {
  _$DayDetail? _$v;

  num? _ahi;
  num? get ahi => _$this._ahi;
  set ahi(num? ahi) => _$this._ahi = ahi;

  num? _ahiComputed;
  num? get ahiComputed => _$this._ahiComputed;
  set ahiComputed(num? ahiComputed) => _$this._ahiComputed = ahiComputed;

  num? _avgLeak;
  num? get avgLeak => _$this._avgLeak;
  set avgLeak(num? avgLeak) => _$this._avgLeak = avgLeak;

  num? _avgPressure;
  num? get avgPressure => _$this._avgPressure;
  set avgPressure(num? avgPressure) => _$this._avgPressure = avgPressure;

  num? _avgSpo2;
  num? get avgSpo2 => _$this._avgSpo2;
  set avgSpo2(num? avgSpo2) => _$this._avgSpo2 = avgSpo2;

  num? _cai;
  num? get cai => _$this._cai;
  set cai(num? cai) => _$this._cai = cai;

  num? _caiComputed;
  num? get caiComputed => _$this._caiComputed;
  set caiComputed(num? caiComputed) => _$this._caiComputed = caiComputed;

  int? _centralApneas;
  int? get centralApneas => _$this._centralApneas;
  set centralApneas(int? centralApneas) =>
      _$this._centralApneas = centralApneas;

  DeviceChannelStatsBuilder? _channelStats;
  DeviceChannelStatsBuilder get channelStats =>
      _$this._channelStats ??= DeviceChannelStatsBuilder();
  set channelStats(DeviceChannelStatsBuilder? channelStats) =>
      _$this._channelStats = channelStats;

  Date? _date;
  Date? get date => _$this._date;
  set date(Date? date) => _$this._date = date;

  int? _deviceId;
  int? get deviceId => _$this._deviceId;
  set deviceId(int? deviceId) => _$this._deviceId = deviceId;

  num? _epap95th;
  num? get epap95th => _$this._epap95th;
  set epap95th(num? epap95th) => _$this._epap95th = epap95th;

  num? _epap995th;
  num? get epap995th => _$this._epap995th;
  set epap995th(num? epap995th) => _$this._epap995th = epap995th;

  num? _epapMax;
  num? get epapMax => _$this._epapMax;
  set epapMax(num? epapMax) => _$this._epapMax = epapMax;

  num? _epapMean;
  num? get epapMean => _$this._epapMean;
  set epapMean(num? epapMean) => _$this._epapMean = epapMean;

  num? _epapMedian;
  num? get epapMedian => _$this._epapMedian;
  set epapMedian(num? epapMedian) => _$this._epapMedian = epapMedian;

  num? _epapMin;
  num? get epapMin => _$this._epapMin;
  set epapMin(num? epapMin) => _$this._epapMin = epapMin;

  int? _feeling;
  int? get feeling => _$this._feeling;
  set feeling(int? feeling) => _$this._feeling = feeling;

  bool? _hasBookmarks;
  bool? get hasBookmarks => _$this._hasBookmarks;
  set hasBookmarks(bool? hasBookmarks) => _$this._hasBookmarks = hasBookmarks;

  bool? _hasNotes;
  bool? get hasNotes => _$this._hasNotes;
  set hasNotes(bool? hasNotes) => _$this._hasNotes = hasNotes;

  HealthNightSummaryReadBuilder? _healthSleep;
  HealthNightSummaryReadBuilder get healthSleep =>
      _$this._healthSleep ??= HealthNightSummaryReadBuilder();
  set healthSleep(HealthNightSummaryReadBuilder? healthSleep) =>
      _$this._healthSleep = healthSleep;

  num? _hi;
  num? get hi => _$this._hi;
  set hi(num? hi) => _$this._hi = hi;

  num? _hiComputed;
  num? get hiComputed => _$this._hiComputed;
  set hiComputed(num? hiComputed) => _$this._hiComputed = hiComputed;

  int? _hypopneas;
  int? get hypopneas => _$this._hypopneas;
  set hypopneas(int? hypopneas) => _$this._hypopneas = hypopneas;

  IndexSource? _indexSource;
  IndexSource? get indexSource => _$this._indexSource;
  set indexSource(IndexSource? indexSource) =>
      _$this._indexSource = indexSource;

  NightJournalReadBuilder? _journal;
  NightJournalReadBuilder get journal =>
      _$this._journal ??= NightJournalReadBuilder();
  set journal(NightJournalReadBuilder? journal) => _$this._journal = journal;

  num? _leak95th;
  num? get leak95th => _$this._leak95th;
  set leak95th(num? leak95th) => _$this._leak95th = leak95th;

  num? _leak995th;
  num? get leak995th => _$this._leak995th;
  set leak995th(num? leak995th) => _$this._leak995th = leak995th;

  num? _leakMax;
  num? get leakMax => _$this._leakMax;
  set leakMax(num? leakMax) => _$this._leakMax = leakMax;

  num? _leakMean;
  num? get leakMean => _$this._leakMean;
  set leakMean(num? leakMean) => _$this._leakMean = leakMean;

  num? _leakMin;
  num? get leakMin => _$this._leakMin;
  set leakMin(num? leakMin) => _$this._leakMin = leakMin;

  LeakRedlineStatsBuilder? _leakRedline;
  LeakRedlineStatsBuilder get leakRedline =>
      _$this._leakRedline ??= LeakRedlineStatsBuilder();
  set leakRedline(LeakRedlineStatsBuilder? leakRedline) =>
      _$this._leakRedline = leakRedline;

  ListBuilder<MaskOnSpan>? _maskOnSpans;
  ListBuilder<MaskOnSpan> get maskOnSpans =>
      _$this._maskOnSpans ??= ListBuilder<MaskOnSpan>();
  set maskOnSpans(ListBuilder<MaskOnSpan>? maskOnSpans) =>
      _$this._maskOnSpans = maskOnSpans;

  num? _oai;
  num? get oai => _$this._oai;
  set oai(num? oai) => _$this._oai = oai;

  num? _oaiComputed;
  num? get oaiComputed => _$this._oaiComputed;
  set oaiComputed(num? oaiComputed) => _$this._oaiComputed = oaiComputed;

  int? _obstructiveApneas;
  int? get obstructiveApneas => _$this._obstructiveApneas;
  set obstructiveApneas(int? obstructiveApneas) =>
      _$this._obstructiveApneas = obstructiveApneas;

  num? _pressure95th;
  num? get pressure95th => _$this._pressure95th;
  set pressure95th(num? pressure95th) => _$this._pressure95th = pressure95th;

  num? _pressure995th;
  num? get pressure995th => _$this._pressure995th;
  set pressure995th(num? pressure995th) =>
      _$this._pressure995th = pressure995th;

  num? _pressureMax;
  num? get pressureMax => _$this._pressureMax;
  set pressureMax(num? pressureMax) => _$this._pressureMax = pressureMax;

  num? _pressureMedian;
  num? get pressureMedian => _$this._pressureMedian;
  set pressureMedian(num? pressureMedian) =>
      _$this._pressureMedian = pressureMedian;

  num? _pressureMin;
  num? get pressureMin => _$this._pressureMin;
  set pressureMin(num? pressureMin) => _$this._pressureMin = pressureMin;

  int? _reras;
  int? get reras => _$this._reras;
  set reras(int? reras) => _$this._reras = reras;

  ListBuilder<RunningAhiSegment>? _runningAhi;
  ListBuilder<RunningAhiSegment> get runningAhi =>
      _$this._runningAhi ??= ListBuilder<RunningAhiSegment>();
  set runningAhi(ListBuilder<RunningAhiSegment>? runningAhi) =>
      _$this._runningAhi = runningAhi;

  int? _sessionCount;
  int? get sessionCount => _$this._sessionCount;
  set sessionCount(int? sessionCount) => _$this._sessionCount = sessionCount;

  ListBuilder<int>? _sessionIds;
  ListBuilder<int> get sessionIds => _$this._sessionIds ??= ListBuilder<int>();
  set sessionIds(ListBuilder<int>? sessionIds) =>
      _$this._sessionIds = sessionIds;

  num? _spo2Max;
  num? get spo2Max => _$this._spo2Max;
  set spo2Max(num? spo2Max) => _$this._spo2Max = spo2Max;

  num? _spo2Min;
  num? get spo2Min => _$this._spo2Min;
  set spo2Min(num? spo2Min) => _$this._spo2Min = spo2Min;

  TimeAtPressureBuilder? _timeAtPressure;
  TimeAtPressureBuilder get timeAtPressure =>
      _$this._timeAtPressure ??= TimeAtPressureBuilder();
  set timeAtPressure(TimeAtPressureBuilder? timeAtPressure) =>
      _$this._timeAtPressure = timeAtPressure;

  num? _timeInApneaSeconds;
  num? get timeInApneaSeconds => _$this._timeInApneaSeconds;
  set timeInApneaSeconds(num? timeInApneaSeconds) =>
      _$this._timeInApneaSeconds = timeInApneaSeconds;

  num? _totalTherapyHours;
  num? get totalTherapyHours => _$this._totalTherapyHours;
  set totalTherapyHours(num? totalTherapyHours) =>
      _$this._totalTherapyHours = totalTherapyHours;

  int? _unclassifiedApneas;
  int? get unclassifiedApneas => _$this._unclassifiedApneas;
  set unclassifiedApneas(int? unclassifiedApneas) =>
      _$this._unclassifiedApneas = unclassifiedApneas;

  DayDetailBuilder() {
    DayDetail._defaults(this);
  }

  DayDetailBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _ahi = $v.ahi;
      _ahiComputed = $v.ahiComputed;
      _avgLeak = $v.avgLeak;
      _avgPressure = $v.avgPressure;
      _avgSpo2 = $v.avgSpo2;
      _cai = $v.cai;
      _caiComputed = $v.caiComputed;
      _centralApneas = $v.centralApneas;
      _channelStats = $v.channelStats?.toBuilder();
      _date = $v.date;
      _deviceId = $v.deviceId;
      _epap95th = $v.epap95th;
      _epap995th = $v.epap995th;
      _epapMax = $v.epapMax;
      _epapMean = $v.epapMean;
      _epapMedian = $v.epapMedian;
      _epapMin = $v.epapMin;
      _feeling = $v.feeling;
      _hasBookmarks = $v.hasBookmarks;
      _hasNotes = $v.hasNotes;
      _healthSleep = $v.healthSleep?.toBuilder();
      _hi = $v.hi;
      _hiComputed = $v.hiComputed;
      _hypopneas = $v.hypopneas;
      _indexSource = $v.indexSource;
      _journal = $v.journal?.toBuilder();
      _leak95th = $v.leak95th;
      _leak995th = $v.leak995th;
      _leakMax = $v.leakMax;
      _leakMean = $v.leakMean;
      _leakMin = $v.leakMin;
      _leakRedline = $v.leakRedline?.toBuilder();
      _maskOnSpans = $v.maskOnSpans?.toBuilder();
      _oai = $v.oai;
      _oaiComputed = $v.oaiComputed;
      _obstructiveApneas = $v.obstructiveApneas;
      _pressure95th = $v.pressure95th;
      _pressure995th = $v.pressure995th;
      _pressureMax = $v.pressureMax;
      _pressureMedian = $v.pressureMedian;
      _pressureMin = $v.pressureMin;
      _reras = $v.reras;
      _runningAhi = $v.runningAhi?.toBuilder();
      _sessionCount = $v.sessionCount;
      _sessionIds = $v.sessionIds?.toBuilder();
      _spo2Max = $v.spo2Max;
      _spo2Min = $v.spo2Min;
      _timeAtPressure = $v.timeAtPressure?.toBuilder();
      _timeInApneaSeconds = $v.timeInApneaSeconds;
      _totalTherapyHours = $v.totalTherapyHours;
      _unclassifiedApneas = $v.unclassifiedApneas;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(DayDetail other) {
    _$v = other as _$DayDetail;
  }

  @override
  void update(void Function(DayDetailBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  DayDetail build() => _build();

  _$DayDetail _build() {
    _$DayDetail _$result;
    try {
      _$result = _$v ??
          _$DayDetail._(
            ahi: ahi,
            ahiComputed: ahiComputed,
            avgLeak: avgLeak,
            avgPressure: avgPressure,
            avgSpo2: avgSpo2,
            cai: cai,
            caiComputed: caiComputed,
            centralApneas: centralApneas,
            channelStats: _channelStats?.build(),
            date: BuiltValueNullFieldError.checkNotNull(
                date, r'DayDetail', 'date'),
            deviceId: BuiltValueNullFieldError.checkNotNull(
                deviceId, r'DayDetail', 'deviceId'),
            epap95th: epap95th,
            epap995th: epap995th,
            epapMax: epapMax,
            epapMean: epapMean,
            epapMedian: epapMedian,
            epapMin: epapMin,
            feeling: feeling,
            hasBookmarks: hasBookmarks,
            hasNotes: hasNotes,
            healthSleep: _healthSleep?.build(),
            hi: hi,
            hiComputed: hiComputed,
            hypopneas: hypopneas,
            indexSource: indexSource,
            journal: _journal?.build(),
            leak95th: leak95th,
            leak995th: leak995th,
            leakMax: leakMax,
            leakMean: leakMean,
            leakMin: leakMin,
            leakRedline: _leakRedline?.build(),
            maskOnSpans: _maskOnSpans?.build(),
            oai: oai,
            oaiComputed: oaiComputed,
            obstructiveApneas: obstructiveApneas,
            pressure95th: pressure95th,
            pressure995th: pressure995th,
            pressureMax: pressureMax,
            pressureMedian: pressureMedian,
            pressureMin: pressureMin,
            reras: reras,
            runningAhi: _runningAhi?.build(),
            sessionCount: BuiltValueNullFieldError.checkNotNull(
                sessionCount, r'DayDetail', 'sessionCount'),
            sessionIds: _sessionIds?.build(),
            spo2Max: spo2Max,
            spo2Min: spo2Min,
            timeAtPressure: _timeAtPressure?.build(),
            timeInApneaSeconds: timeInApneaSeconds,
            totalTherapyHours: totalTherapyHours,
            unclassifiedApneas: unclassifiedApneas,
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'channelStats';
        _channelStats?.build();

        _$failedField = 'healthSleep';
        _healthSleep?.build();

        _$failedField = 'journal';
        _journal?.build();

        _$failedField = 'leakRedline';
        _leakRedline?.build();
        _$failedField = 'maskOnSpans';
        _maskOnSpans?.build();

        _$failedField = 'runningAhi';
        _runningAhi?.build();

        _$failedField = 'sessionIds';
        _sessionIds?.build();

        _$failedField = 'timeAtPressure';
        _timeAtPressure?.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'DayDetail', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
