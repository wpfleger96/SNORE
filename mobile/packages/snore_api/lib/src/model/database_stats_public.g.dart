// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'database_stats_public.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$DatabaseStatsPublic extends DatabaseStatsPublic {
  @override
  final int analysisCount;
  @override
  final num analysisCoveragePct;
  @override
  final int analyzableSessionCount;
  @override
  final int dayCount;
  @override
  final int deviceCount;
  @override
  final int eventCount;
  @override
  final num eventCoveragePct;
  @override
  final DateTime? firstSession;
  @override
  final DateTime? lastSession;
  @override
  final int patternCount;
  @override
  final int profileCount;
  @override
  final int sessionCount;
  @override
  final int sessionsWithAnalysis;
  @override
  final int sessionsWithEvents;
  @override
  final int sessionsWithWaveforms;
  @override
  final num sizeMb;
  @override
  final int waveformCount;
  @override
  final num waveformCoveragePct;

  factory _$DatabaseStatsPublic(
          [void Function(DatabaseStatsPublicBuilder)? updates]) =>
      (DatabaseStatsPublicBuilder()..update(updates))._build();

  _$DatabaseStatsPublic._(
      {required this.analysisCount,
      required this.analysisCoveragePct,
      required this.analyzableSessionCount,
      required this.dayCount,
      required this.deviceCount,
      required this.eventCount,
      required this.eventCoveragePct,
      this.firstSession,
      this.lastSession,
      required this.patternCount,
      required this.profileCount,
      required this.sessionCount,
      required this.sessionsWithAnalysis,
      required this.sessionsWithEvents,
      required this.sessionsWithWaveforms,
      required this.sizeMb,
      required this.waveformCount,
      required this.waveformCoveragePct})
      : super._();
  @override
  DatabaseStatsPublic rebuild(
          void Function(DatabaseStatsPublicBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  DatabaseStatsPublicBuilder toBuilder() =>
      DatabaseStatsPublicBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is DatabaseStatsPublic &&
        analysisCount == other.analysisCount &&
        analysisCoveragePct == other.analysisCoveragePct &&
        analyzableSessionCount == other.analyzableSessionCount &&
        dayCount == other.dayCount &&
        deviceCount == other.deviceCount &&
        eventCount == other.eventCount &&
        eventCoveragePct == other.eventCoveragePct &&
        firstSession == other.firstSession &&
        lastSession == other.lastSession &&
        patternCount == other.patternCount &&
        profileCount == other.profileCount &&
        sessionCount == other.sessionCount &&
        sessionsWithAnalysis == other.sessionsWithAnalysis &&
        sessionsWithEvents == other.sessionsWithEvents &&
        sessionsWithWaveforms == other.sessionsWithWaveforms &&
        sizeMb == other.sizeMb &&
        waveformCount == other.waveformCount &&
        waveformCoveragePct == other.waveformCoveragePct;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, analysisCount.hashCode);
    _$hash = $jc(_$hash, analysisCoveragePct.hashCode);
    _$hash = $jc(_$hash, analyzableSessionCount.hashCode);
    _$hash = $jc(_$hash, dayCount.hashCode);
    _$hash = $jc(_$hash, deviceCount.hashCode);
    _$hash = $jc(_$hash, eventCount.hashCode);
    _$hash = $jc(_$hash, eventCoveragePct.hashCode);
    _$hash = $jc(_$hash, firstSession.hashCode);
    _$hash = $jc(_$hash, lastSession.hashCode);
    _$hash = $jc(_$hash, patternCount.hashCode);
    _$hash = $jc(_$hash, profileCount.hashCode);
    _$hash = $jc(_$hash, sessionCount.hashCode);
    _$hash = $jc(_$hash, sessionsWithAnalysis.hashCode);
    _$hash = $jc(_$hash, sessionsWithEvents.hashCode);
    _$hash = $jc(_$hash, sessionsWithWaveforms.hashCode);
    _$hash = $jc(_$hash, sizeMb.hashCode);
    _$hash = $jc(_$hash, waveformCount.hashCode);
    _$hash = $jc(_$hash, waveformCoveragePct.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'DatabaseStatsPublic')
          ..add('analysisCount', analysisCount)
          ..add('analysisCoveragePct', analysisCoveragePct)
          ..add('analyzableSessionCount', analyzableSessionCount)
          ..add('dayCount', dayCount)
          ..add('deviceCount', deviceCount)
          ..add('eventCount', eventCount)
          ..add('eventCoveragePct', eventCoveragePct)
          ..add('firstSession', firstSession)
          ..add('lastSession', lastSession)
          ..add('patternCount', patternCount)
          ..add('profileCount', profileCount)
          ..add('sessionCount', sessionCount)
          ..add('sessionsWithAnalysis', sessionsWithAnalysis)
          ..add('sessionsWithEvents', sessionsWithEvents)
          ..add('sessionsWithWaveforms', sessionsWithWaveforms)
          ..add('sizeMb', sizeMb)
          ..add('waveformCount', waveformCount)
          ..add('waveformCoveragePct', waveformCoveragePct))
        .toString();
  }
}

class DatabaseStatsPublicBuilder
    implements Builder<DatabaseStatsPublic, DatabaseStatsPublicBuilder> {
  _$DatabaseStatsPublic? _$v;

  int? _analysisCount;
  int? get analysisCount => _$this._analysisCount;
  set analysisCount(int? analysisCount) =>
      _$this._analysisCount = analysisCount;

  num? _analysisCoveragePct;
  num? get analysisCoveragePct => _$this._analysisCoveragePct;
  set analysisCoveragePct(num? analysisCoveragePct) =>
      _$this._analysisCoveragePct = analysisCoveragePct;

  int? _analyzableSessionCount;
  int? get analyzableSessionCount => _$this._analyzableSessionCount;
  set analyzableSessionCount(int? analyzableSessionCount) =>
      _$this._analyzableSessionCount = analyzableSessionCount;

  int? _dayCount;
  int? get dayCount => _$this._dayCount;
  set dayCount(int? dayCount) => _$this._dayCount = dayCount;

  int? _deviceCount;
  int? get deviceCount => _$this._deviceCount;
  set deviceCount(int? deviceCount) => _$this._deviceCount = deviceCount;

  int? _eventCount;
  int? get eventCount => _$this._eventCount;
  set eventCount(int? eventCount) => _$this._eventCount = eventCount;

  num? _eventCoveragePct;
  num? get eventCoveragePct => _$this._eventCoveragePct;
  set eventCoveragePct(num? eventCoveragePct) =>
      _$this._eventCoveragePct = eventCoveragePct;

  DateTime? _firstSession;
  DateTime? get firstSession => _$this._firstSession;
  set firstSession(DateTime? firstSession) =>
      _$this._firstSession = firstSession;

  DateTime? _lastSession;
  DateTime? get lastSession => _$this._lastSession;
  set lastSession(DateTime? lastSession) => _$this._lastSession = lastSession;

  int? _patternCount;
  int? get patternCount => _$this._patternCount;
  set patternCount(int? patternCount) => _$this._patternCount = patternCount;

  int? _profileCount;
  int? get profileCount => _$this._profileCount;
  set profileCount(int? profileCount) => _$this._profileCount = profileCount;

  int? _sessionCount;
  int? get sessionCount => _$this._sessionCount;
  set sessionCount(int? sessionCount) => _$this._sessionCount = sessionCount;

  int? _sessionsWithAnalysis;
  int? get sessionsWithAnalysis => _$this._sessionsWithAnalysis;
  set sessionsWithAnalysis(int? sessionsWithAnalysis) =>
      _$this._sessionsWithAnalysis = sessionsWithAnalysis;

  int? _sessionsWithEvents;
  int? get sessionsWithEvents => _$this._sessionsWithEvents;
  set sessionsWithEvents(int? sessionsWithEvents) =>
      _$this._sessionsWithEvents = sessionsWithEvents;

  int? _sessionsWithWaveforms;
  int? get sessionsWithWaveforms => _$this._sessionsWithWaveforms;
  set sessionsWithWaveforms(int? sessionsWithWaveforms) =>
      _$this._sessionsWithWaveforms = sessionsWithWaveforms;

  num? _sizeMb;
  num? get sizeMb => _$this._sizeMb;
  set sizeMb(num? sizeMb) => _$this._sizeMb = sizeMb;

  int? _waveformCount;
  int? get waveformCount => _$this._waveformCount;
  set waveformCount(int? waveformCount) =>
      _$this._waveformCount = waveformCount;

  num? _waveformCoveragePct;
  num? get waveformCoveragePct => _$this._waveformCoveragePct;
  set waveformCoveragePct(num? waveformCoveragePct) =>
      _$this._waveformCoveragePct = waveformCoveragePct;

  DatabaseStatsPublicBuilder() {
    DatabaseStatsPublic._defaults(this);
  }

  DatabaseStatsPublicBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _analysisCount = $v.analysisCount;
      _analysisCoveragePct = $v.analysisCoveragePct;
      _analyzableSessionCount = $v.analyzableSessionCount;
      _dayCount = $v.dayCount;
      _deviceCount = $v.deviceCount;
      _eventCount = $v.eventCount;
      _eventCoveragePct = $v.eventCoveragePct;
      _firstSession = $v.firstSession;
      _lastSession = $v.lastSession;
      _patternCount = $v.patternCount;
      _profileCount = $v.profileCount;
      _sessionCount = $v.sessionCount;
      _sessionsWithAnalysis = $v.sessionsWithAnalysis;
      _sessionsWithEvents = $v.sessionsWithEvents;
      _sessionsWithWaveforms = $v.sessionsWithWaveforms;
      _sizeMb = $v.sizeMb;
      _waveformCount = $v.waveformCount;
      _waveformCoveragePct = $v.waveformCoveragePct;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(DatabaseStatsPublic other) {
    _$v = other as _$DatabaseStatsPublic;
  }

  @override
  void update(void Function(DatabaseStatsPublicBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  DatabaseStatsPublic build() => _build();

  _$DatabaseStatsPublic _build() {
    final _$result = _$v ??
        _$DatabaseStatsPublic._(
          analysisCount: BuiltValueNullFieldError.checkNotNull(
              analysisCount, r'DatabaseStatsPublic', 'analysisCount'),
          analysisCoveragePct: BuiltValueNullFieldError.checkNotNull(
              analysisCoveragePct,
              r'DatabaseStatsPublic',
              'analysisCoveragePct'),
          analyzableSessionCount: BuiltValueNullFieldError.checkNotNull(
              analyzableSessionCount,
              r'DatabaseStatsPublic',
              'analyzableSessionCount'),
          dayCount: BuiltValueNullFieldError.checkNotNull(
              dayCount, r'DatabaseStatsPublic', 'dayCount'),
          deviceCount: BuiltValueNullFieldError.checkNotNull(
              deviceCount, r'DatabaseStatsPublic', 'deviceCount'),
          eventCount: BuiltValueNullFieldError.checkNotNull(
              eventCount, r'DatabaseStatsPublic', 'eventCount'),
          eventCoveragePct: BuiltValueNullFieldError.checkNotNull(
              eventCoveragePct, r'DatabaseStatsPublic', 'eventCoveragePct'),
          firstSession: firstSession,
          lastSession: lastSession,
          patternCount: BuiltValueNullFieldError.checkNotNull(
              patternCount, r'DatabaseStatsPublic', 'patternCount'),
          profileCount: BuiltValueNullFieldError.checkNotNull(
              profileCount, r'DatabaseStatsPublic', 'profileCount'),
          sessionCount: BuiltValueNullFieldError.checkNotNull(
              sessionCount, r'DatabaseStatsPublic', 'sessionCount'),
          sessionsWithAnalysis: BuiltValueNullFieldError.checkNotNull(
              sessionsWithAnalysis,
              r'DatabaseStatsPublic',
              'sessionsWithAnalysis'),
          sessionsWithEvents: BuiltValueNullFieldError.checkNotNull(
              sessionsWithEvents, r'DatabaseStatsPublic', 'sessionsWithEvents'),
          sessionsWithWaveforms: BuiltValueNullFieldError.checkNotNull(
              sessionsWithWaveforms,
              r'DatabaseStatsPublic',
              'sessionsWithWaveforms'),
          sizeMb: BuiltValueNullFieldError.checkNotNull(
              sizeMb, r'DatabaseStatsPublic', 'sizeMb'),
          waveformCount: BuiltValueNullFieldError.checkNotNull(
              waveformCount, r'DatabaseStatsPublic', 'waveformCount'),
          waveformCoveragePct: BuiltValueNullFieldError.checkNotNull(
              waveformCoveragePct,
              r'DatabaseStatsPublic',
              'waveformCoveragePct'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
