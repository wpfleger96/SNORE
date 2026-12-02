// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'session_detail.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$SessionDetail extends SessionDetail {
  @override
  final MaskLogEntryResponse? activeMask;
  @override
  final DeviceChannelStats? channelStats;
  @override
  final BuiltList<String>? dataQualityNotes;
  @override
  final int deviceId;
  @override
  final String? deviceManufacturer;
  @override
  final String? deviceModel;
  @override
  final String? deviceSerial;
  @override
  final String deviceSessionId;
  @override
  final num durationHours;
  @override
  final num durationSeconds;
  @override
  final bool enabled;
  @override
  final DateTime endTime;
  @override
  final num? epap995th;
  @override
  final int eventCount;
  @override
  final bool hasEventData;
  @override
  final bool hasStatistics;
  @override
  final int id;
  @override
  final String? importSource;
  @override
  final num? leak995th;
  @override
  final LeakRedlineStats? leakRedline;
  @override
  final BuiltList<MaskOnSpan>? maskOnSpans;
  @override
  final String? parserVersion;
  @override
  final num? pressure995th;
  @override
  final BuiltList<RunningAhiSegment>? runningAhi;
  @override
  final BuiltList<SessionSetting>? settings;
  @override
  final DateTime startTime;
  @override
  final SessionStatistics? statistics;
  @override
  final Date therapyDay;
  @override
  final String? therapyMode;
  @override
  final TimeAtPressure? timeAtPressure;
  @override
  final num timeInApneaSeconds;
  @override
  final int waveformCount;
  @override
  final BuiltList<String> waveformTypes;

  factory _$SessionDetail([void Function(SessionDetailBuilder)? updates]) =>
      (SessionDetailBuilder()..update(updates))._build();

  _$SessionDetail._(
      {this.activeMask,
      this.channelStats,
      this.dataQualityNotes,
      required this.deviceId,
      this.deviceManufacturer,
      this.deviceModel,
      this.deviceSerial,
      required this.deviceSessionId,
      required this.durationHours,
      required this.durationSeconds,
      required this.enabled,
      required this.endTime,
      this.epap995th,
      required this.eventCount,
      required this.hasEventData,
      required this.hasStatistics,
      required this.id,
      this.importSource,
      this.leak995th,
      this.leakRedline,
      this.maskOnSpans,
      this.parserVersion,
      this.pressure995th,
      this.runningAhi,
      this.settings,
      required this.startTime,
      this.statistics,
      required this.therapyDay,
      this.therapyMode,
      this.timeAtPressure,
      required this.timeInApneaSeconds,
      required this.waveformCount,
      required this.waveformTypes})
      : super._();
  @override
  SessionDetail rebuild(void Function(SessionDetailBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  SessionDetailBuilder toBuilder() => SessionDetailBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is SessionDetail &&
        activeMask == other.activeMask &&
        channelStats == other.channelStats &&
        dataQualityNotes == other.dataQualityNotes &&
        deviceId == other.deviceId &&
        deviceManufacturer == other.deviceManufacturer &&
        deviceModel == other.deviceModel &&
        deviceSerial == other.deviceSerial &&
        deviceSessionId == other.deviceSessionId &&
        durationHours == other.durationHours &&
        durationSeconds == other.durationSeconds &&
        enabled == other.enabled &&
        endTime == other.endTime &&
        epap995th == other.epap995th &&
        eventCount == other.eventCount &&
        hasEventData == other.hasEventData &&
        hasStatistics == other.hasStatistics &&
        id == other.id &&
        importSource == other.importSource &&
        leak995th == other.leak995th &&
        leakRedline == other.leakRedline &&
        maskOnSpans == other.maskOnSpans &&
        parserVersion == other.parserVersion &&
        pressure995th == other.pressure995th &&
        runningAhi == other.runningAhi &&
        settings == other.settings &&
        startTime == other.startTime &&
        statistics == other.statistics &&
        therapyDay == other.therapyDay &&
        therapyMode == other.therapyMode &&
        timeAtPressure == other.timeAtPressure &&
        timeInApneaSeconds == other.timeInApneaSeconds &&
        waveformCount == other.waveformCount &&
        waveformTypes == other.waveformTypes;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, activeMask.hashCode);
    _$hash = $jc(_$hash, channelStats.hashCode);
    _$hash = $jc(_$hash, dataQualityNotes.hashCode);
    _$hash = $jc(_$hash, deviceId.hashCode);
    _$hash = $jc(_$hash, deviceManufacturer.hashCode);
    _$hash = $jc(_$hash, deviceModel.hashCode);
    _$hash = $jc(_$hash, deviceSerial.hashCode);
    _$hash = $jc(_$hash, deviceSessionId.hashCode);
    _$hash = $jc(_$hash, durationHours.hashCode);
    _$hash = $jc(_$hash, durationSeconds.hashCode);
    _$hash = $jc(_$hash, enabled.hashCode);
    _$hash = $jc(_$hash, endTime.hashCode);
    _$hash = $jc(_$hash, epap995th.hashCode);
    _$hash = $jc(_$hash, eventCount.hashCode);
    _$hash = $jc(_$hash, hasEventData.hashCode);
    _$hash = $jc(_$hash, hasStatistics.hashCode);
    _$hash = $jc(_$hash, id.hashCode);
    _$hash = $jc(_$hash, importSource.hashCode);
    _$hash = $jc(_$hash, leak995th.hashCode);
    _$hash = $jc(_$hash, leakRedline.hashCode);
    _$hash = $jc(_$hash, maskOnSpans.hashCode);
    _$hash = $jc(_$hash, parserVersion.hashCode);
    _$hash = $jc(_$hash, pressure995th.hashCode);
    _$hash = $jc(_$hash, runningAhi.hashCode);
    _$hash = $jc(_$hash, settings.hashCode);
    _$hash = $jc(_$hash, startTime.hashCode);
    _$hash = $jc(_$hash, statistics.hashCode);
    _$hash = $jc(_$hash, therapyDay.hashCode);
    _$hash = $jc(_$hash, therapyMode.hashCode);
    _$hash = $jc(_$hash, timeAtPressure.hashCode);
    _$hash = $jc(_$hash, timeInApneaSeconds.hashCode);
    _$hash = $jc(_$hash, waveformCount.hashCode);
    _$hash = $jc(_$hash, waveformTypes.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'SessionDetail')
          ..add('activeMask', activeMask)
          ..add('channelStats', channelStats)
          ..add('dataQualityNotes', dataQualityNotes)
          ..add('deviceId', deviceId)
          ..add('deviceManufacturer', deviceManufacturer)
          ..add('deviceModel', deviceModel)
          ..add('deviceSerial', deviceSerial)
          ..add('deviceSessionId', deviceSessionId)
          ..add('durationHours', durationHours)
          ..add('durationSeconds', durationSeconds)
          ..add('enabled', enabled)
          ..add('endTime', endTime)
          ..add('epap995th', epap995th)
          ..add('eventCount', eventCount)
          ..add('hasEventData', hasEventData)
          ..add('hasStatistics', hasStatistics)
          ..add('id', id)
          ..add('importSource', importSource)
          ..add('leak995th', leak995th)
          ..add('leakRedline', leakRedline)
          ..add('maskOnSpans', maskOnSpans)
          ..add('parserVersion', parserVersion)
          ..add('pressure995th', pressure995th)
          ..add('runningAhi', runningAhi)
          ..add('settings', settings)
          ..add('startTime', startTime)
          ..add('statistics', statistics)
          ..add('therapyDay', therapyDay)
          ..add('therapyMode', therapyMode)
          ..add('timeAtPressure', timeAtPressure)
          ..add('timeInApneaSeconds', timeInApneaSeconds)
          ..add('waveformCount', waveformCount)
          ..add('waveformTypes', waveformTypes))
        .toString();
  }
}

class SessionDetailBuilder
    implements Builder<SessionDetail, SessionDetailBuilder> {
  _$SessionDetail? _$v;

  MaskLogEntryResponseBuilder? _activeMask;
  MaskLogEntryResponseBuilder get activeMask =>
      _$this._activeMask ??= MaskLogEntryResponseBuilder();
  set activeMask(MaskLogEntryResponseBuilder? activeMask) =>
      _$this._activeMask = activeMask;

  DeviceChannelStatsBuilder? _channelStats;
  DeviceChannelStatsBuilder get channelStats =>
      _$this._channelStats ??= DeviceChannelStatsBuilder();
  set channelStats(DeviceChannelStatsBuilder? channelStats) =>
      _$this._channelStats = channelStats;

  ListBuilder<String>? _dataQualityNotes;
  ListBuilder<String> get dataQualityNotes =>
      _$this._dataQualityNotes ??= ListBuilder<String>();
  set dataQualityNotes(ListBuilder<String>? dataQualityNotes) =>
      _$this._dataQualityNotes = dataQualityNotes;

  int? _deviceId;
  int? get deviceId => _$this._deviceId;
  set deviceId(int? deviceId) => _$this._deviceId = deviceId;

  String? _deviceManufacturer;
  String? get deviceManufacturer => _$this._deviceManufacturer;
  set deviceManufacturer(String? deviceManufacturer) =>
      _$this._deviceManufacturer = deviceManufacturer;

  String? _deviceModel;
  String? get deviceModel => _$this._deviceModel;
  set deviceModel(String? deviceModel) => _$this._deviceModel = deviceModel;

  String? _deviceSerial;
  String? get deviceSerial => _$this._deviceSerial;
  set deviceSerial(String? deviceSerial) => _$this._deviceSerial = deviceSerial;

  String? _deviceSessionId;
  String? get deviceSessionId => _$this._deviceSessionId;
  set deviceSessionId(String? deviceSessionId) =>
      _$this._deviceSessionId = deviceSessionId;

  num? _durationHours;
  num? get durationHours => _$this._durationHours;
  set durationHours(num? durationHours) =>
      _$this._durationHours = durationHours;

  num? _durationSeconds;
  num? get durationSeconds => _$this._durationSeconds;
  set durationSeconds(num? durationSeconds) =>
      _$this._durationSeconds = durationSeconds;

  bool? _enabled;
  bool? get enabled => _$this._enabled;
  set enabled(bool? enabled) => _$this._enabled = enabled;

  DateTime? _endTime;
  DateTime? get endTime => _$this._endTime;
  set endTime(DateTime? endTime) => _$this._endTime = endTime;

  num? _epap995th;
  num? get epap995th => _$this._epap995th;
  set epap995th(num? epap995th) => _$this._epap995th = epap995th;

  int? _eventCount;
  int? get eventCount => _$this._eventCount;
  set eventCount(int? eventCount) => _$this._eventCount = eventCount;

  bool? _hasEventData;
  bool? get hasEventData => _$this._hasEventData;
  set hasEventData(bool? hasEventData) => _$this._hasEventData = hasEventData;

  bool? _hasStatistics;
  bool? get hasStatistics => _$this._hasStatistics;
  set hasStatistics(bool? hasStatistics) =>
      _$this._hasStatistics = hasStatistics;

  int? _id;
  int? get id => _$this._id;
  set id(int? id) => _$this._id = id;

  String? _importSource;
  String? get importSource => _$this._importSource;
  set importSource(String? importSource) => _$this._importSource = importSource;

  num? _leak995th;
  num? get leak995th => _$this._leak995th;
  set leak995th(num? leak995th) => _$this._leak995th = leak995th;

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

  String? _parserVersion;
  String? get parserVersion => _$this._parserVersion;
  set parserVersion(String? parserVersion) =>
      _$this._parserVersion = parserVersion;

  num? _pressure995th;
  num? get pressure995th => _$this._pressure995th;
  set pressure995th(num? pressure995th) =>
      _$this._pressure995th = pressure995th;

  ListBuilder<RunningAhiSegment>? _runningAhi;
  ListBuilder<RunningAhiSegment> get runningAhi =>
      _$this._runningAhi ??= ListBuilder<RunningAhiSegment>();
  set runningAhi(ListBuilder<RunningAhiSegment>? runningAhi) =>
      _$this._runningAhi = runningAhi;

  ListBuilder<SessionSetting>? _settings;
  ListBuilder<SessionSetting> get settings =>
      _$this._settings ??= ListBuilder<SessionSetting>();
  set settings(ListBuilder<SessionSetting>? settings) =>
      _$this._settings = settings;

  DateTime? _startTime;
  DateTime? get startTime => _$this._startTime;
  set startTime(DateTime? startTime) => _$this._startTime = startTime;

  SessionStatisticsBuilder? _statistics;
  SessionStatisticsBuilder get statistics =>
      _$this._statistics ??= SessionStatisticsBuilder();
  set statistics(SessionStatisticsBuilder? statistics) =>
      _$this._statistics = statistics;

  Date? _therapyDay;
  Date? get therapyDay => _$this._therapyDay;
  set therapyDay(Date? therapyDay) => _$this._therapyDay = therapyDay;

  String? _therapyMode;
  String? get therapyMode => _$this._therapyMode;
  set therapyMode(String? therapyMode) => _$this._therapyMode = therapyMode;

  TimeAtPressureBuilder? _timeAtPressure;
  TimeAtPressureBuilder get timeAtPressure =>
      _$this._timeAtPressure ??= TimeAtPressureBuilder();
  set timeAtPressure(TimeAtPressureBuilder? timeAtPressure) =>
      _$this._timeAtPressure = timeAtPressure;

  num? _timeInApneaSeconds;
  num? get timeInApneaSeconds => _$this._timeInApneaSeconds;
  set timeInApneaSeconds(num? timeInApneaSeconds) =>
      _$this._timeInApneaSeconds = timeInApneaSeconds;

  int? _waveformCount;
  int? get waveformCount => _$this._waveformCount;
  set waveformCount(int? waveformCount) =>
      _$this._waveformCount = waveformCount;

  ListBuilder<String>? _waveformTypes;
  ListBuilder<String> get waveformTypes =>
      _$this._waveformTypes ??= ListBuilder<String>();
  set waveformTypes(ListBuilder<String>? waveformTypes) =>
      _$this._waveformTypes = waveformTypes;

  SessionDetailBuilder() {
    SessionDetail._defaults(this);
  }

  SessionDetailBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _activeMask = $v.activeMask?.toBuilder();
      _channelStats = $v.channelStats?.toBuilder();
      _dataQualityNotes = $v.dataQualityNotes?.toBuilder();
      _deviceId = $v.deviceId;
      _deviceManufacturer = $v.deviceManufacturer;
      _deviceModel = $v.deviceModel;
      _deviceSerial = $v.deviceSerial;
      _deviceSessionId = $v.deviceSessionId;
      _durationHours = $v.durationHours;
      _durationSeconds = $v.durationSeconds;
      _enabled = $v.enabled;
      _endTime = $v.endTime;
      _epap995th = $v.epap995th;
      _eventCount = $v.eventCount;
      _hasEventData = $v.hasEventData;
      _hasStatistics = $v.hasStatistics;
      _id = $v.id;
      _importSource = $v.importSource;
      _leak995th = $v.leak995th;
      _leakRedline = $v.leakRedline?.toBuilder();
      _maskOnSpans = $v.maskOnSpans?.toBuilder();
      _parserVersion = $v.parserVersion;
      _pressure995th = $v.pressure995th;
      _runningAhi = $v.runningAhi?.toBuilder();
      _settings = $v.settings?.toBuilder();
      _startTime = $v.startTime;
      _statistics = $v.statistics?.toBuilder();
      _therapyDay = $v.therapyDay;
      _therapyMode = $v.therapyMode;
      _timeAtPressure = $v.timeAtPressure?.toBuilder();
      _timeInApneaSeconds = $v.timeInApneaSeconds;
      _waveformCount = $v.waveformCount;
      _waveformTypes = $v.waveformTypes.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(SessionDetail other) {
    _$v = other as _$SessionDetail;
  }

  @override
  void update(void Function(SessionDetailBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  SessionDetail build() => _build();

  _$SessionDetail _build() {
    _$SessionDetail _$result;
    try {
      _$result = _$v ??
          _$SessionDetail._(
            activeMask: _activeMask?.build(),
            channelStats: _channelStats?.build(),
            dataQualityNotes: _dataQualityNotes?.build(),
            deviceId: BuiltValueNullFieldError.checkNotNull(
                deviceId, r'SessionDetail', 'deviceId'),
            deviceManufacturer: deviceManufacturer,
            deviceModel: deviceModel,
            deviceSerial: deviceSerial,
            deviceSessionId: BuiltValueNullFieldError.checkNotNull(
                deviceSessionId, r'SessionDetail', 'deviceSessionId'),
            durationHours: BuiltValueNullFieldError.checkNotNull(
                durationHours, r'SessionDetail', 'durationHours'),
            durationSeconds: BuiltValueNullFieldError.checkNotNull(
                durationSeconds, r'SessionDetail', 'durationSeconds'),
            enabled: BuiltValueNullFieldError.checkNotNull(
                enabled, r'SessionDetail', 'enabled'),
            endTime: BuiltValueNullFieldError.checkNotNull(
                endTime, r'SessionDetail', 'endTime'),
            epap995th: epap995th,
            eventCount: BuiltValueNullFieldError.checkNotNull(
                eventCount, r'SessionDetail', 'eventCount'),
            hasEventData: BuiltValueNullFieldError.checkNotNull(
                hasEventData, r'SessionDetail', 'hasEventData'),
            hasStatistics: BuiltValueNullFieldError.checkNotNull(
                hasStatistics, r'SessionDetail', 'hasStatistics'),
            id: BuiltValueNullFieldError.checkNotNull(
                id, r'SessionDetail', 'id'),
            importSource: importSource,
            leak995th: leak995th,
            leakRedline: _leakRedline?.build(),
            maskOnSpans: _maskOnSpans?.build(),
            parserVersion: parserVersion,
            pressure995th: pressure995th,
            runningAhi: _runningAhi?.build(),
            settings: _settings?.build(),
            startTime: BuiltValueNullFieldError.checkNotNull(
                startTime, r'SessionDetail', 'startTime'),
            statistics: _statistics?.build(),
            therapyDay: BuiltValueNullFieldError.checkNotNull(
                therapyDay, r'SessionDetail', 'therapyDay'),
            therapyMode: therapyMode,
            timeAtPressure: _timeAtPressure?.build(),
            timeInApneaSeconds: BuiltValueNullFieldError.checkNotNull(
                timeInApneaSeconds, r'SessionDetail', 'timeInApneaSeconds'),
            waveformCount: BuiltValueNullFieldError.checkNotNull(
                waveformCount, r'SessionDetail', 'waveformCount'),
            waveformTypes: waveformTypes.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'activeMask';
        _activeMask?.build();
        _$failedField = 'channelStats';
        _channelStats?.build();
        _$failedField = 'dataQualityNotes';
        _dataQualityNotes?.build();

        _$failedField = 'leakRedline';
        _leakRedline?.build();
        _$failedField = 'maskOnSpans';
        _maskOnSpans?.build();

        _$failedField = 'runningAhi';
        _runningAhi?.build();
        _$failedField = 'settings';
        _settings?.build();

        _$failedField = 'statistics';
        _statistics?.build();

        _$failedField = 'timeAtPressure';
        _timeAtPressure?.build();

        _$failedField = 'waveformTypes';
        waveformTypes.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'SessionDetail', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
