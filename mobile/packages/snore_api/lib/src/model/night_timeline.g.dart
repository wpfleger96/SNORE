// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'night_timeline.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$NightTimeline extends NightTimeline {
  @override
  final BuiltList<String> channels;
  @override
  final LaneCompleteness completeness;
  @override
  final Date date;
  @override
  final int? deviceId;
  @override
  final num durationSeconds;
  @override
  final int excludedSessionCount;
  @override
  final BuiltList<EventLane> lanes;
  @override
  final BuiltList<NightSpan>? maskOnSpans;
  @override
  final DateTime? nightStart;
  @override
  final BuiltList<int> otherDeviceIds;
  @override
  final BuiltList<NightOverlap> overlaps;
  @override
  final BuiltList<NightSession> sessions;

  factory _$NightTimeline([void Function(NightTimelineBuilder)? updates]) =>
      (NightTimelineBuilder()..update(updates))._build();

  _$NightTimeline._(
      {required this.channels,
      required this.completeness,
      required this.date,
      this.deviceId,
      required this.durationSeconds,
      required this.excludedSessionCount,
      required this.lanes,
      this.maskOnSpans,
      this.nightStart,
      required this.otherDeviceIds,
      required this.overlaps,
      required this.sessions})
      : super._();
  @override
  NightTimeline rebuild(void Function(NightTimelineBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  NightTimelineBuilder toBuilder() => NightTimelineBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is NightTimeline &&
        channels == other.channels &&
        completeness == other.completeness &&
        date == other.date &&
        deviceId == other.deviceId &&
        durationSeconds == other.durationSeconds &&
        excludedSessionCount == other.excludedSessionCount &&
        lanes == other.lanes &&
        maskOnSpans == other.maskOnSpans &&
        nightStart == other.nightStart &&
        otherDeviceIds == other.otherDeviceIds &&
        overlaps == other.overlaps &&
        sessions == other.sessions;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, channels.hashCode);
    _$hash = $jc(_$hash, completeness.hashCode);
    _$hash = $jc(_$hash, date.hashCode);
    _$hash = $jc(_$hash, deviceId.hashCode);
    _$hash = $jc(_$hash, durationSeconds.hashCode);
    _$hash = $jc(_$hash, excludedSessionCount.hashCode);
    _$hash = $jc(_$hash, lanes.hashCode);
    _$hash = $jc(_$hash, maskOnSpans.hashCode);
    _$hash = $jc(_$hash, nightStart.hashCode);
    _$hash = $jc(_$hash, otherDeviceIds.hashCode);
    _$hash = $jc(_$hash, overlaps.hashCode);
    _$hash = $jc(_$hash, sessions.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'NightTimeline')
          ..add('channels', channels)
          ..add('completeness', completeness)
          ..add('date', date)
          ..add('deviceId', deviceId)
          ..add('durationSeconds', durationSeconds)
          ..add('excludedSessionCount', excludedSessionCount)
          ..add('lanes', lanes)
          ..add('maskOnSpans', maskOnSpans)
          ..add('nightStart', nightStart)
          ..add('otherDeviceIds', otherDeviceIds)
          ..add('overlaps', overlaps)
          ..add('sessions', sessions))
        .toString();
  }
}

class NightTimelineBuilder
    implements Builder<NightTimeline, NightTimelineBuilder> {
  _$NightTimeline? _$v;

  ListBuilder<String>? _channels;
  ListBuilder<String> get channels =>
      _$this._channels ??= ListBuilder<String>();
  set channels(ListBuilder<String>? channels) => _$this._channels = channels;

  LaneCompletenessBuilder? _completeness;
  LaneCompletenessBuilder get completeness =>
      _$this._completeness ??= LaneCompletenessBuilder();
  set completeness(LaneCompletenessBuilder? completeness) =>
      _$this._completeness = completeness;

  Date? _date;
  Date? get date => _$this._date;
  set date(Date? date) => _$this._date = date;

  int? _deviceId;
  int? get deviceId => _$this._deviceId;
  set deviceId(int? deviceId) => _$this._deviceId = deviceId;

  num? _durationSeconds;
  num? get durationSeconds => _$this._durationSeconds;
  set durationSeconds(num? durationSeconds) =>
      _$this._durationSeconds = durationSeconds;

  int? _excludedSessionCount;
  int? get excludedSessionCount => _$this._excludedSessionCount;
  set excludedSessionCount(int? excludedSessionCount) =>
      _$this._excludedSessionCount = excludedSessionCount;

  ListBuilder<EventLane>? _lanes;
  ListBuilder<EventLane> get lanes =>
      _$this._lanes ??= ListBuilder<EventLane>();
  set lanes(ListBuilder<EventLane>? lanes) => _$this._lanes = lanes;

  ListBuilder<NightSpan>? _maskOnSpans;
  ListBuilder<NightSpan> get maskOnSpans =>
      _$this._maskOnSpans ??= ListBuilder<NightSpan>();
  set maskOnSpans(ListBuilder<NightSpan>? maskOnSpans) =>
      _$this._maskOnSpans = maskOnSpans;

  DateTime? _nightStart;
  DateTime? get nightStart => _$this._nightStart;
  set nightStart(DateTime? nightStart) => _$this._nightStart = nightStart;

  ListBuilder<int>? _otherDeviceIds;
  ListBuilder<int> get otherDeviceIds =>
      _$this._otherDeviceIds ??= ListBuilder<int>();
  set otherDeviceIds(ListBuilder<int>? otherDeviceIds) =>
      _$this._otherDeviceIds = otherDeviceIds;

  ListBuilder<NightOverlap>? _overlaps;
  ListBuilder<NightOverlap> get overlaps =>
      _$this._overlaps ??= ListBuilder<NightOverlap>();
  set overlaps(ListBuilder<NightOverlap>? overlaps) =>
      _$this._overlaps = overlaps;

  ListBuilder<NightSession>? _sessions;
  ListBuilder<NightSession> get sessions =>
      _$this._sessions ??= ListBuilder<NightSession>();
  set sessions(ListBuilder<NightSession>? sessions) =>
      _$this._sessions = sessions;

  NightTimelineBuilder() {
    NightTimeline._defaults(this);
  }

  NightTimelineBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _channels = $v.channels.toBuilder();
      _completeness = $v.completeness.toBuilder();
      _date = $v.date;
      _deviceId = $v.deviceId;
      _durationSeconds = $v.durationSeconds;
      _excludedSessionCount = $v.excludedSessionCount;
      _lanes = $v.lanes.toBuilder();
      _maskOnSpans = $v.maskOnSpans?.toBuilder();
      _nightStart = $v.nightStart;
      _otherDeviceIds = $v.otherDeviceIds.toBuilder();
      _overlaps = $v.overlaps.toBuilder();
      _sessions = $v.sessions.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(NightTimeline other) {
    _$v = other as _$NightTimeline;
  }

  @override
  void update(void Function(NightTimelineBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  NightTimeline build() => _build();

  _$NightTimeline _build() {
    _$NightTimeline _$result;
    try {
      _$result = _$v ??
          _$NightTimeline._(
            channels: channels.build(),
            completeness: completeness.build(),
            date: BuiltValueNullFieldError.checkNotNull(
                date, r'NightTimeline', 'date'),
            deviceId: deviceId,
            durationSeconds: BuiltValueNullFieldError.checkNotNull(
                durationSeconds, r'NightTimeline', 'durationSeconds'),
            excludedSessionCount: BuiltValueNullFieldError.checkNotNull(
                excludedSessionCount, r'NightTimeline', 'excludedSessionCount'),
            lanes: lanes.build(),
            maskOnSpans: _maskOnSpans?.build(),
            nightStart: nightStart,
            otherDeviceIds: otherDeviceIds.build(),
            overlaps: overlaps.build(),
            sessions: sessions.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'channels';
        channels.build();
        _$failedField = 'completeness';
        completeness.build();

        _$failedField = 'lanes';
        lanes.build();
        _$failedField = 'maskOnSpans';
        _maskOnSpans?.build();

        _$failedField = 'otherDeviceIds';
        otherDeviceIds.build();
        _$failedField = 'overlaps';
        overlaps.build();
        _$failedField = 'sessions';
        sessions.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'NightTimeline', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
