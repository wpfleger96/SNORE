// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'night_search_result.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$NightSearchResult extends NightSearchResult {
  @override
  final num? ahi;
  @override
  final num? ahiComputed;
  @override
  final num? bmi;
  @override
  final Date date;
  @override
  final int deviceId;
  @override
  final int? feeling;
  @override
  final bool? hasBookmarks;
  @override
  final bool? hasNotes;
  @override
  final IndexSource? indexSource;
  @override
  final num? leak95th;
  @override
  final num? leakMedian;
  @override
  final int sessionCount;
  @override
  final num? totalTherapyHours;
  @override
  final num? weightKg;

  factory _$NightSearchResult(
          [void Function(NightSearchResultBuilder)? updates]) =>
      (NightSearchResultBuilder()..update(updates))._build();

  _$NightSearchResult._(
      {this.ahi,
      this.ahiComputed,
      this.bmi,
      required this.date,
      required this.deviceId,
      this.feeling,
      this.hasBookmarks,
      this.hasNotes,
      this.indexSource,
      this.leak95th,
      this.leakMedian,
      required this.sessionCount,
      this.totalTherapyHours,
      this.weightKg})
      : super._();
  @override
  NightSearchResult rebuild(void Function(NightSearchResultBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  NightSearchResultBuilder toBuilder() =>
      NightSearchResultBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is NightSearchResult &&
        ahi == other.ahi &&
        ahiComputed == other.ahiComputed &&
        bmi == other.bmi &&
        date == other.date &&
        deviceId == other.deviceId &&
        feeling == other.feeling &&
        hasBookmarks == other.hasBookmarks &&
        hasNotes == other.hasNotes &&
        indexSource == other.indexSource &&
        leak95th == other.leak95th &&
        leakMedian == other.leakMedian &&
        sessionCount == other.sessionCount &&
        totalTherapyHours == other.totalTherapyHours &&
        weightKg == other.weightKg;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, ahi.hashCode);
    _$hash = $jc(_$hash, ahiComputed.hashCode);
    _$hash = $jc(_$hash, bmi.hashCode);
    _$hash = $jc(_$hash, date.hashCode);
    _$hash = $jc(_$hash, deviceId.hashCode);
    _$hash = $jc(_$hash, feeling.hashCode);
    _$hash = $jc(_$hash, hasBookmarks.hashCode);
    _$hash = $jc(_$hash, hasNotes.hashCode);
    _$hash = $jc(_$hash, indexSource.hashCode);
    _$hash = $jc(_$hash, leak95th.hashCode);
    _$hash = $jc(_$hash, leakMedian.hashCode);
    _$hash = $jc(_$hash, sessionCount.hashCode);
    _$hash = $jc(_$hash, totalTherapyHours.hashCode);
    _$hash = $jc(_$hash, weightKg.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'NightSearchResult')
          ..add('ahi', ahi)
          ..add('ahiComputed', ahiComputed)
          ..add('bmi', bmi)
          ..add('date', date)
          ..add('deviceId', deviceId)
          ..add('feeling', feeling)
          ..add('hasBookmarks', hasBookmarks)
          ..add('hasNotes', hasNotes)
          ..add('indexSource', indexSource)
          ..add('leak95th', leak95th)
          ..add('leakMedian', leakMedian)
          ..add('sessionCount', sessionCount)
          ..add('totalTherapyHours', totalTherapyHours)
          ..add('weightKg', weightKg))
        .toString();
  }
}

class NightSearchResultBuilder
    implements Builder<NightSearchResult, NightSearchResultBuilder> {
  _$NightSearchResult? _$v;

  num? _ahi;
  num? get ahi => _$this._ahi;
  set ahi(num? ahi) => _$this._ahi = ahi;

  num? _ahiComputed;
  num? get ahiComputed => _$this._ahiComputed;
  set ahiComputed(num? ahiComputed) => _$this._ahiComputed = ahiComputed;

  num? _bmi;
  num? get bmi => _$this._bmi;
  set bmi(num? bmi) => _$this._bmi = bmi;

  Date? _date;
  Date? get date => _$this._date;
  set date(Date? date) => _$this._date = date;

  int? _deviceId;
  int? get deviceId => _$this._deviceId;
  set deviceId(int? deviceId) => _$this._deviceId = deviceId;

  int? _feeling;
  int? get feeling => _$this._feeling;
  set feeling(int? feeling) => _$this._feeling = feeling;

  bool? _hasBookmarks;
  bool? get hasBookmarks => _$this._hasBookmarks;
  set hasBookmarks(bool? hasBookmarks) => _$this._hasBookmarks = hasBookmarks;

  bool? _hasNotes;
  bool? get hasNotes => _$this._hasNotes;
  set hasNotes(bool? hasNotes) => _$this._hasNotes = hasNotes;

  IndexSource? _indexSource;
  IndexSource? get indexSource => _$this._indexSource;
  set indexSource(IndexSource? indexSource) =>
      _$this._indexSource = indexSource;

  num? _leak95th;
  num? get leak95th => _$this._leak95th;
  set leak95th(num? leak95th) => _$this._leak95th = leak95th;

  num? _leakMedian;
  num? get leakMedian => _$this._leakMedian;
  set leakMedian(num? leakMedian) => _$this._leakMedian = leakMedian;

  int? _sessionCount;
  int? get sessionCount => _$this._sessionCount;
  set sessionCount(int? sessionCount) => _$this._sessionCount = sessionCount;

  num? _totalTherapyHours;
  num? get totalTherapyHours => _$this._totalTherapyHours;
  set totalTherapyHours(num? totalTherapyHours) =>
      _$this._totalTherapyHours = totalTherapyHours;

  num? _weightKg;
  num? get weightKg => _$this._weightKg;
  set weightKg(num? weightKg) => _$this._weightKg = weightKg;

  NightSearchResultBuilder() {
    NightSearchResult._defaults(this);
  }

  NightSearchResultBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _ahi = $v.ahi;
      _ahiComputed = $v.ahiComputed;
      _bmi = $v.bmi;
      _date = $v.date;
      _deviceId = $v.deviceId;
      _feeling = $v.feeling;
      _hasBookmarks = $v.hasBookmarks;
      _hasNotes = $v.hasNotes;
      _indexSource = $v.indexSource;
      _leak95th = $v.leak95th;
      _leakMedian = $v.leakMedian;
      _sessionCount = $v.sessionCount;
      _totalTherapyHours = $v.totalTherapyHours;
      _weightKg = $v.weightKg;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(NightSearchResult other) {
    _$v = other as _$NightSearchResult;
  }

  @override
  void update(void Function(NightSearchResultBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  NightSearchResult build() => _build();

  _$NightSearchResult _build() {
    final _$result = _$v ??
        _$NightSearchResult._(
          ahi: ahi,
          ahiComputed: ahiComputed,
          bmi: bmi,
          date: BuiltValueNullFieldError.checkNotNull(
              date, r'NightSearchResult', 'date'),
          deviceId: BuiltValueNullFieldError.checkNotNull(
              deviceId, r'NightSearchResult', 'deviceId'),
          feeling: feeling,
          hasBookmarks: hasBookmarks,
          hasNotes: hasNotes,
          indexSource: indexSource,
          leak95th: leak95th,
          leakMedian: leakMedian,
          sessionCount: BuiltValueNullFieldError.checkNotNull(
              sessionCount, r'NightSearchResult', 'sessionCount'),
          totalTherapyHours: totalTherapyHours,
          weightKg: weightKg,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
