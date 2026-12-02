// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'day_list_item.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$DayListItem extends DayListItem {
  @override
  final num? ahi;
  @override
  final num? ahiComputed;
  @override
  final Date date;
  @override
  final int deviceId;
  @override
  final IndexSource? indexSource;
  @override
  final int sessionCount;
  @override
  final num? totalTherapyHours;

  factory _$DayListItem([void Function(DayListItemBuilder)? updates]) =>
      (DayListItemBuilder()..update(updates))._build();

  _$DayListItem._(
      {this.ahi,
      this.ahiComputed,
      required this.date,
      required this.deviceId,
      this.indexSource,
      required this.sessionCount,
      this.totalTherapyHours})
      : super._();
  @override
  DayListItem rebuild(void Function(DayListItemBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  DayListItemBuilder toBuilder() => DayListItemBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is DayListItem &&
        ahi == other.ahi &&
        ahiComputed == other.ahiComputed &&
        date == other.date &&
        deviceId == other.deviceId &&
        indexSource == other.indexSource &&
        sessionCount == other.sessionCount &&
        totalTherapyHours == other.totalTherapyHours;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, ahi.hashCode);
    _$hash = $jc(_$hash, ahiComputed.hashCode);
    _$hash = $jc(_$hash, date.hashCode);
    _$hash = $jc(_$hash, deviceId.hashCode);
    _$hash = $jc(_$hash, indexSource.hashCode);
    _$hash = $jc(_$hash, sessionCount.hashCode);
    _$hash = $jc(_$hash, totalTherapyHours.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'DayListItem')
          ..add('ahi', ahi)
          ..add('ahiComputed', ahiComputed)
          ..add('date', date)
          ..add('deviceId', deviceId)
          ..add('indexSource', indexSource)
          ..add('sessionCount', sessionCount)
          ..add('totalTherapyHours', totalTherapyHours))
        .toString();
  }
}

class DayListItemBuilder implements Builder<DayListItem, DayListItemBuilder> {
  _$DayListItem? _$v;

  num? _ahi;
  num? get ahi => _$this._ahi;
  set ahi(num? ahi) => _$this._ahi = ahi;

  num? _ahiComputed;
  num? get ahiComputed => _$this._ahiComputed;
  set ahiComputed(num? ahiComputed) => _$this._ahiComputed = ahiComputed;

  Date? _date;
  Date? get date => _$this._date;
  set date(Date? date) => _$this._date = date;

  int? _deviceId;
  int? get deviceId => _$this._deviceId;
  set deviceId(int? deviceId) => _$this._deviceId = deviceId;

  IndexSource? _indexSource;
  IndexSource? get indexSource => _$this._indexSource;
  set indexSource(IndexSource? indexSource) =>
      _$this._indexSource = indexSource;

  int? _sessionCount;
  int? get sessionCount => _$this._sessionCount;
  set sessionCount(int? sessionCount) => _$this._sessionCount = sessionCount;

  num? _totalTherapyHours;
  num? get totalTherapyHours => _$this._totalTherapyHours;
  set totalTherapyHours(num? totalTherapyHours) =>
      _$this._totalTherapyHours = totalTherapyHours;

  DayListItemBuilder() {
    DayListItem._defaults(this);
  }

  DayListItemBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _ahi = $v.ahi;
      _ahiComputed = $v.ahiComputed;
      _date = $v.date;
      _deviceId = $v.deviceId;
      _indexSource = $v.indexSource;
      _sessionCount = $v.sessionCount;
      _totalTherapyHours = $v.totalTherapyHours;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(DayListItem other) {
    _$v = other as _$DayListItem;
  }

  @override
  void update(void Function(DayListItemBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  DayListItem build() => _build();

  _$DayListItem _build() {
    final _$result = _$v ??
        _$DayListItem._(
          ahi: ahi,
          ahiComputed: ahiComputed,
          date: BuiltValueNullFieldError.checkNotNull(
              date, r'DayListItem', 'date'),
          deviceId: BuiltValueNullFieldError.checkNotNull(
              deviceId, r'DayListItem', 'deviceId'),
          indexSource: indexSource,
          sessionCount: BuiltValueNullFieldError.checkNotNull(
              sessionCount, r'DayListItem', 'sessionCount'),
          totalTherapyHours: totalTherapyHours,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
