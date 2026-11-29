// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'event_item.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$EventItem extends EventItem {
  @override
  final num? durationSeconds;
  @override
  final String eventType;
  @override
  final int id;
  @override
  final num offsetSeconds;
  @override
  final num? peakFlowLimitation;
  @override
  final num? spo2Drop;
  @override
  final num startTime;

  factory _$EventItem([void Function(EventItemBuilder)? updates]) =>
      (EventItemBuilder()..update(updates))._build();

  _$EventItem._(
      {this.durationSeconds,
      required this.eventType,
      required this.id,
      required this.offsetSeconds,
      this.peakFlowLimitation,
      this.spo2Drop,
      required this.startTime})
      : super._();
  @override
  EventItem rebuild(void Function(EventItemBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  EventItemBuilder toBuilder() => EventItemBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is EventItem &&
        durationSeconds == other.durationSeconds &&
        eventType == other.eventType &&
        id == other.id &&
        offsetSeconds == other.offsetSeconds &&
        peakFlowLimitation == other.peakFlowLimitation &&
        spo2Drop == other.spo2Drop &&
        startTime == other.startTime;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, durationSeconds.hashCode);
    _$hash = $jc(_$hash, eventType.hashCode);
    _$hash = $jc(_$hash, id.hashCode);
    _$hash = $jc(_$hash, offsetSeconds.hashCode);
    _$hash = $jc(_$hash, peakFlowLimitation.hashCode);
    _$hash = $jc(_$hash, spo2Drop.hashCode);
    _$hash = $jc(_$hash, startTime.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'EventItem')
          ..add('durationSeconds', durationSeconds)
          ..add('eventType', eventType)
          ..add('id', id)
          ..add('offsetSeconds', offsetSeconds)
          ..add('peakFlowLimitation', peakFlowLimitation)
          ..add('spo2Drop', spo2Drop)
          ..add('startTime', startTime))
        .toString();
  }
}

class EventItemBuilder implements Builder<EventItem, EventItemBuilder> {
  _$EventItem? _$v;

  num? _durationSeconds;
  num? get durationSeconds => _$this._durationSeconds;
  set durationSeconds(num? durationSeconds) =>
      _$this._durationSeconds = durationSeconds;

  String? _eventType;
  String? get eventType => _$this._eventType;
  set eventType(String? eventType) => _$this._eventType = eventType;

  int? _id;
  int? get id => _$this._id;
  set id(int? id) => _$this._id = id;

  num? _offsetSeconds;
  num? get offsetSeconds => _$this._offsetSeconds;
  set offsetSeconds(num? offsetSeconds) =>
      _$this._offsetSeconds = offsetSeconds;

  num? _peakFlowLimitation;
  num? get peakFlowLimitation => _$this._peakFlowLimitation;
  set peakFlowLimitation(num? peakFlowLimitation) =>
      _$this._peakFlowLimitation = peakFlowLimitation;

  num? _spo2Drop;
  num? get spo2Drop => _$this._spo2Drop;
  set spo2Drop(num? spo2Drop) => _$this._spo2Drop = spo2Drop;

  num? _startTime;
  num? get startTime => _$this._startTime;
  set startTime(num? startTime) => _$this._startTime = startTime;

  EventItemBuilder() {
    EventItem._defaults(this);
  }

  EventItemBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _durationSeconds = $v.durationSeconds;
      _eventType = $v.eventType;
      _id = $v.id;
      _offsetSeconds = $v.offsetSeconds;
      _peakFlowLimitation = $v.peakFlowLimitation;
      _spo2Drop = $v.spo2Drop;
      _startTime = $v.startTime;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(EventItem other) {
    _$v = other as _$EventItem;
  }

  @override
  void update(void Function(EventItemBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  EventItem build() => _build();

  _$EventItem _build() {
    final _$result = _$v ??
        _$EventItem._(
          durationSeconds: durationSeconds,
          eventType: BuiltValueNullFieldError.checkNotNull(
              eventType, r'EventItem', 'eventType'),
          id: BuiltValueNullFieldError.checkNotNull(id, r'EventItem', 'id'),
          offsetSeconds: BuiltValueNullFieldError.checkNotNull(
              offsetSeconds, r'EventItem', 'offsetSeconds'),
          peakFlowLimitation: peakFlowLimitation,
          spo2Drop: spo2Drop,
          startTime: BuiltValueNullFieldError.checkNotNull(
              startTime, r'EventItem', 'startTime'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
