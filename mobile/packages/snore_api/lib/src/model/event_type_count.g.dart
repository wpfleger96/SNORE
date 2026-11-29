// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'event_type_count.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$EventTypeCount extends EventTypeCount {
  @override
  final int count;
  @override
  final String eventType;
  @override
  final num percentage;

  factory _$EventTypeCount([void Function(EventTypeCountBuilder)? updates]) =>
      (EventTypeCountBuilder()..update(updates))._build();

  _$EventTypeCount._(
      {required this.count, required this.eventType, required this.percentage})
      : super._();
  @override
  EventTypeCount rebuild(void Function(EventTypeCountBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  EventTypeCountBuilder toBuilder() => EventTypeCountBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is EventTypeCount &&
        count == other.count &&
        eventType == other.eventType &&
        percentage == other.percentage;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, count.hashCode);
    _$hash = $jc(_$hash, eventType.hashCode);
    _$hash = $jc(_$hash, percentage.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'EventTypeCount')
          ..add('count', count)
          ..add('eventType', eventType)
          ..add('percentage', percentage))
        .toString();
  }
}

class EventTypeCountBuilder
    implements Builder<EventTypeCount, EventTypeCountBuilder> {
  _$EventTypeCount? _$v;

  int? _count;
  int? get count => _$this._count;
  set count(int? count) => _$this._count = count;

  String? _eventType;
  String? get eventType => _$this._eventType;
  set eventType(String? eventType) => _$this._eventType = eventType;

  num? _percentage;
  num? get percentage => _$this._percentage;
  set percentage(num? percentage) => _$this._percentage = percentage;

  EventTypeCountBuilder() {
    EventTypeCount._defaults(this);
  }

  EventTypeCountBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _count = $v.count;
      _eventType = $v.eventType;
      _percentage = $v.percentage;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(EventTypeCount other) {
    _$v = other as _$EventTypeCount;
  }

  @override
  void update(void Function(EventTypeCountBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  EventTypeCount build() => _build();

  _$EventTypeCount _build() {
    final _$result = _$v ??
        _$EventTypeCount._(
          count: BuiltValueNullFieldError.checkNotNull(
              count, r'EventTypeCount', 'count'),
          eventType: BuiltValueNullFieldError.checkNotNull(
              eventType, r'EventTypeCount', 'eventType'),
          percentage: BuiltValueNullFieldError.checkNotNull(
              percentage, r'EventTypeCount', 'percentage'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
