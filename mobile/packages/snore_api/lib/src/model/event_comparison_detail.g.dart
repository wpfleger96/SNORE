// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'event_comparison_detail.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const EventComparisonDetailSource_Enum
    _$eventComparisonDetailSourceEnum_machine =
    const EventComparisonDetailSource_Enum._('machine');
const EventComparisonDetailSource_Enum
    _$eventComparisonDetailSourceEnum_programmatic =
    const EventComparisonDetailSource_Enum._('programmatic');

EventComparisonDetailSource_Enum _$eventComparisonDetailSourceEnumValueOf(
    String name) {
  switch (name) {
    case 'machine':
      return _$eventComparisonDetailSourceEnum_machine;
    case 'programmatic':
      return _$eventComparisonDetailSourceEnum_programmatic;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<EventComparisonDetailSource_Enum>
    _$eventComparisonDetailSourceEnumValues = BuiltSet<
        EventComparisonDetailSource_Enum>(const <EventComparisonDetailSource_Enum>[
  _$eventComparisonDetailSourceEnum_machine,
  _$eventComparisonDetailSourceEnum_programmatic,
]);

Serializer<EventComparisonDetailSource_Enum>
    _$eventComparisonDetailSourceEnumSerializer =
    _$EventComparisonDetailSource_EnumSerializer();

class _$EventComparisonDetailSource_EnumSerializer
    implements PrimitiveSerializer<EventComparisonDetailSource_Enum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'machine': 'machine',
    'programmatic': 'programmatic',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'machine': 'machine',
    'programmatic': 'programmatic',
  };

  @override
  final Iterable<Type> types = const <Type>[EventComparisonDetailSource_Enum];
  @override
  final String wireName = 'EventComparisonDetailSource_Enum';

  @override
  Object serialize(
          Serializers serializers, EventComparisonDetailSource_Enum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  EventComparisonDetailSource_Enum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      EventComparisonDetailSource_Enum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$EventComparisonDetail extends EventComparisonDetail {
  @override
  final num? confidence;
  @override
  final num duration;
  @override
  final String eventType;
  @override
  final num? flowReduction;
  @override
  final EventComparisonDetailSource_Enum source_;
  @override
  final num startTime;

  factory _$EventComparisonDetail(
          [void Function(EventComparisonDetailBuilder)? updates]) =>
      (EventComparisonDetailBuilder()..update(updates))._build();

  _$EventComparisonDetail._(
      {this.confidence,
      required this.duration,
      required this.eventType,
      this.flowReduction,
      required this.source_,
      required this.startTime})
      : super._();
  @override
  EventComparisonDetail rebuild(
          void Function(EventComparisonDetailBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  EventComparisonDetailBuilder toBuilder() =>
      EventComparisonDetailBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is EventComparisonDetail &&
        confidence == other.confidence &&
        duration == other.duration &&
        eventType == other.eventType &&
        flowReduction == other.flowReduction &&
        source_ == other.source_ &&
        startTime == other.startTime;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, confidence.hashCode);
    _$hash = $jc(_$hash, duration.hashCode);
    _$hash = $jc(_$hash, eventType.hashCode);
    _$hash = $jc(_$hash, flowReduction.hashCode);
    _$hash = $jc(_$hash, source_.hashCode);
    _$hash = $jc(_$hash, startTime.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'EventComparisonDetail')
          ..add('confidence', confidence)
          ..add('duration', duration)
          ..add('eventType', eventType)
          ..add('flowReduction', flowReduction)
          ..add('source_', source_)
          ..add('startTime', startTime))
        .toString();
  }
}

class EventComparisonDetailBuilder
    implements Builder<EventComparisonDetail, EventComparisonDetailBuilder> {
  _$EventComparisonDetail? _$v;

  num? _confidence;
  num? get confidence => _$this._confidence;
  set confidence(num? confidence) => _$this._confidence = confidence;

  num? _duration;
  num? get duration => _$this._duration;
  set duration(num? duration) => _$this._duration = duration;

  String? _eventType;
  String? get eventType => _$this._eventType;
  set eventType(String? eventType) => _$this._eventType = eventType;

  num? _flowReduction;
  num? get flowReduction => _$this._flowReduction;
  set flowReduction(num? flowReduction) =>
      _$this._flowReduction = flowReduction;

  EventComparisonDetailSource_Enum? _source_;
  EventComparisonDetailSource_Enum? get source_ => _$this._source_;
  set source_(EventComparisonDetailSource_Enum? source_) =>
      _$this._source_ = source_;

  num? _startTime;
  num? get startTime => _$this._startTime;
  set startTime(num? startTime) => _$this._startTime = startTime;

  EventComparisonDetailBuilder() {
    EventComparisonDetail._defaults(this);
  }

  EventComparisonDetailBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _confidence = $v.confidence;
      _duration = $v.duration;
      _eventType = $v.eventType;
      _flowReduction = $v.flowReduction;
      _source_ = $v.source_;
      _startTime = $v.startTime;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(EventComparisonDetail other) {
    _$v = other as _$EventComparisonDetail;
  }

  @override
  void update(void Function(EventComparisonDetailBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  EventComparisonDetail build() => _build();

  _$EventComparisonDetail _build() {
    final _$result = _$v ??
        _$EventComparisonDetail._(
          confidence: confidence,
          duration: BuiltValueNullFieldError.checkNotNull(
              duration, r'EventComparisonDetail', 'duration'),
          eventType: BuiltValueNullFieldError.checkNotNull(
              eventType, r'EventComparisonDetail', 'eventType'),
          flowReduction: flowReduction,
          source_: BuiltValueNullFieldError.checkNotNull(
              source_, r'EventComparisonDetail', 'source_'),
          startTime: BuiltValueNullFieldError.checkNotNull(
              startTime, r'EventComparisonDetail', 'startTime'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
