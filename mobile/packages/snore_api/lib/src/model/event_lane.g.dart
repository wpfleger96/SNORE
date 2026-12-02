// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'event_lane.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const EventLaneKindEnum _$eventLaneKindEnum_flag =
    const EventLaneKindEnum._('flag');
const EventLaneKindEnum _$eventLaneKindEnum_span =
    const EventLaneKindEnum._('span');

EventLaneKindEnum _$eventLaneKindEnumValueOf(String name) {
  switch (name) {
    case 'flag':
      return _$eventLaneKindEnum_flag;
    case 'span':
      return _$eventLaneKindEnum_span;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<EventLaneKindEnum> _$eventLaneKindEnumValues =
    BuiltSet<EventLaneKindEnum>(const <EventLaneKindEnum>[
  _$eventLaneKindEnum_flag,
  _$eventLaneKindEnum_span,
]);

Serializer<EventLaneKindEnum> _$eventLaneKindEnumSerializer =
    _$EventLaneKindEnumSerializer();

class _$EventLaneKindEnumSerializer
    implements PrimitiveSerializer<EventLaneKindEnum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'flag': 'flag',
    'span': 'span',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'flag': 'flag',
    'span': 'span',
  };

  @override
  final Iterable<Type> types = const <Type>[EventLaneKindEnum];
  @override
  final String wireName = 'EventLaneKindEnum';

  @override
  Object serialize(Serializers serializers, EventLaneKindEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  EventLaneKindEnum deserialize(Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      EventLaneKindEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$EventLane extends EventLane {
  @override
  final EventLaneKindEnum kind;
  @override
  final String label;
  @override
  final String lane;
  @override
  final BuiltList<LaneMarker> markers;

  factory _$EventLane([void Function(EventLaneBuilder)? updates]) =>
      (EventLaneBuilder()..update(updates))._build();

  _$EventLane._(
      {required this.kind,
      required this.label,
      required this.lane,
      required this.markers})
      : super._();
  @override
  EventLane rebuild(void Function(EventLaneBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  EventLaneBuilder toBuilder() => EventLaneBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is EventLane &&
        kind == other.kind &&
        label == other.label &&
        lane == other.lane &&
        markers == other.markers;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, kind.hashCode);
    _$hash = $jc(_$hash, label.hashCode);
    _$hash = $jc(_$hash, lane.hashCode);
    _$hash = $jc(_$hash, markers.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'EventLane')
          ..add('kind', kind)
          ..add('label', label)
          ..add('lane', lane)
          ..add('markers', markers))
        .toString();
  }
}

class EventLaneBuilder implements Builder<EventLane, EventLaneBuilder> {
  _$EventLane? _$v;

  EventLaneKindEnum? _kind;
  EventLaneKindEnum? get kind => _$this._kind;
  set kind(EventLaneKindEnum? kind) => _$this._kind = kind;

  String? _label;
  String? get label => _$this._label;
  set label(String? label) => _$this._label = label;

  String? _lane;
  String? get lane => _$this._lane;
  set lane(String? lane) => _$this._lane = lane;

  ListBuilder<LaneMarker>? _markers;
  ListBuilder<LaneMarker> get markers =>
      _$this._markers ??= ListBuilder<LaneMarker>();
  set markers(ListBuilder<LaneMarker>? markers) => _$this._markers = markers;

  EventLaneBuilder() {
    EventLane._defaults(this);
  }

  EventLaneBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _kind = $v.kind;
      _label = $v.label;
      _lane = $v.lane;
      _markers = $v.markers.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(EventLane other) {
    _$v = other as _$EventLane;
  }

  @override
  void update(void Function(EventLaneBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  EventLane build() => _build();

  _$EventLane _build() {
    _$EventLane _$result;
    try {
      _$result = _$v ??
          _$EventLane._(
            kind: BuiltValueNullFieldError.checkNotNull(
                kind, r'EventLane', 'kind'),
            label: BuiltValueNullFieldError.checkNotNull(
                label, r'EventLane', 'label'),
            lane: BuiltValueNullFieldError.checkNotNull(
                lane, r'EventLane', 'lane'),
            markers: markers.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'markers';
        markers.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'EventLane', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
