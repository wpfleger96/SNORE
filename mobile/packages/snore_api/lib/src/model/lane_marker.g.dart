// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'lane_marker.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const LaneMarkerKindEnum _$laneMarkerKindEnum_flag =
    const LaneMarkerKindEnum._('flag');
const LaneMarkerKindEnum _$laneMarkerKindEnum_span =
    const LaneMarkerKindEnum._('span');

LaneMarkerKindEnum _$laneMarkerKindEnumValueOf(String name) {
  switch (name) {
    case 'flag':
      return _$laneMarkerKindEnum_flag;
    case 'span':
      return _$laneMarkerKindEnum_span;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<LaneMarkerKindEnum> _$laneMarkerKindEnumValues =
    BuiltSet<LaneMarkerKindEnum>(const <LaneMarkerKindEnum>[
  _$laneMarkerKindEnum_flag,
  _$laneMarkerKindEnum_span,
]);

const LaneMarkerSource_Enum _$laneMarkerSourceEnum_device =
    const LaneMarkerSource_Enum._('device');
const LaneMarkerSource_Enum _$laneMarkerSourceEnum_derived =
    const LaneMarkerSource_Enum._('derived');

LaneMarkerSource_Enum _$laneMarkerSourceEnumValueOf(String name) {
  switch (name) {
    case 'device':
      return _$laneMarkerSourceEnum_device;
    case 'derived':
      return _$laneMarkerSourceEnum_derived;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<LaneMarkerSource_Enum> _$laneMarkerSourceEnumValues =
    BuiltSet<LaneMarkerSource_Enum>(const <LaneMarkerSource_Enum>[
  _$laneMarkerSourceEnum_device,
  _$laneMarkerSourceEnum_derived,
]);

Serializer<LaneMarkerKindEnum> _$laneMarkerKindEnumSerializer =
    _$LaneMarkerKindEnumSerializer();
Serializer<LaneMarkerSource_Enum> _$laneMarkerSourceEnumSerializer =
    _$LaneMarkerSource_EnumSerializer();

class _$LaneMarkerKindEnumSerializer
    implements PrimitiveSerializer<LaneMarkerKindEnum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'flag': 'flag',
    'span': 'span',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'flag': 'flag',
    'span': 'span',
  };

  @override
  final Iterable<Type> types = const <Type>[LaneMarkerKindEnum];
  @override
  final String wireName = 'LaneMarkerKindEnum';

  @override
  Object serialize(Serializers serializers, LaneMarkerKindEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  LaneMarkerKindEnum deserialize(Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      LaneMarkerKindEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$LaneMarkerSource_EnumSerializer
    implements PrimitiveSerializer<LaneMarkerSource_Enum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'device': 'device',
    'derived': 'derived',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'device': 'device',
    'derived': 'derived',
  };

  @override
  final Iterable<Type> types = const <Type>[LaneMarkerSource_Enum];
  @override
  final String wireName = 'LaneMarkerSource_Enum';

  @override
  Object serialize(Serializers serializers, LaneMarkerSource_Enum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  LaneMarkerSource_Enum deserialize(Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      LaneMarkerSource_Enum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$LaneMarker extends LaneMarker {
  @override
  final num? durationSeconds;
  @override
  final String eventType;
  @override
  final LaneMarkerKindEnum kind;
  @override
  final num offsetSeconds;
  @override
  final int sessionId;
  @override
  final LaneMarkerSource_Enum source_;

  factory _$LaneMarker([void Function(LaneMarkerBuilder)? updates]) =>
      (LaneMarkerBuilder()..update(updates))._build();

  _$LaneMarker._(
      {this.durationSeconds,
      required this.eventType,
      required this.kind,
      required this.offsetSeconds,
      required this.sessionId,
      required this.source_})
      : super._();
  @override
  LaneMarker rebuild(void Function(LaneMarkerBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  LaneMarkerBuilder toBuilder() => LaneMarkerBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is LaneMarker &&
        durationSeconds == other.durationSeconds &&
        eventType == other.eventType &&
        kind == other.kind &&
        offsetSeconds == other.offsetSeconds &&
        sessionId == other.sessionId &&
        source_ == other.source_;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, durationSeconds.hashCode);
    _$hash = $jc(_$hash, eventType.hashCode);
    _$hash = $jc(_$hash, kind.hashCode);
    _$hash = $jc(_$hash, offsetSeconds.hashCode);
    _$hash = $jc(_$hash, sessionId.hashCode);
    _$hash = $jc(_$hash, source_.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'LaneMarker')
          ..add('durationSeconds', durationSeconds)
          ..add('eventType', eventType)
          ..add('kind', kind)
          ..add('offsetSeconds', offsetSeconds)
          ..add('sessionId', sessionId)
          ..add('source_', source_))
        .toString();
  }
}

class LaneMarkerBuilder implements Builder<LaneMarker, LaneMarkerBuilder> {
  _$LaneMarker? _$v;

  num? _durationSeconds;
  num? get durationSeconds => _$this._durationSeconds;
  set durationSeconds(num? durationSeconds) =>
      _$this._durationSeconds = durationSeconds;

  String? _eventType;
  String? get eventType => _$this._eventType;
  set eventType(String? eventType) => _$this._eventType = eventType;

  LaneMarkerKindEnum? _kind;
  LaneMarkerKindEnum? get kind => _$this._kind;
  set kind(LaneMarkerKindEnum? kind) => _$this._kind = kind;

  num? _offsetSeconds;
  num? get offsetSeconds => _$this._offsetSeconds;
  set offsetSeconds(num? offsetSeconds) =>
      _$this._offsetSeconds = offsetSeconds;

  int? _sessionId;
  int? get sessionId => _$this._sessionId;
  set sessionId(int? sessionId) => _$this._sessionId = sessionId;

  LaneMarkerSource_Enum? _source_;
  LaneMarkerSource_Enum? get source_ => _$this._source_;
  set source_(LaneMarkerSource_Enum? source_) => _$this._source_ = source_;

  LaneMarkerBuilder() {
    LaneMarker._defaults(this);
  }

  LaneMarkerBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _durationSeconds = $v.durationSeconds;
      _eventType = $v.eventType;
      _kind = $v.kind;
      _offsetSeconds = $v.offsetSeconds;
      _sessionId = $v.sessionId;
      _source_ = $v.source_;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(LaneMarker other) {
    _$v = other as _$LaneMarker;
  }

  @override
  void update(void Function(LaneMarkerBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  LaneMarker build() => _build();

  _$LaneMarker _build() {
    final _$result = _$v ??
        _$LaneMarker._(
          durationSeconds: durationSeconds,
          eventType: BuiltValueNullFieldError.checkNotNull(
              eventType, r'LaneMarker', 'eventType'),
          kind: BuiltValueNullFieldError.checkNotNull(
              kind, r'LaneMarker', 'kind'),
          offsetSeconds: BuiltValueNullFieldError.checkNotNull(
              offsetSeconds, r'LaneMarker', 'offsetSeconds'),
          sessionId: BuiltValueNullFieldError.checkNotNull(
              sessionId, r'LaneMarker', 'sessionId'),
          source_: BuiltValueNullFieldError.checkNotNull(
              source_, r'LaneMarker', 'source_'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
