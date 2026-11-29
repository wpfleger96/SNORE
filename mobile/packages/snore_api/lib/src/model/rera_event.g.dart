// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'rera_event.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$RERAEvent extends RERAEvent {
  @override
  final num baselineFlow;
  @override
  final num confidence;
  @override
  final num duration;
  @override
  final num endTime;
  @override
  final int obstructedBreathCount;
  @override
  final num recoveryAmplitudeIncreasePct;
  @override
  final num startTime;

  factory _$RERAEvent([void Function(RERAEventBuilder)? updates]) =>
      (RERAEventBuilder()..update(updates))._build();

  _$RERAEvent._(
      {required this.baselineFlow,
      required this.confidence,
      required this.duration,
      required this.endTime,
      required this.obstructedBreathCount,
      required this.recoveryAmplitudeIncreasePct,
      required this.startTime})
      : super._();
  @override
  RERAEvent rebuild(void Function(RERAEventBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  RERAEventBuilder toBuilder() => RERAEventBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is RERAEvent &&
        baselineFlow == other.baselineFlow &&
        confidence == other.confidence &&
        duration == other.duration &&
        endTime == other.endTime &&
        obstructedBreathCount == other.obstructedBreathCount &&
        recoveryAmplitudeIncreasePct == other.recoveryAmplitudeIncreasePct &&
        startTime == other.startTime;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, baselineFlow.hashCode);
    _$hash = $jc(_$hash, confidence.hashCode);
    _$hash = $jc(_$hash, duration.hashCode);
    _$hash = $jc(_$hash, endTime.hashCode);
    _$hash = $jc(_$hash, obstructedBreathCount.hashCode);
    _$hash = $jc(_$hash, recoveryAmplitudeIncreasePct.hashCode);
    _$hash = $jc(_$hash, startTime.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'RERAEvent')
          ..add('baselineFlow', baselineFlow)
          ..add('confidence', confidence)
          ..add('duration', duration)
          ..add('endTime', endTime)
          ..add('obstructedBreathCount', obstructedBreathCount)
          ..add('recoveryAmplitudeIncreasePct', recoveryAmplitudeIncreasePct)
          ..add('startTime', startTime))
        .toString();
  }
}

class RERAEventBuilder implements Builder<RERAEvent, RERAEventBuilder> {
  _$RERAEvent? _$v;

  num? _baselineFlow;
  num? get baselineFlow => _$this._baselineFlow;
  set baselineFlow(num? baselineFlow) => _$this._baselineFlow = baselineFlow;

  num? _confidence;
  num? get confidence => _$this._confidence;
  set confidence(num? confidence) => _$this._confidence = confidence;

  num? _duration;
  num? get duration => _$this._duration;
  set duration(num? duration) => _$this._duration = duration;

  num? _endTime;
  num? get endTime => _$this._endTime;
  set endTime(num? endTime) => _$this._endTime = endTime;

  int? _obstructedBreathCount;
  int? get obstructedBreathCount => _$this._obstructedBreathCount;
  set obstructedBreathCount(int? obstructedBreathCount) =>
      _$this._obstructedBreathCount = obstructedBreathCount;

  num? _recoveryAmplitudeIncreasePct;
  num? get recoveryAmplitudeIncreasePct => _$this._recoveryAmplitudeIncreasePct;
  set recoveryAmplitudeIncreasePct(num? recoveryAmplitudeIncreasePct) =>
      _$this._recoveryAmplitudeIncreasePct = recoveryAmplitudeIncreasePct;

  num? _startTime;
  num? get startTime => _$this._startTime;
  set startTime(num? startTime) => _$this._startTime = startTime;

  RERAEventBuilder() {
    RERAEvent._defaults(this);
  }

  RERAEventBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _baselineFlow = $v.baselineFlow;
      _confidence = $v.confidence;
      _duration = $v.duration;
      _endTime = $v.endTime;
      _obstructedBreathCount = $v.obstructedBreathCount;
      _recoveryAmplitudeIncreasePct = $v.recoveryAmplitudeIncreasePct;
      _startTime = $v.startTime;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(RERAEvent other) {
    _$v = other as _$RERAEvent;
  }

  @override
  void update(void Function(RERAEventBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  RERAEvent build() => _build();

  _$RERAEvent _build() {
    final _$result = _$v ??
        _$RERAEvent._(
          baselineFlow: BuiltValueNullFieldError.checkNotNull(
              baselineFlow, r'RERAEvent', 'baselineFlow'),
          confidence: BuiltValueNullFieldError.checkNotNull(
              confidence, r'RERAEvent', 'confidence'),
          duration: BuiltValueNullFieldError.checkNotNull(
              duration, r'RERAEvent', 'duration'),
          endTime: BuiltValueNullFieldError.checkNotNull(
              endTime, r'RERAEvent', 'endTime'),
          obstructedBreathCount: BuiltValueNullFieldError.checkNotNull(
              obstructedBreathCount, r'RERAEvent', 'obstructedBreathCount'),
          recoveryAmplitudeIncreasePct: BuiltValueNullFieldError.checkNotNull(
              recoveryAmplitudeIncreasePct,
              r'RERAEvent',
              'recoveryAmplitudeIncreasePct'),
          startTime: BuiltValueNullFieldError.checkNotNull(
              startTime, r'RERAEvent', 'startTime'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
