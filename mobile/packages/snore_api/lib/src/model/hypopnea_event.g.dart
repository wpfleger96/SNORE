// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'hypopnea_event.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$HypopneaEvent extends HypopneaEvent {
  @override
  final num baselineFlow;
  @override
  final num confidence;
  @override
  final num duration;
  @override
  final num endTime;
  @override
  final num flowReduction;
  @override
  final bool? hasArousal;
  @override
  final bool? hasDesaturation;
  @override
  final num startTime;

  factory _$HypopneaEvent([void Function(HypopneaEventBuilder)? updates]) =>
      (HypopneaEventBuilder()..update(updates))._build();

  _$HypopneaEvent._(
      {required this.baselineFlow,
      required this.confidence,
      required this.duration,
      required this.endTime,
      required this.flowReduction,
      this.hasArousal,
      this.hasDesaturation,
      required this.startTime})
      : super._();
  @override
  HypopneaEvent rebuild(void Function(HypopneaEventBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  HypopneaEventBuilder toBuilder() => HypopneaEventBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is HypopneaEvent &&
        baselineFlow == other.baselineFlow &&
        confidence == other.confidence &&
        duration == other.duration &&
        endTime == other.endTime &&
        flowReduction == other.flowReduction &&
        hasArousal == other.hasArousal &&
        hasDesaturation == other.hasDesaturation &&
        startTime == other.startTime;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, baselineFlow.hashCode);
    _$hash = $jc(_$hash, confidence.hashCode);
    _$hash = $jc(_$hash, duration.hashCode);
    _$hash = $jc(_$hash, endTime.hashCode);
    _$hash = $jc(_$hash, flowReduction.hashCode);
    _$hash = $jc(_$hash, hasArousal.hashCode);
    _$hash = $jc(_$hash, hasDesaturation.hashCode);
    _$hash = $jc(_$hash, startTime.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'HypopneaEvent')
          ..add('baselineFlow', baselineFlow)
          ..add('confidence', confidence)
          ..add('duration', duration)
          ..add('endTime', endTime)
          ..add('flowReduction', flowReduction)
          ..add('hasArousal', hasArousal)
          ..add('hasDesaturation', hasDesaturation)
          ..add('startTime', startTime))
        .toString();
  }
}

class HypopneaEventBuilder
    implements Builder<HypopneaEvent, HypopneaEventBuilder> {
  _$HypopneaEvent? _$v;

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

  num? _flowReduction;
  num? get flowReduction => _$this._flowReduction;
  set flowReduction(num? flowReduction) =>
      _$this._flowReduction = flowReduction;

  bool? _hasArousal;
  bool? get hasArousal => _$this._hasArousal;
  set hasArousal(bool? hasArousal) => _$this._hasArousal = hasArousal;

  bool? _hasDesaturation;
  bool? get hasDesaturation => _$this._hasDesaturation;
  set hasDesaturation(bool? hasDesaturation) =>
      _$this._hasDesaturation = hasDesaturation;

  num? _startTime;
  num? get startTime => _$this._startTime;
  set startTime(num? startTime) => _$this._startTime = startTime;

  HypopneaEventBuilder() {
    HypopneaEvent._defaults(this);
  }

  HypopneaEventBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _baselineFlow = $v.baselineFlow;
      _confidence = $v.confidence;
      _duration = $v.duration;
      _endTime = $v.endTime;
      _flowReduction = $v.flowReduction;
      _hasArousal = $v.hasArousal;
      _hasDesaturation = $v.hasDesaturation;
      _startTime = $v.startTime;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(HypopneaEvent other) {
    _$v = other as _$HypopneaEvent;
  }

  @override
  void update(void Function(HypopneaEventBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  HypopneaEvent build() => _build();

  _$HypopneaEvent _build() {
    final _$result = _$v ??
        _$HypopneaEvent._(
          baselineFlow: BuiltValueNullFieldError.checkNotNull(
              baselineFlow, r'HypopneaEvent', 'baselineFlow'),
          confidence: BuiltValueNullFieldError.checkNotNull(
              confidence, r'HypopneaEvent', 'confidence'),
          duration: BuiltValueNullFieldError.checkNotNull(
              duration, r'HypopneaEvent', 'duration'),
          endTime: BuiltValueNullFieldError.checkNotNull(
              endTime, r'HypopneaEvent', 'endTime'),
          flowReduction: BuiltValueNullFieldError.checkNotNull(
              flowReduction, r'HypopneaEvent', 'flowReduction'),
          hasArousal: hasArousal,
          hasDesaturation: hasDesaturation,
          startTime: BuiltValueNullFieldError.checkNotNull(
              startTime, r'HypopneaEvent', 'startTime'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
