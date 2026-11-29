// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'analysis_event.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$AnalysisEvent extends AnalysisEvent {
  @override
  final num? baselineFlow;
  @override
  final num? confidence;
  @override
  final num duration;
  @override
  final String eventType;
  @override
  final num? flowReduction;
  @override
  final bool? hasDesaturation;
  @override
  final String source_;
  @override
  final num startTime;

  factory _$AnalysisEvent([void Function(AnalysisEventBuilder)? updates]) =>
      (AnalysisEventBuilder()..update(updates))._build();

  _$AnalysisEvent._(
      {this.baselineFlow,
      this.confidence,
      required this.duration,
      required this.eventType,
      this.flowReduction,
      this.hasDesaturation,
      required this.source_,
      required this.startTime})
      : super._();
  @override
  AnalysisEvent rebuild(void Function(AnalysisEventBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  AnalysisEventBuilder toBuilder() => AnalysisEventBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is AnalysisEvent &&
        baselineFlow == other.baselineFlow &&
        confidence == other.confidence &&
        duration == other.duration &&
        eventType == other.eventType &&
        flowReduction == other.flowReduction &&
        hasDesaturation == other.hasDesaturation &&
        source_ == other.source_ &&
        startTime == other.startTime;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, baselineFlow.hashCode);
    _$hash = $jc(_$hash, confidence.hashCode);
    _$hash = $jc(_$hash, duration.hashCode);
    _$hash = $jc(_$hash, eventType.hashCode);
    _$hash = $jc(_$hash, flowReduction.hashCode);
    _$hash = $jc(_$hash, hasDesaturation.hashCode);
    _$hash = $jc(_$hash, source_.hashCode);
    _$hash = $jc(_$hash, startTime.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'AnalysisEvent')
          ..add('baselineFlow', baselineFlow)
          ..add('confidence', confidence)
          ..add('duration', duration)
          ..add('eventType', eventType)
          ..add('flowReduction', flowReduction)
          ..add('hasDesaturation', hasDesaturation)
          ..add('source_', source_)
          ..add('startTime', startTime))
        .toString();
  }
}

class AnalysisEventBuilder
    implements Builder<AnalysisEvent, AnalysisEventBuilder> {
  _$AnalysisEvent? _$v;

  num? _baselineFlow;
  num? get baselineFlow => _$this._baselineFlow;
  set baselineFlow(num? baselineFlow) => _$this._baselineFlow = baselineFlow;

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

  bool? _hasDesaturation;
  bool? get hasDesaturation => _$this._hasDesaturation;
  set hasDesaturation(bool? hasDesaturation) =>
      _$this._hasDesaturation = hasDesaturation;

  String? _source_;
  String? get source_ => _$this._source_;
  set source_(String? source_) => _$this._source_ = source_;

  num? _startTime;
  num? get startTime => _$this._startTime;
  set startTime(num? startTime) => _$this._startTime = startTime;

  AnalysisEventBuilder() {
    AnalysisEvent._defaults(this);
  }

  AnalysisEventBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _baselineFlow = $v.baselineFlow;
      _confidence = $v.confidence;
      _duration = $v.duration;
      _eventType = $v.eventType;
      _flowReduction = $v.flowReduction;
      _hasDesaturation = $v.hasDesaturation;
      _source_ = $v.source_;
      _startTime = $v.startTime;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(AnalysisEvent other) {
    _$v = other as _$AnalysisEvent;
  }

  @override
  void update(void Function(AnalysisEventBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  AnalysisEvent build() => _build();

  _$AnalysisEvent _build() {
    final _$result = _$v ??
        _$AnalysisEvent._(
          baselineFlow: baselineFlow,
          confidence: confidence,
          duration: BuiltValueNullFieldError.checkNotNull(
              duration, r'AnalysisEvent', 'duration'),
          eventType: BuiltValueNullFieldError.checkNotNull(
              eventType, r'AnalysisEvent', 'eventType'),
          flowReduction: flowReduction,
          hasDesaturation: hasDesaturation,
          source_: BuiltValueNullFieldError.checkNotNull(
              source_, r'AnalysisEvent', 'source_'),
          startTime: BuiltValueNullFieldError.checkNotNull(
              startTime, r'AnalysisEvent', 'startTime'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
