// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'apnea_event.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$ApneaEvent extends ApneaEvent {
  @override
  final num baselineFlow;
  @override
  final num? classificationConfidence;
  @override
  final num confidence;
  @override
  final String? detectionMethod;
  @override
  final num duration;
  @override
  final num endTime;
  @override
  final ApneaEventType eventType;
  @override
  final num flowReduction;
  @override
  final num startTime;

  factory _$ApneaEvent([void Function(ApneaEventBuilder)? updates]) =>
      (ApneaEventBuilder()..update(updates))._build();

  _$ApneaEvent._(
      {required this.baselineFlow,
      this.classificationConfidence,
      required this.confidence,
      this.detectionMethod,
      required this.duration,
      required this.endTime,
      required this.eventType,
      required this.flowReduction,
      required this.startTime})
      : super._();
  @override
  ApneaEvent rebuild(void Function(ApneaEventBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  ApneaEventBuilder toBuilder() => ApneaEventBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is ApneaEvent &&
        baselineFlow == other.baselineFlow &&
        classificationConfidence == other.classificationConfidence &&
        confidence == other.confidence &&
        detectionMethod == other.detectionMethod &&
        duration == other.duration &&
        endTime == other.endTime &&
        eventType == other.eventType &&
        flowReduction == other.flowReduction &&
        startTime == other.startTime;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, baselineFlow.hashCode);
    _$hash = $jc(_$hash, classificationConfidence.hashCode);
    _$hash = $jc(_$hash, confidence.hashCode);
    _$hash = $jc(_$hash, detectionMethod.hashCode);
    _$hash = $jc(_$hash, duration.hashCode);
    _$hash = $jc(_$hash, endTime.hashCode);
    _$hash = $jc(_$hash, eventType.hashCode);
    _$hash = $jc(_$hash, flowReduction.hashCode);
    _$hash = $jc(_$hash, startTime.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'ApneaEvent')
          ..add('baselineFlow', baselineFlow)
          ..add('classificationConfidence', classificationConfidence)
          ..add('confidence', confidence)
          ..add('detectionMethod', detectionMethod)
          ..add('duration', duration)
          ..add('endTime', endTime)
          ..add('eventType', eventType)
          ..add('flowReduction', flowReduction)
          ..add('startTime', startTime))
        .toString();
  }
}

class ApneaEventBuilder implements Builder<ApneaEvent, ApneaEventBuilder> {
  _$ApneaEvent? _$v;

  num? _baselineFlow;
  num? get baselineFlow => _$this._baselineFlow;
  set baselineFlow(num? baselineFlow) => _$this._baselineFlow = baselineFlow;

  num? _classificationConfidence;
  num? get classificationConfidence => _$this._classificationConfidence;
  set classificationConfidence(num? classificationConfidence) =>
      _$this._classificationConfidence = classificationConfidence;

  num? _confidence;
  num? get confidence => _$this._confidence;
  set confidence(num? confidence) => _$this._confidence = confidence;

  String? _detectionMethod;
  String? get detectionMethod => _$this._detectionMethod;
  set detectionMethod(String? detectionMethod) =>
      _$this._detectionMethod = detectionMethod;

  num? _duration;
  num? get duration => _$this._duration;
  set duration(num? duration) => _$this._duration = duration;

  num? _endTime;
  num? get endTime => _$this._endTime;
  set endTime(num? endTime) => _$this._endTime = endTime;

  ApneaEventType? _eventType;
  ApneaEventType? get eventType => _$this._eventType;
  set eventType(ApneaEventType? eventType) => _$this._eventType = eventType;

  num? _flowReduction;
  num? get flowReduction => _$this._flowReduction;
  set flowReduction(num? flowReduction) =>
      _$this._flowReduction = flowReduction;

  num? _startTime;
  num? get startTime => _$this._startTime;
  set startTime(num? startTime) => _$this._startTime = startTime;

  ApneaEventBuilder() {
    ApneaEvent._defaults(this);
  }

  ApneaEventBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _baselineFlow = $v.baselineFlow;
      _classificationConfidence = $v.classificationConfidence;
      _confidence = $v.confidence;
      _detectionMethod = $v.detectionMethod;
      _duration = $v.duration;
      _endTime = $v.endTime;
      _eventType = $v.eventType;
      _flowReduction = $v.flowReduction;
      _startTime = $v.startTime;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(ApneaEvent other) {
    _$v = other as _$ApneaEvent;
  }

  @override
  void update(void Function(ApneaEventBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  ApneaEvent build() => _build();

  _$ApneaEvent _build() {
    final _$result = _$v ??
        _$ApneaEvent._(
          baselineFlow: BuiltValueNullFieldError.checkNotNull(
              baselineFlow, r'ApneaEvent', 'baselineFlow'),
          classificationConfidence: classificationConfidence,
          confidence: BuiltValueNullFieldError.checkNotNull(
              confidence, r'ApneaEvent', 'confidence'),
          detectionMethod: detectionMethod,
          duration: BuiltValueNullFieldError.checkNotNull(
              duration, r'ApneaEvent', 'duration'),
          endTime: BuiltValueNullFieldError.checkNotNull(
              endTime, r'ApneaEvent', 'endTime'),
          eventType: BuiltValueNullFieldError.checkNotNull(
              eventType, r'ApneaEvent', 'eventType'),
          flowReduction: BuiltValueNullFieldError.checkNotNull(
              flowReduction, r'ApneaEvent', 'flowReduction'),
          startTime: BuiltValueNullFieldError.checkNotNull(
              startTime, r'ApneaEvent', 'startTime'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
