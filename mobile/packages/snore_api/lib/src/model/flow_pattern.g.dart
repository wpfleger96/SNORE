// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'flow_pattern.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$FlowPattern extends FlowPattern {
  @override
  final int breathNumber;
  @override
  final String className;
  @override
  final num confidence;
  @override
  final int flowClass;
  @override
  final JsonObject matchedFeatures;
  @override
  final FlowSeverity severity;

  factory _$FlowPattern([void Function(FlowPatternBuilder)? updates]) =>
      (FlowPatternBuilder()..update(updates))._build();

  _$FlowPattern._(
      {required this.breathNumber,
      required this.className,
      required this.confidence,
      required this.flowClass,
      required this.matchedFeatures,
      required this.severity})
      : super._();
  @override
  FlowPattern rebuild(void Function(FlowPatternBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  FlowPatternBuilder toBuilder() => FlowPatternBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is FlowPattern &&
        breathNumber == other.breathNumber &&
        className == other.className &&
        confidence == other.confidence &&
        flowClass == other.flowClass &&
        matchedFeatures == other.matchedFeatures &&
        severity == other.severity;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, breathNumber.hashCode);
    _$hash = $jc(_$hash, className.hashCode);
    _$hash = $jc(_$hash, confidence.hashCode);
    _$hash = $jc(_$hash, flowClass.hashCode);
    _$hash = $jc(_$hash, matchedFeatures.hashCode);
    _$hash = $jc(_$hash, severity.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'FlowPattern')
          ..add('breathNumber', breathNumber)
          ..add('className', className)
          ..add('confidence', confidence)
          ..add('flowClass', flowClass)
          ..add('matchedFeatures', matchedFeatures)
          ..add('severity', severity))
        .toString();
  }
}

class FlowPatternBuilder implements Builder<FlowPattern, FlowPatternBuilder> {
  _$FlowPattern? _$v;

  int? _breathNumber;
  int? get breathNumber => _$this._breathNumber;
  set breathNumber(int? breathNumber) => _$this._breathNumber = breathNumber;

  String? _className;
  String? get className => _$this._className;
  set className(String? className) => _$this._className = className;

  num? _confidence;
  num? get confidence => _$this._confidence;
  set confidence(num? confidence) => _$this._confidence = confidence;

  int? _flowClass;
  int? get flowClass => _$this._flowClass;
  set flowClass(int? flowClass) => _$this._flowClass = flowClass;

  JsonObject? _matchedFeatures;
  JsonObject? get matchedFeatures => _$this._matchedFeatures;
  set matchedFeatures(JsonObject? matchedFeatures) =>
      _$this._matchedFeatures = matchedFeatures;

  FlowSeverity? _severity;
  FlowSeverity? get severity => _$this._severity;
  set severity(FlowSeverity? severity) => _$this._severity = severity;

  FlowPatternBuilder() {
    FlowPattern._defaults(this);
  }

  FlowPatternBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _breathNumber = $v.breathNumber;
      _className = $v.className;
      _confidence = $v.confidence;
      _flowClass = $v.flowClass;
      _matchedFeatures = $v.matchedFeatures;
      _severity = $v.severity;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(FlowPattern other) {
    _$v = other as _$FlowPattern;
  }

  @override
  void update(void Function(FlowPatternBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  FlowPattern build() => _build();

  _$FlowPattern _build() {
    final _$result = _$v ??
        _$FlowPattern._(
          breathNumber: BuiltValueNullFieldError.checkNotNull(
              breathNumber, r'FlowPattern', 'breathNumber'),
          className: BuiltValueNullFieldError.checkNotNull(
              className, r'FlowPattern', 'className'),
          confidence: BuiltValueNullFieldError.checkNotNull(
              confidence, r'FlowPattern', 'confidence'),
          flowClass: BuiltValueNullFieldError.checkNotNull(
              flowClass, r'FlowPattern', 'flowClass'),
          matchedFeatures: BuiltValueNullFieldError.checkNotNull(
              matchedFeatures, r'FlowPattern', 'matchedFeatures'),
          severity: BuiltValueNullFieldError.checkNotNull(
              severity, r'FlowPattern', 'severity'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
