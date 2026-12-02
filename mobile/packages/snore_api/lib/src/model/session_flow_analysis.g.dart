// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'session_flow_analysis.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$SessionFlowAnalysis extends SessionFlowAnalysis {
  @override
  final num averageConfidence;
  @override
  final BuiltMap<String, int> classDistribution;
  @override
  final num flowLimitationIndex;
  @override
  final BuiltList<FlowPattern> patterns;
  @override
  final int totalBreaths;

  factory _$SessionFlowAnalysis(
          [void Function(SessionFlowAnalysisBuilder)? updates]) =>
      (SessionFlowAnalysisBuilder()..update(updates))._build();

  _$SessionFlowAnalysis._(
      {required this.averageConfidence,
      required this.classDistribution,
      required this.flowLimitationIndex,
      required this.patterns,
      required this.totalBreaths})
      : super._();
  @override
  SessionFlowAnalysis rebuild(
          void Function(SessionFlowAnalysisBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  SessionFlowAnalysisBuilder toBuilder() =>
      SessionFlowAnalysisBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is SessionFlowAnalysis &&
        averageConfidence == other.averageConfidence &&
        classDistribution == other.classDistribution &&
        flowLimitationIndex == other.flowLimitationIndex &&
        patterns == other.patterns &&
        totalBreaths == other.totalBreaths;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, averageConfidence.hashCode);
    _$hash = $jc(_$hash, classDistribution.hashCode);
    _$hash = $jc(_$hash, flowLimitationIndex.hashCode);
    _$hash = $jc(_$hash, patterns.hashCode);
    _$hash = $jc(_$hash, totalBreaths.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'SessionFlowAnalysis')
          ..add('averageConfidence', averageConfidence)
          ..add('classDistribution', classDistribution)
          ..add('flowLimitationIndex', flowLimitationIndex)
          ..add('patterns', patterns)
          ..add('totalBreaths', totalBreaths))
        .toString();
  }
}

class SessionFlowAnalysisBuilder
    implements Builder<SessionFlowAnalysis, SessionFlowAnalysisBuilder> {
  _$SessionFlowAnalysis? _$v;

  num? _averageConfidence;
  num? get averageConfidence => _$this._averageConfidence;
  set averageConfidence(num? averageConfidence) =>
      _$this._averageConfidence = averageConfidence;

  MapBuilder<String, int>? _classDistribution;
  MapBuilder<String, int> get classDistribution =>
      _$this._classDistribution ??= MapBuilder<String, int>();
  set classDistribution(MapBuilder<String, int>? classDistribution) =>
      _$this._classDistribution = classDistribution;

  num? _flowLimitationIndex;
  num? get flowLimitationIndex => _$this._flowLimitationIndex;
  set flowLimitationIndex(num? flowLimitationIndex) =>
      _$this._flowLimitationIndex = flowLimitationIndex;

  ListBuilder<FlowPattern>? _patterns;
  ListBuilder<FlowPattern> get patterns =>
      _$this._patterns ??= ListBuilder<FlowPattern>();
  set patterns(ListBuilder<FlowPattern>? patterns) =>
      _$this._patterns = patterns;

  int? _totalBreaths;
  int? get totalBreaths => _$this._totalBreaths;
  set totalBreaths(int? totalBreaths) => _$this._totalBreaths = totalBreaths;

  SessionFlowAnalysisBuilder() {
    SessionFlowAnalysis._defaults(this);
  }

  SessionFlowAnalysisBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _averageConfidence = $v.averageConfidence;
      _classDistribution = $v.classDistribution.toBuilder();
      _flowLimitationIndex = $v.flowLimitationIndex;
      _patterns = $v.patterns.toBuilder();
      _totalBreaths = $v.totalBreaths;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(SessionFlowAnalysis other) {
    _$v = other as _$SessionFlowAnalysis;
  }

  @override
  void update(void Function(SessionFlowAnalysisBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  SessionFlowAnalysis build() => _build();

  _$SessionFlowAnalysis _build() {
    _$SessionFlowAnalysis _$result;
    try {
      _$result = _$v ??
          _$SessionFlowAnalysis._(
            averageConfidence: BuiltValueNullFieldError.checkNotNull(
                averageConfidence, r'SessionFlowAnalysis', 'averageConfidence'),
            classDistribution: classDistribution.build(),
            flowLimitationIndex: BuiltValueNullFieldError.checkNotNull(
                flowLimitationIndex,
                r'SessionFlowAnalysis',
                'flowLimitationIndex'),
            patterns: patterns.build(),
            totalBreaths: BuiltValueNullFieldError.checkNotNull(
                totalBreaths, r'SessionFlowAnalysis', 'totalBreaths'),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'classDistribution';
        classDistribution.build();

        _$failedField = 'patterns';
        patterns.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'SessionFlowAnalysis', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
