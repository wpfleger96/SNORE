// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'analysis_result.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$AnalysisResult extends AnalysisResult {
  @override
  final JsonObject? csrDetection;
  @override
  final BuiltList<JsonObject?>? csrEpisodes;
  @override
  final SessionFlowAnalysis? flowAnalysis;
  @override
  final num? machineAhi;
  @override
  final BuiltList<AnalysisEvent> machineEvents;
  @override
  final num? machineRdi;
  @override
  final BuiltMap<String, ModeResult> modeResults;
  @override
  final JsonObject? periodicBreathing;
  @override
  final BuiltList<JsonObject>? periodicBreathingEpisodes;
  @override
  final int? pulseChangeCount;
  @override
  final num? pulseChangeIndex;
  @override
  final num sessionDurationHours;
  @override
  final int sessionId;
  @override
  final num? timestampEnd;
  @override
  final num? timestampStart;
  @override
  final int totalBreaths;

  factory _$AnalysisResult([void Function(AnalysisResultBuilder)? updates]) =>
      (AnalysisResultBuilder()..update(updates))._build();

  _$AnalysisResult._(
      {this.csrDetection,
      this.csrEpisodes,
      this.flowAnalysis,
      this.machineAhi,
      required this.machineEvents,
      this.machineRdi,
      required this.modeResults,
      this.periodicBreathing,
      this.periodicBreathingEpisodes,
      this.pulseChangeCount,
      this.pulseChangeIndex,
      required this.sessionDurationHours,
      required this.sessionId,
      this.timestampEnd,
      this.timestampStart,
      required this.totalBreaths})
      : super._();
  @override
  AnalysisResult rebuild(void Function(AnalysisResultBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  AnalysisResultBuilder toBuilder() => AnalysisResultBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is AnalysisResult &&
        csrDetection == other.csrDetection &&
        csrEpisodes == other.csrEpisodes &&
        flowAnalysis == other.flowAnalysis &&
        machineAhi == other.machineAhi &&
        machineEvents == other.machineEvents &&
        machineRdi == other.machineRdi &&
        modeResults == other.modeResults &&
        periodicBreathing == other.periodicBreathing &&
        periodicBreathingEpisodes == other.periodicBreathingEpisodes &&
        pulseChangeCount == other.pulseChangeCount &&
        pulseChangeIndex == other.pulseChangeIndex &&
        sessionDurationHours == other.sessionDurationHours &&
        sessionId == other.sessionId &&
        timestampEnd == other.timestampEnd &&
        timestampStart == other.timestampStart &&
        totalBreaths == other.totalBreaths;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, csrDetection.hashCode);
    _$hash = $jc(_$hash, csrEpisodes.hashCode);
    _$hash = $jc(_$hash, flowAnalysis.hashCode);
    _$hash = $jc(_$hash, machineAhi.hashCode);
    _$hash = $jc(_$hash, machineEvents.hashCode);
    _$hash = $jc(_$hash, machineRdi.hashCode);
    _$hash = $jc(_$hash, modeResults.hashCode);
    _$hash = $jc(_$hash, periodicBreathing.hashCode);
    _$hash = $jc(_$hash, periodicBreathingEpisodes.hashCode);
    _$hash = $jc(_$hash, pulseChangeCount.hashCode);
    _$hash = $jc(_$hash, pulseChangeIndex.hashCode);
    _$hash = $jc(_$hash, sessionDurationHours.hashCode);
    _$hash = $jc(_$hash, sessionId.hashCode);
    _$hash = $jc(_$hash, timestampEnd.hashCode);
    _$hash = $jc(_$hash, timestampStart.hashCode);
    _$hash = $jc(_$hash, totalBreaths.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'AnalysisResult')
          ..add('csrDetection', csrDetection)
          ..add('csrEpisodes', csrEpisodes)
          ..add('flowAnalysis', flowAnalysis)
          ..add('machineAhi', machineAhi)
          ..add('machineEvents', machineEvents)
          ..add('machineRdi', machineRdi)
          ..add('modeResults', modeResults)
          ..add('periodicBreathing', periodicBreathing)
          ..add('periodicBreathingEpisodes', periodicBreathingEpisodes)
          ..add('pulseChangeCount', pulseChangeCount)
          ..add('pulseChangeIndex', pulseChangeIndex)
          ..add('sessionDurationHours', sessionDurationHours)
          ..add('sessionId', sessionId)
          ..add('timestampEnd', timestampEnd)
          ..add('timestampStart', timestampStart)
          ..add('totalBreaths', totalBreaths))
        .toString();
  }
}

class AnalysisResultBuilder
    implements Builder<AnalysisResult, AnalysisResultBuilder> {
  _$AnalysisResult? _$v;

  JsonObject? _csrDetection;
  JsonObject? get csrDetection => _$this._csrDetection;
  set csrDetection(JsonObject? csrDetection) =>
      _$this._csrDetection = csrDetection;

  ListBuilder<JsonObject?>? _csrEpisodes;
  ListBuilder<JsonObject?> get csrEpisodes =>
      _$this._csrEpisodes ??= ListBuilder<JsonObject?>();
  set csrEpisodes(ListBuilder<JsonObject?>? csrEpisodes) =>
      _$this._csrEpisodes = csrEpisodes;

  SessionFlowAnalysisBuilder? _flowAnalysis;
  SessionFlowAnalysisBuilder get flowAnalysis =>
      _$this._flowAnalysis ??= SessionFlowAnalysisBuilder();
  set flowAnalysis(SessionFlowAnalysisBuilder? flowAnalysis) =>
      _$this._flowAnalysis = flowAnalysis;

  num? _machineAhi;
  num? get machineAhi => _$this._machineAhi;
  set machineAhi(num? machineAhi) => _$this._machineAhi = machineAhi;

  ListBuilder<AnalysisEvent>? _machineEvents;
  ListBuilder<AnalysisEvent> get machineEvents =>
      _$this._machineEvents ??= ListBuilder<AnalysisEvent>();
  set machineEvents(ListBuilder<AnalysisEvent>? machineEvents) =>
      _$this._machineEvents = machineEvents;

  num? _machineRdi;
  num? get machineRdi => _$this._machineRdi;
  set machineRdi(num? machineRdi) => _$this._machineRdi = machineRdi;

  MapBuilder<String, ModeResult>? _modeResults;
  MapBuilder<String, ModeResult> get modeResults =>
      _$this._modeResults ??= MapBuilder<String, ModeResult>();
  set modeResults(MapBuilder<String, ModeResult>? modeResults) =>
      _$this._modeResults = modeResults;

  JsonObject? _periodicBreathing;
  JsonObject? get periodicBreathing => _$this._periodicBreathing;
  set periodicBreathing(JsonObject? periodicBreathing) =>
      _$this._periodicBreathing = periodicBreathing;

  ListBuilder<JsonObject>? _periodicBreathingEpisodes;
  ListBuilder<JsonObject> get periodicBreathingEpisodes =>
      _$this._periodicBreathingEpisodes ??= ListBuilder<JsonObject>();
  set periodicBreathingEpisodes(
          ListBuilder<JsonObject>? periodicBreathingEpisodes) =>
      _$this._periodicBreathingEpisodes = periodicBreathingEpisodes;

  int? _pulseChangeCount;
  int? get pulseChangeCount => _$this._pulseChangeCount;
  set pulseChangeCount(int? pulseChangeCount) =>
      _$this._pulseChangeCount = pulseChangeCount;

  num? _pulseChangeIndex;
  num? get pulseChangeIndex => _$this._pulseChangeIndex;
  set pulseChangeIndex(num? pulseChangeIndex) =>
      _$this._pulseChangeIndex = pulseChangeIndex;

  num? _sessionDurationHours;
  num? get sessionDurationHours => _$this._sessionDurationHours;
  set sessionDurationHours(num? sessionDurationHours) =>
      _$this._sessionDurationHours = sessionDurationHours;

  int? _sessionId;
  int? get sessionId => _$this._sessionId;
  set sessionId(int? sessionId) => _$this._sessionId = sessionId;

  num? _timestampEnd;
  num? get timestampEnd => _$this._timestampEnd;
  set timestampEnd(num? timestampEnd) => _$this._timestampEnd = timestampEnd;

  num? _timestampStart;
  num? get timestampStart => _$this._timestampStart;
  set timestampStart(num? timestampStart) =>
      _$this._timestampStart = timestampStart;

  int? _totalBreaths;
  int? get totalBreaths => _$this._totalBreaths;
  set totalBreaths(int? totalBreaths) => _$this._totalBreaths = totalBreaths;

  AnalysisResultBuilder() {
    AnalysisResult._defaults(this);
  }

  AnalysisResultBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _csrDetection = $v.csrDetection;
      _csrEpisodes = $v.csrEpisodes?.toBuilder();
      _flowAnalysis = $v.flowAnalysis?.toBuilder();
      _machineAhi = $v.machineAhi;
      _machineEvents = $v.machineEvents.toBuilder();
      _machineRdi = $v.machineRdi;
      _modeResults = $v.modeResults.toBuilder();
      _periodicBreathing = $v.periodicBreathing;
      _periodicBreathingEpisodes = $v.periodicBreathingEpisodes?.toBuilder();
      _pulseChangeCount = $v.pulseChangeCount;
      _pulseChangeIndex = $v.pulseChangeIndex;
      _sessionDurationHours = $v.sessionDurationHours;
      _sessionId = $v.sessionId;
      _timestampEnd = $v.timestampEnd;
      _timestampStart = $v.timestampStart;
      _totalBreaths = $v.totalBreaths;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(AnalysisResult other) {
    _$v = other as _$AnalysisResult;
  }

  @override
  void update(void Function(AnalysisResultBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  AnalysisResult build() => _build();

  _$AnalysisResult _build() {
    _$AnalysisResult _$result;
    try {
      _$result = _$v ??
          _$AnalysisResult._(
            csrDetection: csrDetection,
            csrEpisodes: _csrEpisodes?.build(),
            flowAnalysis: _flowAnalysis?.build(),
            machineAhi: machineAhi,
            machineEvents: machineEvents.build(),
            machineRdi: machineRdi,
            modeResults: modeResults.build(),
            periodicBreathing: periodicBreathing,
            periodicBreathingEpisodes: _periodicBreathingEpisodes?.build(),
            pulseChangeCount: pulseChangeCount,
            pulseChangeIndex: pulseChangeIndex,
            sessionDurationHours: BuiltValueNullFieldError.checkNotNull(
                sessionDurationHours,
                r'AnalysisResult',
                'sessionDurationHours'),
            sessionId: BuiltValueNullFieldError.checkNotNull(
                sessionId, r'AnalysisResult', 'sessionId'),
            timestampEnd: timestampEnd,
            timestampStart: timestampStart,
            totalBreaths: BuiltValueNullFieldError.checkNotNull(
                totalBreaths, r'AnalysisResult', 'totalBreaths'),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'csrEpisodes';
        _csrEpisodes?.build();
        _$failedField = 'flowAnalysis';
        _flowAnalysis?.build();

        _$failedField = 'machineEvents';
        machineEvents.build();

        _$failedField = 'modeResults';
        modeResults.build();

        _$failedField = 'periodicBreathingEpisodes';
        _periodicBreathingEpisodes?.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'AnalysisResult', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
