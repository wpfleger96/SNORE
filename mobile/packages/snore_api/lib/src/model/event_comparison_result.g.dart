// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'event_comparison_result.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$EventComparisonResult extends EventComparisonResult {
  @override
  final BuiltList<EventComparisonDetail>? falseNegatives;
  @override
  final BuiltList<EventComparisonDetail>? falsePositivesApnea;
  @override
  final BuiltList<EventComparisonDetail>? falsePositivesHypopnea;
  @override
  final BuiltList<EventComparisonDetail>? falsePositivesRera;
  @override
  final int machineEventCount;
  @override
  final int matchedEvents;
  @override
  final String mode;
  @override
  final int programmaticEventCount;
  @override
  final int sessionId;

  factory _$EventComparisonResult(
          [void Function(EventComparisonResultBuilder)? updates]) =>
      (EventComparisonResultBuilder()..update(updates))._build();

  _$EventComparisonResult._(
      {this.falseNegatives,
      this.falsePositivesApnea,
      this.falsePositivesHypopnea,
      this.falsePositivesRera,
      required this.machineEventCount,
      required this.matchedEvents,
      required this.mode,
      required this.programmaticEventCount,
      required this.sessionId})
      : super._();
  @override
  EventComparisonResult rebuild(
          void Function(EventComparisonResultBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  EventComparisonResultBuilder toBuilder() =>
      EventComparisonResultBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is EventComparisonResult &&
        falseNegatives == other.falseNegatives &&
        falsePositivesApnea == other.falsePositivesApnea &&
        falsePositivesHypopnea == other.falsePositivesHypopnea &&
        falsePositivesRera == other.falsePositivesRera &&
        machineEventCount == other.machineEventCount &&
        matchedEvents == other.matchedEvents &&
        mode == other.mode &&
        programmaticEventCount == other.programmaticEventCount &&
        sessionId == other.sessionId;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, falseNegatives.hashCode);
    _$hash = $jc(_$hash, falsePositivesApnea.hashCode);
    _$hash = $jc(_$hash, falsePositivesHypopnea.hashCode);
    _$hash = $jc(_$hash, falsePositivesRera.hashCode);
    _$hash = $jc(_$hash, machineEventCount.hashCode);
    _$hash = $jc(_$hash, matchedEvents.hashCode);
    _$hash = $jc(_$hash, mode.hashCode);
    _$hash = $jc(_$hash, programmaticEventCount.hashCode);
    _$hash = $jc(_$hash, sessionId.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'EventComparisonResult')
          ..add('falseNegatives', falseNegatives)
          ..add('falsePositivesApnea', falsePositivesApnea)
          ..add('falsePositivesHypopnea', falsePositivesHypopnea)
          ..add('falsePositivesRera', falsePositivesRera)
          ..add('machineEventCount', machineEventCount)
          ..add('matchedEvents', matchedEvents)
          ..add('mode', mode)
          ..add('programmaticEventCount', programmaticEventCount)
          ..add('sessionId', sessionId))
        .toString();
  }
}

class EventComparisonResultBuilder
    implements Builder<EventComparisonResult, EventComparisonResultBuilder> {
  _$EventComparisonResult? _$v;

  ListBuilder<EventComparisonDetail>? _falseNegatives;
  ListBuilder<EventComparisonDetail> get falseNegatives =>
      _$this._falseNegatives ??= ListBuilder<EventComparisonDetail>();
  set falseNegatives(ListBuilder<EventComparisonDetail>? falseNegatives) =>
      _$this._falseNegatives = falseNegatives;

  ListBuilder<EventComparisonDetail>? _falsePositivesApnea;
  ListBuilder<EventComparisonDetail> get falsePositivesApnea =>
      _$this._falsePositivesApnea ??= ListBuilder<EventComparisonDetail>();
  set falsePositivesApnea(
          ListBuilder<EventComparisonDetail>? falsePositivesApnea) =>
      _$this._falsePositivesApnea = falsePositivesApnea;

  ListBuilder<EventComparisonDetail>? _falsePositivesHypopnea;
  ListBuilder<EventComparisonDetail> get falsePositivesHypopnea =>
      _$this._falsePositivesHypopnea ??= ListBuilder<EventComparisonDetail>();
  set falsePositivesHypopnea(
          ListBuilder<EventComparisonDetail>? falsePositivesHypopnea) =>
      _$this._falsePositivesHypopnea = falsePositivesHypopnea;

  ListBuilder<EventComparisonDetail>? _falsePositivesRera;
  ListBuilder<EventComparisonDetail> get falsePositivesRera =>
      _$this._falsePositivesRera ??= ListBuilder<EventComparisonDetail>();
  set falsePositivesRera(
          ListBuilder<EventComparisonDetail>? falsePositivesRera) =>
      _$this._falsePositivesRera = falsePositivesRera;

  int? _machineEventCount;
  int? get machineEventCount => _$this._machineEventCount;
  set machineEventCount(int? machineEventCount) =>
      _$this._machineEventCount = machineEventCount;

  int? _matchedEvents;
  int? get matchedEvents => _$this._matchedEvents;
  set matchedEvents(int? matchedEvents) =>
      _$this._matchedEvents = matchedEvents;

  String? _mode;
  String? get mode => _$this._mode;
  set mode(String? mode) => _$this._mode = mode;

  int? _programmaticEventCount;
  int? get programmaticEventCount => _$this._programmaticEventCount;
  set programmaticEventCount(int? programmaticEventCount) =>
      _$this._programmaticEventCount = programmaticEventCount;

  int? _sessionId;
  int? get sessionId => _$this._sessionId;
  set sessionId(int? sessionId) => _$this._sessionId = sessionId;

  EventComparisonResultBuilder() {
    EventComparisonResult._defaults(this);
  }

  EventComparisonResultBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _falseNegatives = $v.falseNegatives?.toBuilder();
      _falsePositivesApnea = $v.falsePositivesApnea?.toBuilder();
      _falsePositivesHypopnea = $v.falsePositivesHypopnea?.toBuilder();
      _falsePositivesRera = $v.falsePositivesRera?.toBuilder();
      _machineEventCount = $v.machineEventCount;
      _matchedEvents = $v.matchedEvents;
      _mode = $v.mode;
      _programmaticEventCount = $v.programmaticEventCount;
      _sessionId = $v.sessionId;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(EventComparisonResult other) {
    _$v = other as _$EventComparisonResult;
  }

  @override
  void update(void Function(EventComparisonResultBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  EventComparisonResult build() => _build();

  _$EventComparisonResult _build() {
    _$EventComparisonResult _$result;
    try {
      _$result = _$v ??
          _$EventComparisonResult._(
            falseNegatives: _falseNegatives?.build(),
            falsePositivesApnea: _falsePositivesApnea?.build(),
            falsePositivesHypopnea: _falsePositivesHypopnea?.build(),
            falsePositivesRera: _falsePositivesRera?.build(),
            machineEventCount: BuiltValueNullFieldError.checkNotNull(
                machineEventCount,
                r'EventComparisonResult',
                'machineEventCount'),
            matchedEvents: BuiltValueNullFieldError.checkNotNull(
                matchedEvents, r'EventComparisonResult', 'matchedEvents'),
            mode: BuiltValueNullFieldError.checkNotNull(
                mode, r'EventComparisonResult', 'mode'),
            programmaticEventCount: BuiltValueNullFieldError.checkNotNull(
                programmaticEventCount,
                r'EventComparisonResult',
                'programmaticEventCount'),
            sessionId: BuiltValueNullFieldError.checkNotNull(
                sessionId, r'EventComparisonResult', 'sessionId'),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'falseNegatives';
        _falseNegatives?.build();
        _$failedField = 'falsePositivesApnea';
        _falsePositivesApnea?.build();
        _$failedField = 'falsePositivesHypopnea';
        _falsePositivesHypopnea?.build();
        _$failedField = 'falsePositivesRera';
        _falsePositivesRera?.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'EventComparisonResult', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
