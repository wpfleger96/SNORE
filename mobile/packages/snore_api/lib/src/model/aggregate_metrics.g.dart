// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'aggregate_metrics.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$AggregateMetrics extends AggregateMetrics {
  @override
  final num avgApneaF1;
  @override
  final num avgApneaPrecision;
  @override
  final num avgApneaSensitivity;
  @override
  final num avgHypopneaF1;
  @override
  final num avgHypopneaPrecision;
  @override
  final num avgHypopneaSensitivity;
  @override
  final BuiltList<int> lowSensitivitySessions;
  @override
  final int totalMachineEvents;
  @override
  final int totalProgrammaticEvents;
  @override
  final int totalSessions;

  factory _$AggregateMetrics(
          [void Function(AggregateMetricsBuilder)? updates]) =>
      (AggregateMetricsBuilder()..update(updates))._build();

  _$AggregateMetrics._(
      {required this.avgApneaF1,
      required this.avgApneaPrecision,
      required this.avgApneaSensitivity,
      required this.avgHypopneaF1,
      required this.avgHypopneaPrecision,
      required this.avgHypopneaSensitivity,
      required this.lowSensitivitySessions,
      required this.totalMachineEvents,
      required this.totalProgrammaticEvents,
      required this.totalSessions})
      : super._();
  @override
  AggregateMetrics rebuild(void Function(AggregateMetricsBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  AggregateMetricsBuilder toBuilder() =>
      AggregateMetricsBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is AggregateMetrics &&
        avgApneaF1 == other.avgApneaF1 &&
        avgApneaPrecision == other.avgApneaPrecision &&
        avgApneaSensitivity == other.avgApneaSensitivity &&
        avgHypopneaF1 == other.avgHypopneaF1 &&
        avgHypopneaPrecision == other.avgHypopneaPrecision &&
        avgHypopneaSensitivity == other.avgHypopneaSensitivity &&
        lowSensitivitySessions == other.lowSensitivitySessions &&
        totalMachineEvents == other.totalMachineEvents &&
        totalProgrammaticEvents == other.totalProgrammaticEvents &&
        totalSessions == other.totalSessions;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, avgApneaF1.hashCode);
    _$hash = $jc(_$hash, avgApneaPrecision.hashCode);
    _$hash = $jc(_$hash, avgApneaSensitivity.hashCode);
    _$hash = $jc(_$hash, avgHypopneaF1.hashCode);
    _$hash = $jc(_$hash, avgHypopneaPrecision.hashCode);
    _$hash = $jc(_$hash, avgHypopneaSensitivity.hashCode);
    _$hash = $jc(_$hash, lowSensitivitySessions.hashCode);
    _$hash = $jc(_$hash, totalMachineEvents.hashCode);
    _$hash = $jc(_$hash, totalProgrammaticEvents.hashCode);
    _$hash = $jc(_$hash, totalSessions.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'AggregateMetrics')
          ..add('avgApneaF1', avgApneaF1)
          ..add('avgApneaPrecision', avgApneaPrecision)
          ..add('avgApneaSensitivity', avgApneaSensitivity)
          ..add('avgHypopneaF1', avgHypopneaF1)
          ..add('avgHypopneaPrecision', avgHypopneaPrecision)
          ..add('avgHypopneaSensitivity', avgHypopneaSensitivity)
          ..add('lowSensitivitySessions', lowSensitivitySessions)
          ..add('totalMachineEvents', totalMachineEvents)
          ..add('totalProgrammaticEvents', totalProgrammaticEvents)
          ..add('totalSessions', totalSessions))
        .toString();
  }
}

class AggregateMetricsBuilder
    implements Builder<AggregateMetrics, AggregateMetricsBuilder> {
  _$AggregateMetrics? _$v;

  num? _avgApneaF1;
  num? get avgApneaF1 => _$this._avgApneaF1;
  set avgApneaF1(num? avgApneaF1) => _$this._avgApneaF1 = avgApneaF1;

  num? _avgApneaPrecision;
  num? get avgApneaPrecision => _$this._avgApneaPrecision;
  set avgApneaPrecision(num? avgApneaPrecision) =>
      _$this._avgApneaPrecision = avgApneaPrecision;

  num? _avgApneaSensitivity;
  num? get avgApneaSensitivity => _$this._avgApneaSensitivity;
  set avgApneaSensitivity(num? avgApneaSensitivity) =>
      _$this._avgApneaSensitivity = avgApneaSensitivity;

  num? _avgHypopneaF1;
  num? get avgHypopneaF1 => _$this._avgHypopneaF1;
  set avgHypopneaF1(num? avgHypopneaF1) =>
      _$this._avgHypopneaF1 = avgHypopneaF1;

  num? _avgHypopneaPrecision;
  num? get avgHypopneaPrecision => _$this._avgHypopneaPrecision;
  set avgHypopneaPrecision(num? avgHypopneaPrecision) =>
      _$this._avgHypopneaPrecision = avgHypopneaPrecision;

  num? _avgHypopneaSensitivity;
  num? get avgHypopneaSensitivity => _$this._avgHypopneaSensitivity;
  set avgHypopneaSensitivity(num? avgHypopneaSensitivity) =>
      _$this._avgHypopneaSensitivity = avgHypopneaSensitivity;

  ListBuilder<int>? _lowSensitivitySessions;
  ListBuilder<int> get lowSensitivitySessions =>
      _$this._lowSensitivitySessions ??= ListBuilder<int>();
  set lowSensitivitySessions(ListBuilder<int>? lowSensitivitySessions) =>
      _$this._lowSensitivitySessions = lowSensitivitySessions;

  int? _totalMachineEvents;
  int? get totalMachineEvents => _$this._totalMachineEvents;
  set totalMachineEvents(int? totalMachineEvents) =>
      _$this._totalMachineEvents = totalMachineEvents;

  int? _totalProgrammaticEvents;
  int? get totalProgrammaticEvents => _$this._totalProgrammaticEvents;
  set totalProgrammaticEvents(int? totalProgrammaticEvents) =>
      _$this._totalProgrammaticEvents = totalProgrammaticEvents;

  int? _totalSessions;
  int? get totalSessions => _$this._totalSessions;
  set totalSessions(int? totalSessions) =>
      _$this._totalSessions = totalSessions;

  AggregateMetricsBuilder() {
    AggregateMetrics._defaults(this);
  }

  AggregateMetricsBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _avgApneaF1 = $v.avgApneaF1;
      _avgApneaPrecision = $v.avgApneaPrecision;
      _avgApneaSensitivity = $v.avgApneaSensitivity;
      _avgHypopneaF1 = $v.avgHypopneaF1;
      _avgHypopneaPrecision = $v.avgHypopneaPrecision;
      _avgHypopneaSensitivity = $v.avgHypopneaSensitivity;
      _lowSensitivitySessions = $v.lowSensitivitySessions.toBuilder();
      _totalMachineEvents = $v.totalMachineEvents;
      _totalProgrammaticEvents = $v.totalProgrammaticEvents;
      _totalSessions = $v.totalSessions;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(AggregateMetrics other) {
    _$v = other as _$AggregateMetrics;
  }

  @override
  void update(void Function(AggregateMetricsBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  AggregateMetrics build() => _build();

  _$AggregateMetrics _build() {
    _$AggregateMetrics _$result;
    try {
      _$result = _$v ??
          _$AggregateMetrics._(
            avgApneaF1: BuiltValueNullFieldError.checkNotNull(
                avgApneaF1, r'AggregateMetrics', 'avgApneaF1'),
            avgApneaPrecision: BuiltValueNullFieldError.checkNotNull(
                avgApneaPrecision, r'AggregateMetrics', 'avgApneaPrecision'),
            avgApneaSensitivity: BuiltValueNullFieldError.checkNotNull(
                avgApneaSensitivity,
                r'AggregateMetrics',
                'avgApneaSensitivity'),
            avgHypopneaF1: BuiltValueNullFieldError.checkNotNull(
                avgHypopneaF1, r'AggregateMetrics', 'avgHypopneaF1'),
            avgHypopneaPrecision: BuiltValueNullFieldError.checkNotNull(
                avgHypopneaPrecision,
                r'AggregateMetrics',
                'avgHypopneaPrecision'),
            avgHypopneaSensitivity: BuiltValueNullFieldError.checkNotNull(
                avgHypopneaSensitivity,
                r'AggregateMetrics',
                'avgHypopneaSensitivity'),
            lowSensitivitySessions: lowSensitivitySessions.build(),
            totalMachineEvents: BuiltValueNullFieldError.checkNotNull(
                totalMachineEvents, r'AggregateMetrics', 'totalMachineEvents'),
            totalProgrammaticEvents: BuiltValueNullFieldError.checkNotNull(
                totalProgrammaticEvents,
                r'AggregateMetrics',
                'totalProgrammaticEvents'),
            totalSessions: BuiltValueNullFieldError.checkNotNull(
                totalSessions, r'AggregateMetrics', 'totalSessions'),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'lowSensitivitySessions';
        lowSensitivitySessions.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'AggregateMetrics', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
