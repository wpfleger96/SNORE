// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'breath_trends_validation_report.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$BreathTrendsValidationReport extends BreathTrendsValidationReport {
  @override
  final BreathTrendsAggregateMetrics aggregate;
  @override
  final String dateRangeEnd;
  @override
  final String dateRangeStart;
  @override
  final String reportDate;
  @override
  final BuiltList<BreathTrendsSessionValidation> sessions;

  factory _$BreathTrendsValidationReport(
          [void Function(BreathTrendsValidationReportBuilder)? updates]) =>
      (BreathTrendsValidationReportBuilder()..update(updates))._build();

  _$BreathTrendsValidationReport._(
      {required this.aggregate,
      required this.dateRangeEnd,
      required this.dateRangeStart,
      required this.reportDate,
      required this.sessions})
      : super._();
  @override
  BreathTrendsValidationReport rebuild(
          void Function(BreathTrendsValidationReportBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  BreathTrendsValidationReportBuilder toBuilder() =>
      BreathTrendsValidationReportBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is BreathTrendsValidationReport &&
        aggregate == other.aggregate &&
        dateRangeEnd == other.dateRangeEnd &&
        dateRangeStart == other.dateRangeStart &&
        reportDate == other.reportDate &&
        sessions == other.sessions;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, aggregate.hashCode);
    _$hash = $jc(_$hash, dateRangeEnd.hashCode);
    _$hash = $jc(_$hash, dateRangeStart.hashCode);
    _$hash = $jc(_$hash, reportDate.hashCode);
    _$hash = $jc(_$hash, sessions.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'BreathTrendsValidationReport')
          ..add('aggregate', aggregate)
          ..add('dateRangeEnd', dateRangeEnd)
          ..add('dateRangeStart', dateRangeStart)
          ..add('reportDate', reportDate)
          ..add('sessions', sessions))
        .toString();
  }
}

class BreathTrendsValidationReportBuilder
    implements
        Builder<BreathTrendsValidationReport,
            BreathTrendsValidationReportBuilder> {
  _$BreathTrendsValidationReport? _$v;

  BreathTrendsAggregateMetricsBuilder? _aggregate;
  BreathTrendsAggregateMetricsBuilder get aggregate =>
      _$this._aggregate ??= BreathTrendsAggregateMetricsBuilder();
  set aggregate(BreathTrendsAggregateMetricsBuilder? aggregate) =>
      _$this._aggregate = aggregate;

  String? _dateRangeEnd;
  String? get dateRangeEnd => _$this._dateRangeEnd;
  set dateRangeEnd(String? dateRangeEnd) => _$this._dateRangeEnd = dateRangeEnd;

  String? _dateRangeStart;
  String? get dateRangeStart => _$this._dateRangeStart;
  set dateRangeStart(String? dateRangeStart) =>
      _$this._dateRangeStart = dateRangeStart;

  String? _reportDate;
  String? get reportDate => _$this._reportDate;
  set reportDate(String? reportDate) => _$this._reportDate = reportDate;

  ListBuilder<BreathTrendsSessionValidation>? _sessions;
  ListBuilder<BreathTrendsSessionValidation> get sessions =>
      _$this._sessions ??= ListBuilder<BreathTrendsSessionValidation>();
  set sessions(ListBuilder<BreathTrendsSessionValidation>? sessions) =>
      _$this._sessions = sessions;

  BreathTrendsValidationReportBuilder() {
    BreathTrendsValidationReport._defaults(this);
  }

  BreathTrendsValidationReportBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _aggregate = $v.aggregate.toBuilder();
      _dateRangeEnd = $v.dateRangeEnd;
      _dateRangeStart = $v.dateRangeStart;
      _reportDate = $v.reportDate;
      _sessions = $v.sessions.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(BreathTrendsValidationReport other) {
    _$v = other as _$BreathTrendsValidationReport;
  }

  @override
  void update(void Function(BreathTrendsValidationReportBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  BreathTrendsValidationReport build() => _build();

  _$BreathTrendsValidationReport _build() {
    _$BreathTrendsValidationReport _$result;
    try {
      _$result = _$v ??
          _$BreathTrendsValidationReport._(
            aggregate: aggregate.build(),
            dateRangeEnd: BuiltValueNullFieldError.checkNotNull(
                dateRangeEnd, r'BreathTrendsValidationReport', 'dateRangeEnd'),
            dateRangeStart: BuiltValueNullFieldError.checkNotNull(
                dateRangeStart,
                r'BreathTrendsValidationReport',
                'dateRangeStart'),
            reportDate: BuiltValueNullFieldError.checkNotNull(
                reportDate, r'BreathTrendsValidationReport', 'reportDate'),
            sessions: sessions.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'aggregate';
        aggregate.build();

        _$failedField = 'sessions';
        sessions.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'BreathTrendsValidationReport', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
