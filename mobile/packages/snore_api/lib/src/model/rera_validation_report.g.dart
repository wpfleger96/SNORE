// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'rera_validation_report.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$ReraValidationReport extends ReraValidationReport {
  @override
  final ReraAggregateMetrics aggregate;
  @override
  final String dateRangeEnd;
  @override
  final String dateRangeStart;
  @override
  final String reportDate;
  @override
  final BuiltList<ReraSessionValidation> sessions;

  factory _$ReraValidationReport(
          [void Function(ReraValidationReportBuilder)? updates]) =>
      (ReraValidationReportBuilder()..update(updates))._build();

  _$ReraValidationReport._(
      {required this.aggregate,
      required this.dateRangeEnd,
      required this.dateRangeStart,
      required this.reportDate,
      required this.sessions})
      : super._();
  @override
  ReraValidationReport rebuild(
          void Function(ReraValidationReportBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  ReraValidationReportBuilder toBuilder() =>
      ReraValidationReportBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is ReraValidationReport &&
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
    return (newBuiltValueToStringHelper(r'ReraValidationReport')
          ..add('aggregate', aggregate)
          ..add('dateRangeEnd', dateRangeEnd)
          ..add('dateRangeStart', dateRangeStart)
          ..add('reportDate', reportDate)
          ..add('sessions', sessions))
        .toString();
  }
}

class ReraValidationReportBuilder
    implements Builder<ReraValidationReport, ReraValidationReportBuilder> {
  _$ReraValidationReport? _$v;

  ReraAggregateMetricsBuilder? _aggregate;
  ReraAggregateMetricsBuilder get aggregate =>
      _$this._aggregate ??= ReraAggregateMetricsBuilder();
  set aggregate(ReraAggregateMetricsBuilder? aggregate) =>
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

  ListBuilder<ReraSessionValidation>? _sessions;
  ListBuilder<ReraSessionValidation> get sessions =>
      _$this._sessions ??= ListBuilder<ReraSessionValidation>();
  set sessions(ListBuilder<ReraSessionValidation>? sessions) =>
      _$this._sessions = sessions;

  ReraValidationReportBuilder() {
    ReraValidationReport._defaults(this);
  }

  ReraValidationReportBuilder get _$this {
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
  void replace(ReraValidationReport other) {
    _$v = other as _$ReraValidationReport;
  }

  @override
  void update(void Function(ReraValidationReportBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  ReraValidationReport build() => _build();

  _$ReraValidationReport _build() {
    _$ReraValidationReport _$result;
    try {
      _$result = _$v ??
          _$ReraValidationReport._(
            aggregate: aggregate.build(),
            dateRangeEnd: BuiltValueNullFieldError.checkNotNull(
                dateRangeEnd, r'ReraValidationReport', 'dateRangeEnd'),
            dateRangeStart: BuiltValueNullFieldError.checkNotNull(
                dateRangeStart, r'ReraValidationReport', 'dateRangeStart'),
            reportDate: BuiltValueNullFieldError.checkNotNull(
                reportDate, r'ReraValidationReport', 'reportDate'),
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
            r'ReraValidationReport', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
