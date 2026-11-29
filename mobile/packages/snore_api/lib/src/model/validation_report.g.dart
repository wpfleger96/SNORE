// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'validation_report.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$ValidationReport extends ValidationReport {
  @override
  final AggregateMetrics aggregate;
  @override
  final String dateRangeEnd;
  @override
  final String dateRangeStart;
  @override
  final String reportDate;
  @override
  final BuiltList<SessionValidation> sessions;

  factory _$ValidationReport(
          [void Function(ValidationReportBuilder)? updates]) =>
      (ValidationReportBuilder()..update(updates))._build();

  _$ValidationReport._(
      {required this.aggregate,
      required this.dateRangeEnd,
      required this.dateRangeStart,
      required this.reportDate,
      required this.sessions})
      : super._();
  @override
  ValidationReport rebuild(void Function(ValidationReportBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  ValidationReportBuilder toBuilder() =>
      ValidationReportBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is ValidationReport &&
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
    return (newBuiltValueToStringHelper(r'ValidationReport')
          ..add('aggregate', aggregate)
          ..add('dateRangeEnd', dateRangeEnd)
          ..add('dateRangeStart', dateRangeStart)
          ..add('reportDate', reportDate)
          ..add('sessions', sessions))
        .toString();
  }
}

class ValidationReportBuilder
    implements Builder<ValidationReport, ValidationReportBuilder> {
  _$ValidationReport? _$v;

  AggregateMetricsBuilder? _aggregate;
  AggregateMetricsBuilder get aggregate =>
      _$this._aggregate ??= AggregateMetricsBuilder();
  set aggregate(AggregateMetricsBuilder? aggregate) =>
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

  ListBuilder<SessionValidation>? _sessions;
  ListBuilder<SessionValidation> get sessions =>
      _$this._sessions ??= ListBuilder<SessionValidation>();
  set sessions(ListBuilder<SessionValidation>? sessions) =>
      _$this._sessions = sessions;

  ValidationReportBuilder() {
    ValidationReport._defaults(this);
  }

  ValidationReportBuilder get _$this {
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
  void replace(ValidationReport other) {
    _$v = other as _$ValidationReport;
  }

  @override
  void update(void Function(ValidationReportBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  ValidationReport build() => _build();

  _$ValidationReport _build() {
    _$ValidationReport _$result;
    try {
      _$result = _$v ??
          _$ValidationReport._(
            aggregate: aggregate.build(),
            dateRangeEnd: BuiltValueNullFieldError.checkNotNull(
                dateRangeEnd, r'ValidationReport', 'dateRangeEnd'),
            dateRangeStart: BuiltValueNullFieldError.checkNotNull(
                dateRangeStart, r'ValidationReport', 'dateRangeStart'),
            reportDate: BuiltValueNullFieldError.checkNotNull(
                reportDate, r'ValidationReport', 'reportDate'),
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
            r'ValidationReport', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
