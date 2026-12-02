// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'fl_validation_report.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$FlValidationReport extends FlValidationReport {
  @override
  final FlAggregateMetrics aggregate;
  @override
  final String dateRangeEnd;
  @override
  final String dateRangeStart;
  @override
  final String reportDate;
  @override
  final BuiltList<FlSessionValidation> sessions;

  factory _$FlValidationReport(
          [void Function(FlValidationReportBuilder)? updates]) =>
      (FlValidationReportBuilder()..update(updates))._build();

  _$FlValidationReport._(
      {required this.aggregate,
      required this.dateRangeEnd,
      required this.dateRangeStart,
      required this.reportDate,
      required this.sessions})
      : super._();
  @override
  FlValidationReport rebuild(
          void Function(FlValidationReportBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  FlValidationReportBuilder toBuilder() =>
      FlValidationReportBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is FlValidationReport &&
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
    return (newBuiltValueToStringHelper(r'FlValidationReport')
          ..add('aggregate', aggregate)
          ..add('dateRangeEnd', dateRangeEnd)
          ..add('dateRangeStart', dateRangeStart)
          ..add('reportDate', reportDate)
          ..add('sessions', sessions))
        .toString();
  }
}

class FlValidationReportBuilder
    implements Builder<FlValidationReport, FlValidationReportBuilder> {
  _$FlValidationReport? _$v;

  FlAggregateMetricsBuilder? _aggregate;
  FlAggregateMetricsBuilder get aggregate =>
      _$this._aggregate ??= FlAggregateMetricsBuilder();
  set aggregate(FlAggregateMetricsBuilder? aggregate) =>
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

  ListBuilder<FlSessionValidation>? _sessions;
  ListBuilder<FlSessionValidation> get sessions =>
      _$this._sessions ??= ListBuilder<FlSessionValidation>();
  set sessions(ListBuilder<FlSessionValidation>? sessions) =>
      _$this._sessions = sessions;

  FlValidationReportBuilder() {
    FlValidationReport._defaults(this);
  }

  FlValidationReportBuilder get _$this {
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
  void replace(FlValidationReport other) {
    _$v = other as _$FlValidationReport;
  }

  @override
  void update(void Function(FlValidationReportBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  FlValidationReport build() => _build();

  _$FlValidationReport _build() {
    _$FlValidationReport _$result;
    try {
      _$result = _$v ??
          _$FlValidationReport._(
            aggregate: aggregate.build(),
            dateRangeEnd: BuiltValueNullFieldError.checkNotNull(
                dateRangeEnd, r'FlValidationReport', 'dateRangeEnd'),
            dateRangeStart: BuiltValueNullFieldError.checkNotNull(
                dateRangeStart, r'FlValidationReport', 'dateRangeStart'),
            reportDate: BuiltValueNullFieldError.checkNotNull(
                reportDate, r'FlValidationReport', 'reportDate'),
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
            r'FlValidationReport', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
