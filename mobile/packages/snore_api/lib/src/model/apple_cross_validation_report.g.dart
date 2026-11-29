// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'apple_cross_validation_report.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$AppleCrossValidationReport extends AppleCrossValidationReport {
  @override
  final AppleCrossAggregate aggregate;
  @override
  final String dateRangeEnd;
  @override
  final String dateRangeStart;
  @override
  final BuiltList<AppleCrossNightRecord> nights;
  @override
  final String reportDate;

  factory _$AppleCrossValidationReport(
          [void Function(AppleCrossValidationReportBuilder)? updates]) =>
      (AppleCrossValidationReportBuilder()..update(updates))._build();

  _$AppleCrossValidationReport._(
      {required this.aggregate,
      required this.dateRangeEnd,
      required this.dateRangeStart,
      required this.nights,
      required this.reportDate})
      : super._();
  @override
  AppleCrossValidationReport rebuild(
          void Function(AppleCrossValidationReportBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  AppleCrossValidationReportBuilder toBuilder() =>
      AppleCrossValidationReportBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is AppleCrossValidationReport &&
        aggregate == other.aggregate &&
        dateRangeEnd == other.dateRangeEnd &&
        dateRangeStart == other.dateRangeStart &&
        nights == other.nights &&
        reportDate == other.reportDate;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, aggregate.hashCode);
    _$hash = $jc(_$hash, dateRangeEnd.hashCode);
    _$hash = $jc(_$hash, dateRangeStart.hashCode);
    _$hash = $jc(_$hash, nights.hashCode);
    _$hash = $jc(_$hash, reportDate.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'AppleCrossValidationReport')
          ..add('aggregate', aggregate)
          ..add('dateRangeEnd', dateRangeEnd)
          ..add('dateRangeStart', dateRangeStart)
          ..add('nights', nights)
          ..add('reportDate', reportDate))
        .toString();
  }
}

class AppleCrossValidationReportBuilder
    implements
        Builder<AppleCrossValidationReport, AppleCrossValidationReportBuilder> {
  _$AppleCrossValidationReport? _$v;

  AppleCrossAggregateBuilder? _aggregate;
  AppleCrossAggregateBuilder get aggregate =>
      _$this._aggregate ??= AppleCrossAggregateBuilder();
  set aggregate(AppleCrossAggregateBuilder? aggregate) =>
      _$this._aggregate = aggregate;

  String? _dateRangeEnd;
  String? get dateRangeEnd => _$this._dateRangeEnd;
  set dateRangeEnd(String? dateRangeEnd) => _$this._dateRangeEnd = dateRangeEnd;

  String? _dateRangeStart;
  String? get dateRangeStart => _$this._dateRangeStart;
  set dateRangeStart(String? dateRangeStart) =>
      _$this._dateRangeStart = dateRangeStart;

  ListBuilder<AppleCrossNightRecord>? _nights;
  ListBuilder<AppleCrossNightRecord> get nights =>
      _$this._nights ??= ListBuilder<AppleCrossNightRecord>();
  set nights(ListBuilder<AppleCrossNightRecord>? nights) =>
      _$this._nights = nights;

  String? _reportDate;
  String? get reportDate => _$this._reportDate;
  set reportDate(String? reportDate) => _$this._reportDate = reportDate;

  AppleCrossValidationReportBuilder() {
    AppleCrossValidationReport._defaults(this);
  }

  AppleCrossValidationReportBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _aggregate = $v.aggregate.toBuilder();
      _dateRangeEnd = $v.dateRangeEnd;
      _dateRangeStart = $v.dateRangeStart;
      _nights = $v.nights.toBuilder();
      _reportDate = $v.reportDate;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(AppleCrossValidationReport other) {
    _$v = other as _$AppleCrossValidationReport;
  }

  @override
  void update(void Function(AppleCrossValidationReportBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  AppleCrossValidationReport build() => _build();

  _$AppleCrossValidationReport _build() {
    _$AppleCrossValidationReport _$result;
    try {
      _$result = _$v ??
          _$AppleCrossValidationReport._(
            aggregate: aggregate.build(),
            dateRangeEnd: BuiltValueNullFieldError.checkNotNull(
                dateRangeEnd, r'AppleCrossValidationReport', 'dateRangeEnd'),
            dateRangeStart: BuiltValueNullFieldError.checkNotNull(
                dateRangeStart,
                r'AppleCrossValidationReport',
                'dateRangeStart'),
            nights: nights.build(),
            reportDate: BuiltValueNullFieldError.checkNotNull(
                reportDate, r'AppleCrossValidationReport', 'reportDate'),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'aggregate';
        aggregate.build();

        _$failedField = 'nights';
        nights.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'AppleCrossValidationReport', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
