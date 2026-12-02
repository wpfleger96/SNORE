// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'linked_analysis_summary.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$LinkedAnalysisSummary extends LinkedAnalysisSummary {
  @override
  final String? errorMessage;
  @override
  final String jobId;
  @override
  final int progressCompleted;
  @override
  final int progressTotal;
  @override
  final String state;

  factory _$LinkedAnalysisSummary(
          [void Function(LinkedAnalysisSummaryBuilder)? updates]) =>
      (LinkedAnalysisSummaryBuilder()..update(updates))._build();

  _$LinkedAnalysisSummary._(
      {this.errorMessage,
      required this.jobId,
      required this.progressCompleted,
      required this.progressTotal,
      required this.state})
      : super._();
  @override
  LinkedAnalysisSummary rebuild(
          void Function(LinkedAnalysisSummaryBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  LinkedAnalysisSummaryBuilder toBuilder() =>
      LinkedAnalysisSummaryBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is LinkedAnalysisSummary &&
        errorMessage == other.errorMessage &&
        jobId == other.jobId &&
        progressCompleted == other.progressCompleted &&
        progressTotal == other.progressTotal &&
        state == other.state;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, errorMessage.hashCode);
    _$hash = $jc(_$hash, jobId.hashCode);
    _$hash = $jc(_$hash, progressCompleted.hashCode);
    _$hash = $jc(_$hash, progressTotal.hashCode);
    _$hash = $jc(_$hash, state.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'LinkedAnalysisSummary')
          ..add('errorMessage', errorMessage)
          ..add('jobId', jobId)
          ..add('progressCompleted', progressCompleted)
          ..add('progressTotal', progressTotal)
          ..add('state', state))
        .toString();
  }
}

class LinkedAnalysisSummaryBuilder
    implements Builder<LinkedAnalysisSummary, LinkedAnalysisSummaryBuilder> {
  _$LinkedAnalysisSummary? _$v;

  String? _errorMessage;
  String? get errorMessage => _$this._errorMessage;
  set errorMessage(String? errorMessage) => _$this._errorMessage = errorMessage;

  String? _jobId;
  String? get jobId => _$this._jobId;
  set jobId(String? jobId) => _$this._jobId = jobId;

  int? _progressCompleted;
  int? get progressCompleted => _$this._progressCompleted;
  set progressCompleted(int? progressCompleted) =>
      _$this._progressCompleted = progressCompleted;

  int? _progressTotal;
  int? get progressTotal => _$this._progressTotal;
  set progressTotal(int? progressTotal) =>
      _$this._progressTotal = progressTotal;

  String? _state;
  String? get state => _$this._state;
  set state(String? state) => _$this._state = state;

  LinkedAnalysisSummaryBuilder() {
    LinkedAnalysisSummary._defaults(this);
  }

  LinkedAnalysisSummaryBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _errorMessage = $v.errorMessage;
      _jobId = $v.jobId;
      _progressCompleted = $v.progressCompleted;
      _progressTotal = $v.progressTotal;
      _state = $v.state;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(LinkedAnalysisSummary other) {
    _$v = other as _$LinkedAnalysisSummary;
  }

  @override
  void update(void Function(LinkedAnalysisSummaryBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  LinkedAnalysisSummary build() => _build();

  _$LinkedAnalysisSummary _build() {
    final _$result = _$v ??
        _$LinkedAnalysisSummary._(
          errorMessage: errorMessage,
          jobId: BuiltValueNullFieldError.checkNotNull(
              jobId, r'LinkedAnalysisSummary', 'jobId'),
          progressCompleted: BuiltValueNullFieldError.checkNotNull(
              progressCompleted, r'LinkedAnalysisSummary', 'progressCompleted'),
          progressTotal: BuiltValueNullFieldError.checkNotNull(
              progressTotal, r'LinkedAnalysisSummary', 'progressTotal'),
          state: BuiltValueNullFieldError.checkNotNull(
              state, r'LinkedAnalysisSummary', 'state'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
