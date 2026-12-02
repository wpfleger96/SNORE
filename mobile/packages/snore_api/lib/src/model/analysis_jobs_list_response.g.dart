// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'analysis_jobs_list_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$AnalysisJobsListResponse extends AnalysisJobsListResponse {
  @override
  final BuiltList<AnalysisJobStatus> jobs;

  factory _$AnalysisJobsListResponse(
          [void Function(AnalysisJobsListResponseBuilder)? updates]) =>
      (AnalysisJobsListResponseBuilder()..update(updates))._build();

  _$AnalysisJobsListResponse._({required this.jobs}) : super._();
  @override
  AnalysisJobsListResponse rebuild(
          void Function(AnalysisJobsListResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  AnalysisJobsListResponseBuilder toBuilder() =>
      AnalysisJobsListResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is AnalysisJobsListResponse && jobs == other.jobs;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, jobs.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'AnalysisJobsListResponse')
          ..add('jobs', jobs))
        .toString();
  }
}

class AnalysisJobsListResponseBuilder
    implements
        Builder<AnalysisJobsListResponse, AnalysisJobsListResponseBuilder> {
  _$AnalysisJobsListResponse? _$v;

  ListBuilder<AnalysisJobStatus>? _jobs;
  ListBuilder<AnalysisJobStatus> get jobs =>
      _$this._jobs ??= ListBuilder<AnalysisJobStatus>();
  set jobs(ListBuilder<AnalysisJobStatus>? jobs) => _$this._jobs = jobs;

  AnalysisJobsListResponseBuilder() {
    AnalysisJobsListResponse._defaults(this);
  }

  AnalysisJobsListResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _jobs = $v.jobs.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(AnalysisJobsListResponse other) {
    _$v = other as _$AnalysisJobsListResponse;
  }

  @override
  void update(void Function(AnalysisJobsListResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  AnalysisJobsListResponse build() => _build();

  _$AnalysisJobsListResponse _build() {
    _$AnalysisJobsListResponse _$result;
    try {
      _$result = _$v ??
          _$AnalysisJobsListResponse._(
            jobs: jobs.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'jobs';
        jobs.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'AnalysisJobsListResponse', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
