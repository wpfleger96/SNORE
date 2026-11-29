// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'pipeline_jobs_list_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$PipelineJobsListResponse extends PipelineJobsListResponse {
  @override
  final BuiltList<PipelineJobStatus> jobs;

  factory _$PipelineJobsListResponse(
          [void Function(PipelineJobsListResponseBuilder)? updates]) =>
      (PipelineJobsListResponseBuilder()..update(updates))._build();

  _$PipelineJobsListResponse._({required this.jobs}) : super._();
  @override
  PipelineJobsListResponse rebuild(
          void Function(PipelineJobsListResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  PipelineJobsListResponseBuilder toBuilder() =>
      PipelineJobsListResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is PipelineJobsListResponse && jobs == other.jobs;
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
    return (newBuiltValueToStringHelper(r'PipelineJobsListResponse')
          ..add('jobs', jobs))
        .toString();
  }
}

class PipelineJobsListResponseBuilder
    implements
        Builder<PipelineJobsListResponse, PipelineJobsListResponseBuilder> {
  _$PipelineJobsListResponse? _$v;

  ListBuilder<PipelineJobStatus>? _jobs;
  ListBuilder<PipelineJobStatus> get jobs =>
      _$this._jobs ??= ListBuilder<PipelineJobStatus>();
  set jobs(ListBuilder<PipelineJobStatus>? jobs) => _$this._jobs = jobs;

  PipelineJobsListResponseBuilder() {
    PipelineJobsListResponse._defaults(this);
  }

  PipelineJobsListResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _jobs = $v.jobs.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(PipelineJobsListResponse other) {
    _$v = other as _$PipelineJobsListResponse;
  }

  @override
  void update(void Function(PipelineJobsListResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  PipelineJobsListResponse build() => _build();

  _$PipelineJobsListResponse _build() {
    _$PipelineJobsListResponse _$result;
    try {
      _$result = _$v ??
          _$PipelineJobsListResponse._(
            jobs: jobs.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'jobs';
        jobs.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'PipelineJobsListResponse', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
