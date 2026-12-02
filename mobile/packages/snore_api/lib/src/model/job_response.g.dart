// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'job_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$JobResponse extends JobResponse {
  @override
  final String jobId;

  factory _$JobResponse([void Function(JobResponseBuilder)? updates]) =>
      (JobResponseBuilder()..update(updates))._build();

  _$JobResponse._({required this.jobId}) : super._();
  @override
  JobResponse rebuild(void Function(JobResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  JobResponseBuilder toBuilder() => JobResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is JobResponse && jobId == other.jobId;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, jobId.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'JobResponse')..add('jobId', jobId))
        .toString();
  }
}

class JobResponseBuilder implements Builder<JobResponse, JobResponseBuilder> {
  _$JobResponse? _$v;

  String? _jobId;
  String? get jobId => _$this._jobId;
  set jobId(String? jobId) => _$this._jobId = jobId;

  JobResponseBuilder() {
    JobResponse._defaults(this);
  }

  JobResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _jobId = $v.jobId;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(JobResponse other) {
    _$v = other as _$JobResponse;
  }

  @override
  void update(void Function(JobResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  JobResponse build() => _build();

  _$JobResponse _build() {
    final _$result = _$v ??
        _$JobResponse._(
          jobId: BuiltValueNullFieldError.checkNotNull(
              jobId, r'JobResponse', 'jobId'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
