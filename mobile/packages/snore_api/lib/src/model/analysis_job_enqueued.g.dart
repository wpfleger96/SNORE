// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'analysis_job_enqueued.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$AnalysisJobEnqueued extends AnalysisJobEnqueued {
  @override
  final String jobId;
  @override
  final int sessionCount;

  factory _$AnalysisJobEnqueued(
          [void Function(AnalysisJobEnqueuedBuilder)? updates]) =>
      (AnalysisJobEnqueuedBuilder()..update(updates))._build();

  _$AnalysisJobEnqueued._({required this.jobId, required this.sessionCount})
      : super._();
  @override
  AnalysisJobEnqueued rebuild(
          void Function(AnalysisJobEnqueuedBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  AnalysisJobEnqueuedBuilder toBuilder() =>
      AnalysisJobEnqueuedBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is AnalysisJobEnqueued &&
        jobId == other.jobId &&
        sessionCount == other.sessionCount;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, jobId.hashCode);
    _$hash = $jc(_$hash, sessionCount.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'AnalysisJobEnqueued')
          ..add('jobId', jobId)
          ..add('sessionCount', sessionCount))
        .toString();
  }
}

class AnalysisJobEnqueuedBuilder
    implements Builder<AnalysisJobEnqueued, AnalysisJobEnqueuedBuilder> {
  _$AnalysisJobEnqueued? _$v;

  String? _jobId;
  String? get jobId => _$this._jobId;
  set jobId(String? jobId) => _$this._jobId = jobId;

  int? _sessionCount;
  int? get sessionCount => _$this._sessionCount;
  set sessionCount(int? sessionCount) => _$this._sessionCount = sessionCount;

  AnalysisJobEnqueuedBuilder() {
    AnalysisJobEnqueued._defaults(this);
  }

  AnalysisJobEnqueuedBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _jobId = $v.jobId;
      _sessionCount = $v.sessionCount;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(AnalysisJobEnqueued other) {
    _$v = other as _$AnalysisJobEnqueued;
  }

  @override
  void update(void Function(AnalysisJobEnqueuedBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  AnalysisJobEnqueued build() => _build();

  _$AnalysisJobEnqueued _build() {
    final _$result = _$v ??
        _$AnalysisJobEnqueued._(
          jobId: BuiltValueNullFieldError.checkNotNull(
              jobId, r'AnalysisJobEnqueued', 'jobId'),
          sessionCount: BuiltValueNullFieldError.checkNotNull(
              sessionCount, r'AnalysisJobEnqueued', 'sessionCount'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
