// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'analysis_delete_preview.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$AnalysisDeletePreview extends AnalysisDeletePreview {
  @override
  final int patternsCount;
  @override
  final int recordsToDelete;
  @override
  final BuiltList<AnalysisSessionDetail>? sessionDetails;
  @override
  final int sessionsWithAnalysis;
  @override
  final int totalAnalysisRecords;

  factory _$AnalysisDeletePreview(
          [void Function(AnalysisDeletePreviewBuilder)? updates]) =>
      (AnalysisDeletePreviewBuilder()..update(updates))._build();

  _$AnalysisDeletePreview._(
      {required this.patternsCount,
      required this.recordsToDelete,
      this.sessionDetails,
      required this.sessionsWithAnalysis,
      required this.totalAnalysisRecords})
      : super._();
  @override
  AnalysisDeletePreview rebuild(
          void Function(AnalysisDeletePreviewBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  AnalysisDeletePreviewBuilder toBuilder() =>
      AnalysisDeletePreviewBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is AnalysisDeletePreview &&
        patternsCount == other.patternsCount &&
        recordsToDelete == other.recordsToDelete &&
        sessionDetails == other.sessionDetails &&
        sessionsWithAnalysis == other.sessionsWithAnalysis &&
        totalAnalysisRecords == other.totalAnalysisRecords;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, patternsCount.hashCode);
    _$hash = $jc(_$hash, recordsToDelete.hashCode);
    _$hash = $jc(_$hash, sessionDetails.hashCode);
    _$hash = $jc(_$hash, sessionsWithAnalysis.hashCode);
    _$hash = $jc(_$hash, totalAnalysisRecords.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'AnalysisDeletePreview')
          ..add('patternsCount', patternsCount)
          ..add('recordsToDelete', recordsToDelete)
          ..add('sessionDetails', sessionDetails)
          ..add('sessionsWithAnalysis', sessionsWithAnalysis)
          ..add('totalAnalysisRecords', totalAnalysisRecords))
        .toString();
  }
}

class AnalysisDeletePreviewBuilder
    implements Builder<AnalysisDeletePreview, AnalysisDeletePreviewBuilder> {
  _$AnalysisDeletePreview? _$v;

  int? _patternsCount;
  int? get patternsCount => _$this._patternsCount;
  set patternsCount(int? patternsCount) =>
      _$this._patternsCount = patternsCount;

  int? _recordsToDelete;
  int? get recordsToDelete => _$this._recordsToDelete;
  set recordsToDelete(int? recordsToDelete) =>
      _$this._recordsToDelete = recordsToDelete;

  ListBuilder<AnalysisSessionDetail>? _sessionDetails;
  ListBuilder<AnalysisSessionDetail> get sessionDetails =>
      _$this._sessionDetails ??= ListBuilder<AnalysisSessionDetail>();
  set sessionDetails(ListBuilder<AnalysisSessionDetail>? sessionDetails) =>
      _$this._sessionDetails = sessionDetails;

  int? _sessionsWithAnalysis;
  int? get sessionsWithAnalysis => _$this._sessionsWithAnalysis;
  set sessionsWithAnalysis(int? sessionsWithAnalysis) =>
      _$this._sessionsWithAnalysis = sessionsWithAnalysis;

  int? _totalAnalysisRecords;
  int? get totalAnalysisRecords => _$this._totalAnalysisRecords;
  set totalAnalysisRecords(int? totalAnalysisRecords) =>
      _$this._totalAnalysisRecords = totalAnalysisRecords;

  AnalysisDeletePreviewBuilder() {
    AnalysisDeletePreview._defaults(this);
  }

  AnalysisDeletePreviewBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _patternsCount = $v.patternsCount;
      _recordsToDelete = $v.recordsToDelete;
      _sessionDetails = $v.sessionDetails?.toBuilder();
      _sessionsWithAnalysis = $v.sessionsWithAnalysis;
      _totalAnalysisRecords = $v.totalAnalysisRecords;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(AnalysisDeletePreview other) {
    _$v = other as _$AnalysisDeletePreview;
  }

  @override
  void update(void Function(AnalysisDeletePreviewBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  AnalysisDeletePreview build() => _build();

  _$AnalysisDeletePreview _build() {
    _$AnalysisDeletePreview _$result;
    try {
      _$result = _$v ??
          _$AnalysisDeletePreview._(
            patternsCount: BuiltValueNullFieldError.checkNotNull(
                patternsCount, r'AnalysisDeletePreview', 'patternsCount'),
            recordsToDelete: BuiltValueNullFieldError.checkNotNull(
                recordsToDelete, r'AnalysisDeletePreview', 'recordsToDelete'),
            sessionDetails: _sessionDetails?.build(),
            sessionsWithAnalysis: BuiltValueNullFieldError.checkNotNull(
                sessionsWithAnalysis,
                r'AnalysisDeletePreview',
                'sessionsWithAnalysis'),
            totalAnalysisRecords: BuiltValueNullFieldError.checkNotNull(
                totalAnalysisRecords,
                r'AnalysisDeletePreview',
                'totalAnalysisRecords'),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'sessionDetails';
        _sessionDetails?.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'AnalysisDeletePreview', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
