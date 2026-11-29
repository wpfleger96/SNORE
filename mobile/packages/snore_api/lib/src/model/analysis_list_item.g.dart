// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'analysis_list_item.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$AnalysisListItem extends AnalysisListItem {
  @override
  final int? analysisId;
  @override
  final num? durationHours;
  @override
  final bool hasAnalysis;
  @override
  final Date sessionDate;
  @override
  final int sessionId;

  factory _$AnalysisListItem(
          [void Function(AnalysisListItemBuilder)? updates]) =>
      (AnalysisListItemBuilder()..update(updates))._build();

  _$AnalysisListItem._(
      {this.analysisId,
      this.durationHours,
      required this.hasAnalysis,
      required this.sessionDate,
      required this.sessionId})
      : super._();
  @override
  AnalysisListItem rebuild(void Function(AnalysisListItemBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  AnalysisListItemBuilder toBuilder() =>
      AnalysisListItemBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is AnalysisListItem &&
        analysisId == other.analysisId &&
        durationHours == other.durationHours &&
        hasAnalysis == other.hasAnalysis &&
        sessionDate == other.sessionDate &&
        sessionId == other.sessionId;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, analysisId.hashCode);
    _$hash = $jc(_$hash, durationHours.hashCode);
    _$hash = $jc(_$hash, hasAnalysis.hashCode);
    _$hash = $jc(_$hash, sessionDate.hashCode);
    _$hash = $jc(_$hash, sessionId.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'AnalysisListItem')
          ..add('analysisId', analysisId)
          ..add('durationHours', durationHours)
          ..add('hasAnalysis', hasAnalysis)
          ..add('sessionDate', sessionDate)
          ..add('sessionId', sessionId))
        .toString();
  }
}

class AnalysisListItemBuilder
    implements Builder<AnalysisListItem, AnalysisListItemBuilder> {
  _$AnalysisListItem? _$v;

  int? _analysisId;
  int? get analysisId => _$this._analysisId;
  set analysisId(int? analysisId) => _$this._analysisId = analysisId;

  num? _durationHours;
  num? get durationHours => _$this._durationHours;
  set durationHours(num? durationHours) =>
      _$this._durationHours = durationHours;

  bool? _hasAnalysis;
  bool? get hasAnalysis => _$this._hasAnalysis;
  set hasAnalysis(bool? hasAnalysis) => _$this._hasAnalysis = hasAnalysis;

  Date? _sessionDate;
  Date? get sessionDate => _$this._sessionDate;
  set sessionDate(Date? sessionDate) => _$this._sessionDate = sessionDate;

  int? _sessionId;
  int? get sessionId => _$this._sessionId;
  set sessionId(int? sessionId) => _$this._sessionId = sessionId;

  AnalysisListItemBuilder() {
    AnalysisListItem._defaults(this);
  }

  AnalysisListItemBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _analysisId = $v.analysisId;
      _durationHours = $v.durationHours;
      _hasAnalysis = $v.hasAnalysis;
      _sessionDate = $v.sessionDate;
      _sessionId = $v.sessionId;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(AnalysisListItem other) {
    _$v = other as _$AnalysisListItem;
  }

  @override
  void update(void Function(AnalysisListItemBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  AnalysisListItem build() => _build();

  _$AnalysisListItem _build() {
    final _$result = _$v ??
        _$AnalysisListItem._(
          analysisId: analysisId,
          durationHours: durationHours,
          hasAnalysis: BuiltValueNullFieldError.checkNotNull(
              hasAnalysis, r'AnalysisListItem', 'hasAnalysis'),
          sessionDate: BuiltValueNullFieldError.checkNotNull(
              sessionDate, r'AnalysisListItem', 'sessionDate'),
          sessionId: BuiltValueNullFieldError.checkNotNull(
              sessionId, r'AnalysisListItem', 'sessionId'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
