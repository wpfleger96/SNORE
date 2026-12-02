// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'analysis_delete_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$AnalysisDeleteRequest extends AnalysisDeleteRequest {
  @override
  final bool? allVersions;
  @override
  final BuiltList<int>? sessionIds;

  factory _$AnalysisDeleteRequest(
          [void Function(AnalysisDeleteRequestBuilder)? updates]) =>
      (AnalysisDeleteRequestBuilder()..update(updates))._build();

  _$AnalysisDeleteRequest._({this.allVersions, this.sessionIds}) : super._();
  @override
  AnalysisDeleteRequest rebuild(
          void Function(AnalysisDeleteRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  AnalysisDeleteRequestBuilder toBuilder() =>
      AnalysisDeleteRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is AnalysisDeleteRequest &&
        allVersions == other.allVersions &&
        sessionIds == other.sessionIds;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, allVersions.hashCode);
    _$hash = $jc(_$hash, sessionIds.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'AnalysisDeleteRequest')
          ..add('allVersions', allVersions)
          ..add('sessionIds', sessionIds))
        .toString();
  }
}

class AnalysisDeleteRequestBuilder
    implements Builder<AnalysisDeleteRequest, AnalysisDeleteRequestBuilder> {
  _$AnalysisDeleteRequest? _$v;

  bool? _allVersions;
  bool? get allVersions => _$this._allVersions;
  set allVersions(bool? allVersions) => _$this._allVersions = allVersions;

  ListBuilder<int>? _sessionIds;
  ListBuilder<int> get sessionIds => _$this._sessionIds ??= ListBuilder<int>();
  set sessionIds(ListBuilder<int>? sessionIds) =>
      _$this._sessionIds = sessionIds;

  AnalysisDeleteRequestBuilder() {
    AnalysisDeleteRequest._defaults(this);
  }

  AnalysisDeleteRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _allVersions = $v.allVersions;
      _sessionIds = $v.sessionIds?.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(AnalysisDeleteRequest other) {
    _$v = other as _$AnalysisDeleteRequest;
  }

  @override
  void update(void Function(AnalysisDeleteRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  AnalysisDeleteRequest build() => _build();

  _$AnalysisDeleteRequest _build() {
    _$AnalysisDeleteRequest _$result;
    try {
      _$result = _$v ??
          _$AnalysisDeleteRequest._(
            allVersions: allVersions,
            sessionIds: _sessionIds?.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'sessionIds';
        _sessionIds?.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'AnalysisDeleteRequest', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
