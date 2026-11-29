// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'validation_runs_list_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$ValidationRunsListResponse extends ValidationRunsListResponse {
  @override
  final int limit;
  @override
  final int offset;
  @override
  final BuiltList<ValidationRunStatus> runs;
  @override
  final int total;

  factory _$ValidationRunsListResponse(
          [void Function(ValidationRunsListResponseBuilder)? updates]) =>
      (ValidationRunsListResponseBuilder()..update(updates))._build();

  _$ValidationRunsListResponse._(
      {required this.limit,
      required this.offset,
      required this.runs,
      required this.total})
      : super._();
  @override
  ValidationRunsListResponse rebuild(
          void Function(ValidationRunsListResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  ValidationRunsListResponseBuilder toBuilder() =>
      ValidationRunsListResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is ValidationRunsListResponse &&
        limit == other.limit &&
        offset == other.offset &&
        runs == other.runs &&
        total == other.total;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, limit.hashCode);
    _$hash = $jc(_$hash, offset.hashCode);
    _$hash = $jc(_$hash, runs.hashCode);
    _$hash = $jc(_$hash, total.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'ValidationRunsListResponse')
          ..add('limit', limit)
          ..add('offset', offset)
          ..add('runs', runs)
          ..add('total', total))
        .toString();
  }
}

class ValidationRunsListResponseBuilder
    implements
        Builder<ValidationRunsListResponse, ValidationRunsListResponseBuilder> {
  _$ValidationRunsListResponse? _$v;

  int? _limit;
  int? get limit => _$this._limit;
  set limit(int? limit) => _$this._limit = limit;

  int? _offset;
  int? get offset => _$this._offset;
  set offset(int? offset) => _$this._offset = offset;

  ListBuilder<ValidationRunStatus>? _runs;
  ListBuilder<ValidationRunStatus> get runs =>
      _$this._runs ??= ListBuilder<ValidationRunStatus>();
  set runs(ListBuilder<ValidationRunStatus>? runs) => _$this._runs = runs;

  int? _total;
  int? get total => _$this._total;
  set total(int? total) => _$this._total = total;

  ValidationRunsListResponseBuilder() {
    ValidationRunsListResponse._defaults(this);
  }

  ValidationRunsListResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _limit = $v.limit;
      _offset = $v.offset;
      _runs = $v.runs.toBuilder();
      _total = $v.total;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(ValidationRunsListResponse other) {
    _$v = other as _$ValidationRunsListResponse;
  }

  @override
  void update(void Function(ValidationRunsListResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  ValidationRunsListResponse build() => _build();

  _$ValidationRunsListResponse _build() {
    _$ValidationRunsListResponse _$result;
    try {
      _$result = _$v ??
          _$ValidationRunsListResponse._(
            limit: BuiltValueNullFieldError.checkNotNull(
                limit, r'ValidationRunsListResponse', 'limit'),
            offset: BuiltValueNullFieldError.checkNotNull(
                offset, r'ValidationRunsListResponse', 'offset'),
            runs: runs.build(),
            total: BuiltValueNullFieldError.checkNotNull(
                total, r'ValidationRunsListResponse', 'total'),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'runs';
        runs.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'ValidationRunsListResponse', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
