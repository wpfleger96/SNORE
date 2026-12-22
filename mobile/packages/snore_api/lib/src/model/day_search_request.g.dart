// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'day_search_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$DaySearchRequest extends DaySearchRequest {
  @override
  final BuiltList<DaySearchRequestConditionsInner> conditions;
  @override
  final Date? fromDate;
  @override
  final int? limit;
  @override
  final int? offset;
  @override
  final Date? toDate;

  factory _$DaySearchRequest(
          [void Function(DaySearchRequestBuilder)? updates]) =>
      (DaySearchRequestBuilder()..update(updates))._build();

  _$DaySearchRequest._(
      {required this.conditions,
      this.fromDate,
      this.limit,
      this.offset,
      this.toDate})
      : super._();
  @override
  DaySearchRequest rebuild(void Function(DaySearchRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  DaySearchRequestBuilder toBuilder() =>
      DaySearchRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is DaySearchRequest &&
        conditions == other.conditions &&
        fromDate == other.fromDate &&
        limit == other.limit &&
        offset == other.offset &&
        toDate == other.toDate;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, conditions.hashCode);
    _$hash = $jc(_$hash, fromDate.hashCode);
    _$hash = $jc(_$hash, limit.hashCode);
    _$hash = $jc(_$hash, offset.hashCode);
    _$hash = $jc(_$hash, toDate.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'DaySearchRequest')
          ..add('conditions', conditions)
          ..add('fromDate', fromDate)
          ..add('limit', limit)
          ..add('offset', offset)
          ..add('toDate', toDate))
        .toString();
  }
}

class DaySearchRequestBuilder
    implements Builder<DaySearchRequest, DaySearchRequestBuilder> {
  _$DaySearchRequest? _$v;

  ListBuilder<DaySearchRequestConditionsInner>? _conditions;
  ListBuilder<DaySearchRequestConditionsInner> get conditions =>
      _$this._conditions ??= ListBuilder<DaySearchRequestConditionsInner>();
  set conditions(ListBuilder<DaySearchRequestConditionsInner>? conditions) =>
      _$this._conditions = conditions;

  Date? _fromDate;
  Date? get fromDate => _$this._fromDate;
  set fromDate(Date? fromDate) => _$this._fromDate = fromDate;

  int? _limit;
  int? get limit => _$this._limit;
  set limit(int? limit) => _$this._limit = limit;

  int? _offset;
  int? get offset => _$this._offset;
  set offset(int? offset) => _$this._offset = offset;

  Date? _toDate;
  Date? get toDate => _$this._toDate;
  set toDate(Date? toDate) => _$this._toDate = toDate;

  DaySearchRequestBuilder() {
    DaySearchRequest._defaults(this);
  }

  DaySearchRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _conditions = $v.conditions.toBuilder();
      _fromDate = $v.fromDate;
      _limit = $v.limit;
      _offset = $v.offset;
      _toDate = $v.toDate;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(DaySearchRequest other) {
    _$v = other as _$DaySearchRequest;
  }

  @override
  void update(void Function(DaySearchRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  DaySearchRequest build() => _build();

  _$DaySearchRequest _build() {
    _$DaySearchRequest _$result;
    try {
      _$result = _$v ??
          _$DaySearchRequest._(
            conditions: conditions.build(),
            fromDate: fromDate,
            limit: limit,
            offset: offset,
            toDate: toDate,
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'conditions';
        conditions.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'DaySearchRequest', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
