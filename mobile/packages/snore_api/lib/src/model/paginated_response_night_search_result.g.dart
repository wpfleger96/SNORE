// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'paginated_response_night_search_result.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$PaginatedResponseNightSearchResult
    extends PaginatedResponseNightSearchResult {
  @override
  final BuiltList<NightSearchResult> items;
  @override
  final int limit;
  @override
  final int offset;
  @override
  final int total;

  factory _$PaginatedResponseNightSearchResult(
          [void Function(PaginatedResponseNightSearchResultBuilder)?
              updates]) =>
      (PaginatedResponseNightSearchResultBuilder()..update(updates))._build();

  _$PaginatedResponseNightSearchResult._(
      {required this.items,
      required this.limit,
      required this.offset,
      required this.total})
      : super._();
  @override
  PaginatedResponseNightSearchResult rebuild(
          void Function(PaginatedResponseNightSearchResultBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  PaginatedResponseNightSearchResultBuilder toBuilder() =>
      PaginatedResponseNightSearchResultBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is PaginatedResponseNightSearchResult &&
        items == other.items &&
        limit == other.limit &&
        offset == other.offset &&
        total == other.total;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, items.hashCode);
    _$hash = $jc(_$hash, limit.hashCode);
    _$hash = $jc(_$hash, offset.hashCode);
    _$hash = $jc(_$hash, total.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'PaginatedResponseNightSearchResult')
          ..add('items', items)
          ..add('limit', limit)
          ..add('offset', offset)
          ..add('total', total))
        .toString();
  }
}

class PaginatedResponseNightSearchResultBuilder
    implements
        Builder<PaginatedResponseNightSearchResult,
            PaginatedResponseNightSearchResultBuilder> {
  _$PaginatedResponseNightSearchResult? _$v;

  ListBuilder<NightSearchResult>? _items;
  ListBuilder<NightSearchResult> get items =>
      _$this._items ??= ListBuilder<NightSearchResult>();
  set items(ListBuilder<NightSearchResult>? items) => _$this._items = items;

  int? _limit;
  int? get limit => _$this._limit;
  set limit(int? limit) => _$this._limit = limit;

  int? _offset;
  int? get offset => _$this._offset;
  set offset(int? offset) => _$this._offset = offset;

  int? _total;
  int? get total => _$this._total;
  set total(int? total) => _$this._total = total;

  PaginatedResponseNightSearchResultBuilder() {
    PaginatedResponseNightSearchResult._defaults(this);
  }

  PaginatedResponseNightSearchResultBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _items = $v.items.toBuilder();
      _limit = $v.limit;
      _offset = $v.offset;
      _total = $v.total;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(PaginatedResponseNightSearchResult other) {
    _$v = other as _$PaginatedResponseNightSearchResult;
  }

  @override
  void update(
      void Function(PaginatedResponseNightSearchResultBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  PaginatedResponseNightSearchResult build() => _build();

  _$PaginatedResponseNightSearchResult _build() {
    _$PaginatedResponseNightSearchResult _$result;
    try {
      _$result = _$v ??
          _$PaginatedResponseNightSearchResult._(
            items: items.build(),
            limit: BuiltValueNullFieldError.checkNotNull(
                limit, r'PaginatedResponseNightSearchResult', 'limit'),
            offset: BuiltValueNullFieldError.checkNotNull(
                offset, r'PaginatedResponseNightSearchResult', 'offset'),
            total: BuiltValueNullFieldError.checkNotNull(
                total, r'PaginatedResponseNightSearchResult', 'total'),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'items';
        items.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'PaginatedResponseNightSearchResult', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
