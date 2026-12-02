// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'paginated_response_analysis_list_item.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$PaginatedResponseAnalysisListItem
    extends PaginatedResponseAnalysisListItem {
  @override
  final BuiltList<AnalysisListItem> items;
  @override
  final int limit;
  @override
  final int offset;
  @override
  final int total;

  factory _$PaginatedResponseAnalysisListItem(
          [void Function(PaginatedResponseAnalysisListItemBuilder)? updates]) =>
      (PaginatedResponseAnalysisListItemBuilder()..update(updates))._build();

  _$PaginatedResponseAnalysisListItem._(
      {required this.items,
      required this.limit,
      required this.offset,
      required this.total})
      : super._();
  @override
  PaginatedResponseAnalysisListItem rebuild(
          void Function(PaginatedResponseAnalysisListItemBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  PaginatedResponseAnalysisListItemBuilder toBuilder() =>
      PaginatedResponseAnalysisListItemBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is PaginatedResponseAnalysisListItem &&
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
    return (newBuiltValueToStringHelper(r'PaginatedResponseAnalysisListItem')
          ..add('items', items)
          ..add('limit', limit)
          ..add('offset', offset)
          ..add('total', total))
        .toString();
  }
}

class PaginatedResponseAnalysisListItemBuilder
    implements
        Builder<PaginatedResponseAnalysisListItem,
            PaginatedResponseAnalysisListItemBuilder> {
  _$PaginatedResponseAnalysisListItem? _$v;

  ListBuilder<AnalysisListItem>? _items;
  ListBuilder<AnalysisListItem> get items =>
      _$this._items ??= ListBuilder<AnalysisListItem>();
  set items(ListBuilder<AnalysisListItem>? items) => _$this._items = items;

  int? _limit;
  int? get limit => _$this._limit;
  set limit(int? limit) => _$this._limit = limit;

  int? _offset;
  int? get offset => _$this._offset;
  set offset(int? offset) => _$this._offset = offset;

  int? _total;
  int? get total => _$this._total;
  set total(int? total) => _$this._total = total;

  PaginatedResponseAnalysisListItemBuilder() {
    PaginatedResponseAnalysisListItem._defaults(this);
  }

  PaginatedResponseAnalysisListItemBuilder get _$this {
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
  void replace(PaginatedResponseAnalysisListItem other) {
    _$v = other as _$PaginatedResponseAnalysisListItem;
  }

  @override
  void update(
      void Function(PaginatedResponseAnalysisListItemBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  PaginatedResponseAnalysisListItem build() => _build();

  _$PaginatedResponseAnalysisListItem _build() {
    _$PaginatedResponseAnalysisListItem _$result;
    try {
      _$result = _$v ??
          _$PaginatedResponseAnalysisListItem._(
            items: items.build(),
            limit: BuiltValueNullFieldError.checkNotNull(
                limit, r'PaginatedResponseAnalysisListItem', 'limit'),
            offset: BuiltValueNullFieldError.checkNotNull(
                offset, r'PaginatedResponseAnalysisListItem', 'offset'),
            total: BuiltValueNullFieldError.checkNotNull(
                total, r'PaginatedResponseAnalysisListItem', 'total'),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'items';
        items.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'PaginatedResponseAnalysisListItem', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
