// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'paginated_response_session_list_item.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$PaginatedResponseSessionListItem
    extends PaginatedResponseSessionListItem {
  @override
  final BuiltList<SessionListItem> items;
  @override
  final int limit;
  @override
  final int offset;
  @override
  final int total;

  factory _$PaginatedResponseSessionListItem(
          [void Function(PaginatedResponseSessionListItemBuilder)? updates]) =>
      (PaginatedResponseSessionListItemBuilder()..update(updates))._build();

  _$PaginatedResponseSessionListItem._(
      {required this.items,
      required this.limit,
      required this.offset,
      required this.total})
      : super._();
  @override
  PaginatedResponseSessionListItem rebuild(
          void Function(PaginatedResponseSessionListItemBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  PaginatedResponseSessionListItemBuilder toBuilder() =>
      PaginatedResponseSessionListItemBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is PaginatedResponseSessionListItem &&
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
    return (newBuiltValueToStringHelper(r'PaginatedResponseSessionListItem')
          ..add('items', items)
          ..add('limit', limit)
          ..add('offset', offset)
          ..add('total', total))
        .toString();
  }
}

class PaginatedResponseSessionListItemBuilder
    implements
        Builder<PaginatedResponseSessionListItem,
            PaginatedResponseSessionListItemBuilder> {
  _$PaginatedResponseSessionListItem? _$v;

  ListBuilder<SessionListItem>? _items;
  ListBuilder<SessionListItem> get items =>
      _$this._items ??= ListBuilder<SessionListItem>();
  set items(ListBuilder<SessionListItem>? items) => _$this._items = items;

  int? _limit;
  int? get limit => _$this._limit;
  set limit(int? limit) => _$this._limit = limit;

  int? _offset;
  int? get offset => _$this._offset;
  set offset(int? offset) => _$this._offset = offset;

  int? _total;
  int? get total => _$this._total;
  set total(int? total) => _$this._total = total;

  PaginatedResponseSessionListItemBuilder() {
    PaginatedResponseSessionListItem._defaults(this);
  }

  PaginatedResponseSessionListItemBuilder get _$this {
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
  void replace(PaginatedResponseSessionListItem other) {
    _$v = other as _$PaginatedResponseSessionListItem;
  }

  @override
  void update(void Function(PaginatedResponseSessionListItemBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  PaginatedResponseSessionListItem build() => _build();

  _$PaginatedResponseSessionListItem _build() {
    _$PaginatedResponseSessionListItem _$result;
    try {
      _$result = _$v ??
          _$PaginatedResponseSessionListItem._(
            items: items.build(),
            limit: BuiltValueNullFieldError.checkNotNull(
                limit, r'PaginatedResponseSessionListItem', 'limit'),
            offset: BuiltValueNullFieldError.checkNotNull(
                offset, r'PaginatedResponseSessionListItem', 'offset'),
            total: BuiltValueNullFieldError.checkNotNull(
                total, r'PaginatedResponseSessionListItem', 'total'),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'items';
        items.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'PaginatedResponseSessionListItem', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
