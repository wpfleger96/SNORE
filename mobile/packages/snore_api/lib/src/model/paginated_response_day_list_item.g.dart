// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'paginated_response_day_list_item.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$PaginatedResponseDayListItem extends PaginatedResponseDayListItem {
  @override
  final BuiltList<DayListItem> items;
  @override
  final int limit;
  @override
  final int offset;
  @override
  final int total;

  factory _$PaginatedResponseDayListItem(
          [void Function(PaginatedResponseDayListItemBuilder)? updates]) =>
      (PaginatedResponseDayListItemBuilder()..update(updates))._build();

  _$PaginatedResponseDayListItem._(
      {required this.items,
      required this.limit,
      required this.offset,
      required this.total})
      : super._();
  @override
  PaginatedResponseDayListItem rebuild(
          void Function(PaginatedResponseDayListItemBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  PaginatedResponseDayListItemBuilder toBuilder() =>
      PaginatedResponseDayListItemBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is PaginatedResponseDayListItem &&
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
    return (newBuiltValueToStringHelper(r'PaginatedResponseDayListItem')
          ..add('items', items)
          ..add('limit', limit)
          ..add('offset', offset)
          ..add('total', total))
        .toString();
  }
}

class PaginatedResponseDayListItemBuilder
    implements
        Builder<PaginatedResponseDayListItem,
            PaginatedResponseDayListItemBuilder> {
  _$PaginatedResponseDayListItem? _$v;

  ListBuilder<DayListItem>? _items;
  ListBuilder<DayListItem> get items =>
      _$this._items ??= ListBuilder<DayListItem>();
  set items(ListBuilder<DayListItem>? items) => _$this._items = items;

  int? _limit;
  int? get limit => _$this._limit;
  set limit(int? limit) => _$this._limit = limit;

  int? _offset;
  int? get offset => _$this._offset;
  set offset(int? offset) => _$this._offset = offset;

  int? _total;
  int? get total => _$this._total;
  set total(int? total) => _$this._total = total;

  PaginatedResponseDayListItemBuilder() {
    PaginatedResponseDayListItem._defaults(this);
  }

  PaginatedResponseDayListItemBuilder get _$this {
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
  void replace(PaginatedResponseDayListItem other) {
    _$v = other as _$PaginatedResponseDayListItem;
  }

  @override
  void update(void Function(PaginatedResponseDayListItemBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  PaginatedResponseDayListItem build() => _build();

  _$PaginatedResponseDayListItem _build() {
    _$PaginatedResponseDayListItem _$result;
    try {
      _$result = _$v ??
          _$PaginatedResponseDayListItem._(
            items: items.build(),
            limit: BuiltValueNullFieldError.checkNotNull(
                limit, r'PaginatedResponseDayListItem', 'limit'),
            offset: BuiltValueNullFieldError.checkNotNull(
                offset, r'PaginatedResponseDayListItem', 'offset'),
            total: BuiltValueNullFieldError.checkNotNull(
                total, r'PaginatedResponseDayListItem', 'total'),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'items';
        items.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'PaginatedResponseDayListItem', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
