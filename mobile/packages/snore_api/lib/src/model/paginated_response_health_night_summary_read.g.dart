// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'paginated_response_health_night_summary_read.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$PaginatedResponseHealthNightSummaryRead
    extends PaginatedResponseHealthNightSummaryRead {
  @override
  final BuiltList<HealthNightSummaryRead> items;
  @override
  final int limit;
  @override
  final int offset;
  @override
  final int total;

  factory _$PaginatedResponseHealthNightSummaryRead(
          [void Function(PaginatedResponseHealthNightSummaryReadBuilder)?
              updates]) =>
      (PaginatedResponseHealthNightSummaryReadBuilder()..update(updates))
          ._build();

  _$PaginatedResponseHealthNightSummaryRead._(
      {required this.items,
      required this.limit,
      required this.offset,
      required this.total})
      : super._();
  @override
  PaginatedResponseHealthNightSummaryRead rebuild(
          void Function(PaginatedResponseHealthNightSummaryReadBuilder)
              updates) =>
      (toBuilder()..update(updates)).build();

  @override
  PaginatedResponseHealthNightSummaryReadBuilder toBuilder() =>
      PaginatedResponseHealthNightSummaryReadBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is PaginatedResponseHealthNightSummaryRead &&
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
    return (newBuiltValueToStringHelper(
            r'PaginatedResponseHealthNightSummaryRead')
          ..add('items', items)
          ..add('limit', limit)
          ..add('offset', offset)
          ..add('total', total))
        .toString();
  }
}

class PaginatedResponseHealthNightSummaryReadBuilder
    implements
        Builder<PaginatedResponseHealthNightSummaryRead,
            PaginatedResponseHealthNightSummaryReadBuilder> {
  _$PaginatedResponseHealthNightSummaryRead? _$v;

  ListBuilder<HealthNightSummaryRead>? _items;
  ListBuilder<HealthNightSummaryRead> get items =>
      _$this._items ??= ListBuilder<HealthNightSummaryRead>();
  set items(ListBuilder<HealthNightSummaryRead>? items) =>
      _$this._items = items;

  int? _limit;
  int? get limit => _$this._limit;
  set limit(int? limit) => _$this._limit = limit;

  int? _offset;
  int? get offset => _$this._offset;
  set offset(int? offset) => _$this._offset = offset;

  int? _total;
  int? get total => _$this._total;
  set total(int? total) => _$this._total = total;

  PaginatedResponseHealthNightSummaryReadBuilder() {
    PaginatedResponseHealthNightSummaryRead._defaults(this);
  }

  PaginatedResponseHealthNightSummaryReadBuilder get _$this {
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
  void replace(PaginatedResponseHealthNightSummaryRead other) {
    _$v = other as _$PaginatedResponseHealthNightSummaryRead;
  }

  @override
  void update(
      void Function(PaginatedResponseHealthNightSummaryReadBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  PaginatedResponseHealthNightSummaryRead build() => _build();

  _$PaginatedResponseHealthNightSummaryRead _build() {
    _$PaginatedResponseHealthNightSummaryRead _$result;
    try {
      _$result = _$v ??
          _$PaginatedResponseHealthNightSummaryRead._(
            items: items.build(),
            limit: BuiltValueNullFieldError.checkNotNull(
                limit, r'PaginatedResponseHealthNightSummaryRead', 'limit'),
            offset: BuiltValueNullFieldError.checkNotNull(
                offset, r'PaginatedResponseHealthNightSummaryRead', 'offset'),
            total: BuiltValueNullFieldError.checkNotNull(
                total, r'PaginatedResponseHealthNightSummaryRead', 'total'),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'items';
        items.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'PaginatedResponseHealthNightSummaryRead',
            _$failedField,
            e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
