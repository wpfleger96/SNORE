// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'date_list_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$DateListResponse extends DateListResponse {
  @override
  final BuiltList<Date> dates;

  factory _$DateListResponse(
          [void Function(DateListResponseBuilder)? updates]) =>
      (DateListResponseBuilder()..update(updates))._build();

  _$DateListResponse._({required this.dates}) : super._();
  @override
  DateListResponse rebuild(void Function(DateListResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  DateListResponseBuilder toBuilder() =>
      DateListResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is DateListResponse && dates == other.dates;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, dates.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'DateListResponse')
          ..add('dates', dates))
        .toString();
  }
}

class DateListResponseBuilder
    implements Builder<DateListResponse, DateListResponseBuilder> {
  _$DateListResponse? _$v;

  ListBuilder<Date>? _dates;
  ListBuilder<Date> get dates => _$this._dates ??= ListBuilder<Date>();
  set dates(ListBuilder<Date>? dates) => _$this._dates = dates;

  DateListResponseBuilder() {
    DateListResponse._defaults(this);
  }

  DateListResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _dates = $v.dates.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(DateListResponse other) {
    _$v = other as _$DateListResponse;
  }

  @override
  void update(void Function(DateListResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  DateListResponse build() => _build();

  _$DateListResponse _build() {
    _$DateListResponse _$result;
    try {
      _$result = _$v ??
          _$DateListResponse._(
            dates: dates.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'dates';
        dates.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'DateListResponse', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
