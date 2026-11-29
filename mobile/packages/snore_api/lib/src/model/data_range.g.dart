// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'data_range.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$DataRange extends DataRange {
  @override
  final Date? earliestDate;
  @override
  final Date? latestDate;

  factory _$DataRange([void Function(DataRangeBuilder)? updates]) =>
      (DataRangeBuilder()..update(updates))._build();

  _$DataRange._({this.earliestDate, this.latestDate}) : super._();
  @override
  DataRange rebuild(void Function(DataRangeBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  DataRangeBuilder toBuilder() => DataRangeBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is DataRange &&
        earliestDate == other.earliestDate &&
        latestDate == other.latestDate;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, earliestDate.hashCode);
    _$hash = $jc(_$hash, latestDate.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'DataRange')
          ..add('earliestDate', earliestDate)
          ..add('latestDate', latestDate))
        .toString();
  }
}

class DataRangeBuilder implements Builder<DataRange, DataRangeBuilder> {
  _$DataRange? _$v;

  Date? _earliestDate;
  Date? get earliestDate => _$this._earliestDate;
  set earliestDate(Date? earliestDate) => _$this._earliestDate = earliestDate;

  Date? _latestDate;
  Date? get latestDate => _$this._latestDate;
  set latestDate(Date? latestDate) => _$this._latestDate = latestDate;

  DataRangeBuilder() {
    DataRange._defaults(this);
  }

  DataRangeBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _earliestDate = $v.earliestDate;
      _latestDate = $v.latestDate;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(DataRange other) {
    _$v = other as _$DataRange;
  }

  @override
  void update(void Function(DataRangeBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  DataRange build() => _build();

  _$DataRange _build() {
    final _$result = _$v ??
        _$DataRange._(
          earliestDate: earliestDate,
          latestDate: latestDate,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
