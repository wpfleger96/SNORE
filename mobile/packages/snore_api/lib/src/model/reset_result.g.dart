// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'reset_result.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$ResetResult extends ResetResult {
  @override
  final String? bootstrapInviteUrl;
  @override
  final num sizeAfterMb;
  @override
  final num sizeBeforeMb;
  @override
  final String status;
  @override
  final BuiltMap<String, int> tablesCleared;
  @override
  final int totalRowsDeleted;

  factory _$ResetResult([void Function(ResetResultBuilder)? updates]) =>
      (ResetResultBuilder()..update(updates))._build();

  _$ResetResult._(
      {this.bootstrapInviteUrl,
      required this.sizeAfterMb,
      required this.sizeBeforeMb,
      required this.status,
      required this.tablesCleared,
      required this.totalRowsDeleted})
      : super._();
  @override
  ResetResult rebuild(void Function(ResetResultBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  ResetResultBuilder toBuilder() => ResetResultBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is ResetResult &&
        bootstrapInviteUrl == other.bootstrapInviteUrl &&
        sizeAfterMb == other.sizeAfterMb &&
        sizeBeforeMb == other.sizeBeforeMb &&
        status == other.status &&
        tablesCleared == other.tablesCleared &&
        totalRowsDeleted == other.totalRowsDeleted;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, bootstrapInviteUrl.hashCode);
    _$hash = $jc(_$hash, sizeAfterMb.hashCode);
    _$hash = $jc(_$hash, sizeBeforeMb.hashCode);
    _$hash = $jc(_$hash, status.hashCode);
    _$hash = $jc(_$hash, tablesCleared.hashCode);
    _$hash = $jc(_$hash, totalRowsDeleted.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'ResetResult')
          ..add('bootstrapInviteUrl', bootstrapInviteUrl)
          ..add('sizeAfterMb', sizeAfterMb)
          ..add('sizeBeforeMb', sizeBeforeMb)
          ..add('status', status)
          ..add('tablesCleared', tablesCleared)
          ..add('totalRowsDeleted', totalRowsDeleted))
        .toString();
  }
}

class ResetResultBuilder implements Builder<ResetResult, ResetResultBuilder> {
  _$ResetResult? _$v;

  String? _bootstrapInviteUrl;
  String? get bootstrapInviteUrl => _$this._bootstrapInviteUrl;
  set bootstrapInviteUrl(String? bootstrapInviteUrl) =>
      _$this._bootstrapInviteUrl = bootstrapInviteUrl;

  num? _sizeAfterMb;
  num? get sizeAfterMb => _$this._sizeAfterMb;
  set sizeAfterMb(num? sizeAfterMb) => _$this._sizeAfterMb = sizeAfterMb;

  num? _sizeBeforeMb;
  num? get sizeBeforeMb => _$this._sizeBeforeMb;
  set sizeBeforeMb(num? sizeBeforeMb) => _$this._sizeBeforeMb = sizeBeforeMb;

  String? _status;
  String? get status => _$this._status;
  set status(String? status) => _$this._status = status;

  MapBuilder<String, int>? _tablesCleared;
  MapBuilder<String, int> get tablesCleared =>
      _$this._tablesCleared ??= MapBuilder<String, int>();
  set tablesCleared(MapBuilder<String, int>? tablesCleared) =>
      _$this._tablesCleared = tablesCleared;

  int? _totalRowsDeleted;
  int? get totalRowsDeleted => _$this._totalRowsDeleted;
  set totalRowsDeleted(int? totalRowsDeleted) =>
      _$this._totalRowsDeleted = totalRowsDeleted;

  ResetResultBuilder() {
    ResetResult._defaults(this);
  }

  ResetResultBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _bootstrapInviteUrl = $v.bootstrapInviteUrl;
      _sizeAfterMb = $v.sizeAfterMb;
      _sizeBeforeMb = $v.sizeBeforeMb;
      _status = $v.status;
      _tablesCleared = $v.tablesCleared.toBuilder();
      _totalRowsDeleted = $v.totalRowsDeleted;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(ResetResult other) {
    _$v = other as _$ResetResult;
  }

  @override
  void update(void Function(ResetResultBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  ResetResult build() => _build();

  _$ResetResult _build() {
    _$ResetResult _$result;
    try {
      _$result = _$v ??
          _$ResetResult._(
            bootstrapInviteUrl: bootstrapInviteUrl,
            sizeAfterMb: BuiltValueNullFieldError.checkNotNull(
                sizeAfterMb, r'ResetResult', 'sizeAfterMb'),
            sizeBeforeMb: BuiltValueNullFieldError.checkNotNull(
                sizeBeforeMb, r'ResetResult', 'sizeBeforeMb'),
            status: BuiltValueNullFieldError.checkNotNull(
                status, r'ResetResult', 'status'),
            tablesCleared: tablesCleared.build(),
            totalRowsDeleted: BuiltValueNullFieldError.checkNotNull(
                totalRowsDeleted, r'ResetResult', 'totalRowsDeleted'),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'tablesCleared';
        tablesCleared.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'ResetResult', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
