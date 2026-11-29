// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'vacuum_result.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$VacuumResult extends VacuumResult {
  @override
  final num sizeAfterMb;
  @override
  final num sizeBeforeMb;
  @override
  final String status;

  factory _$VacuumResult([void Function(VacuumResultBuilder)? updates]) =>
      (VacuumResultBuilder()..update(updates))._build();

  _$VacuumResult._(
      {required this.sizeAfterMb,
      required this.sizeBeforeMb,
      required this.status})
      : super._();
  @override
  VacuumResult rebuild(void Function(VacuumResultBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  VacuumResultBuilder toBuilder() => VacuumResultBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is VacuumResult &&
        sizeAfterMb == other.sizeAfterMb &&
        sizeBeforeMb == other.sizeBeforeMb &&
        status == other.status;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, sizeAfterMb.hashCode);
    _$hash = $jc(_$hash, sizeBeforeMb.hashCode);
    _$hash = $jc(_$hash, status.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'VacuumResult')
          ..add('sizeAfterMb', sizeAfterMb)
          ..add('sizeBeforeMb', sizeBeforeMb)
          ..add('status', status))
        .toString();
  }
}

class VacuumResultBuilder
    implements Builder<VacuumResult, VacuumResultBuilder> {
  _$VacuumResult? _$v;

  num? _sizeAfterMb;
  num? get sizeAfterMb => _$this._sizeAfterMb;
  set sizeAfterMb(num? sizeAfterMb) => _$this._sizeAfterMb = sizeAfterMb;

  num? _sizeBeforeMb;
  num? get sizeBeforeMb => _$this._sizeBeforeMb;
  set sizeBeforeMb(num? sizeBeforeMb) => _$this._sizeBeforeMb = sizeBeforeMb;

  String? _status;
  String? get status => _$this._status;
  set status(String? status) => _$this._status = status;

  VacuumResultBuilder() {
    VacuumResult._defaults(this);
  }

  VacuumResultBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _sizeAfterMb = $v.sizeAfterMb;
      _sizeBeforeMb = $v.sizeBeforeMb;
      _status = $v.status;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(VacuumResult other) {
    _$v = other as _$VacuumResult;
  }

  @override
  void update(void Function(VacuumResultBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  VacuumResult build() => _build();

  _$VacuumResult _build() {
    final _$result = _$v ??
        _$VacuumResult._(
          sizeAfterMb: BuiltValueNullFieldError.checkNotNull(
              sizeAfterMb, r'VacuumResult', 'sizeAfterMb'),
          sizeBeforeMb: BuiltValueNullFieldError.checkNotNull(
              sizeBeforeMb, r'VacuumResult', 'sizeBeforeMb'),
          status: BuiltValueNullFieldError.checkNotNull(
              status, r'VacuumResult', 'status'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
