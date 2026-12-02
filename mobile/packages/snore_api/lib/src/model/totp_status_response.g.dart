// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'totp_status_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$TotpStatusResponse extends TotpStatusResponse {
  @override
  final bool enabled;
  @override
  final DateTime? enabledAt;
  @override
  final int? recoveryCodesRemaining;

  factory _$TotpStatusResponse(
          [void Function(TotpStatusResponseBuilder)? updates]) =>
      (TotpStatusResponseBuilder()..update(updates))._build();

  _$TotpStatusResponse._(
      {required this.enabled, this.enabledAt, this.recoveryCodesRemaining})
      : super._();
  @override
  TotpStatusResponse rebuild(
          void Function(TotpStatusResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  TotpStatusResponseBuilder toBuilder() =>
      TotpStatusResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is TotpStatusResponse &&
        enabled == other.enabled &&
        enabledAt == other.enabledAt &&
        recoveryCodesRemaining == other.recoveryCodesRemaining;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, enabled.hashCode);
    _$hash = $jc(_$hash, enabledAt.hashCode);
    _$hash = $jc(_$hash, recoveryCodesRemaining.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'TotpStatusResponse')
          ..add('enabled', enabled)
          ..add('enabledAt', enabledAt)
          ..add('recoveryCodesRemaining', recoveryCodesRemaining))
        .toString();
  }
}

class TotpStatusResponseBuilder
    implements Builder<TotpStatusResponse, TotpStatusResponseBuilder> {
  _$TotpStatusResponse? _$v;

  bool? _enabled;
  bool? get enabled => _$this._enabled;
  set enabled(bool? enabled) => _$this._enabled = enabled;

  DateTime? _enabledAt;
  DateTime? get enabledAt => _$this._enabledAt;
  set enabledAt(DateTime? enabledAt) => _$this._enabledAt = enabledAt;

  int? _recoveryCodesRemaining;
  int? get recoveryCodesRemaining => _$this._recoveryCodesRemaining;
  set recoveryCodesRemaining(int? recoveryCodesRemaining) =>
      _$this._recoveryCodesRemaining = recoveryCodesRemaining;

  TotpStatusResponseBuilder() {
    TotpStatusResponse._defaults(this);
  }

  TotpStatusResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _enabled = $v.enabled;
      _enabledAt = $v.enabledAt;
      _recoveryCodesRemaining = $v.recoveryCodesRemaining;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(TotpStatusResponse other) {
    _$v = other as _$TotpStatusResponse;
  }

  @override
  void update(void Function(TotpStatusResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  TotpStatusResponse build() => _build();

  _$TotpStatusResponse _build() {
    final _$result = _$v ??
        _$TotpStatusResponse._(
          enabled: BuiltValueNullFieldError.checkNotNull(
              enabled, r'TotpStatusResponse', 'enabled'),
          enabledAt: enabledAt,
          recoveryCodesRemaining: recoveryCodesRemaining,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
