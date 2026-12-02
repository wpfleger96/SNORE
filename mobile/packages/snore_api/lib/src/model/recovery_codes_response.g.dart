// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'recovery_codes_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$RecoveryCodesResponse extends RecoveryCodesResponse {
  @override
  final BuiltList<String> recoveryCodes;

  factory _$RecoveryCodesResponse(
          [void Function(RecoveryCodesResponseBuilder)? updates]) =>
      (RecoveryCodesResponseBuilder()..update(updates))._build();

  _$RecoveryCodesResponse._({required this.recoveryCodes}) : super._();
  @override
  RecoveryCodesResponse rebuild(
          void Function(RecoveryCodesResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  RecoveryCodesResponseBuilder toBuilder() =>
      RecoveryCodesResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is RecoveryCodesResponse &&
        recoveryCodes == other.recoveryCodes;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, recoveryCodes.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'RecoveryCodesResponse')
          ..add('recoveryCodes', recoveryCodes))
        .toString();
  }
}

class RecoveryCodesResponseBuilder
    implements Builder<RecoveryCodesResponse, RecoveryCodesResponseBuilder> {
  _$RecoveryCodesResponse? _$v;

  ListBuilder<String>? _recoveryCodes;
  ListBuilder<String> get recoveryCodes =>
      _$this._recoveryCodes ??= ListBuilder<String>();
  set recoveryCodes(ListBuilder<String>? recoveryCodes) =>
      _$this._recoveryCodes = recoveryCodes;

  RecoveryCodesResponseBuilder() {
    RecoveryCodesResponse._defaults(this);
  }

  RecoveryCodesResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _recoveryCodes = $v.recoveryCodes.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(RecoveryCodesResponse other) {
    _$v = other as _$RecoveryCodesResponse;
  }

  @override
  void update(void Function(RecoveryCodesResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  RecoveryCodesResponse build() => _build();

  _$RecoveryCodesResponse _build() {
    _$RecoveryCodesResponse _$result;
    try {
      _$result = _$v ??
          _$RecoveryCodesResponse._(
            recoveryCodes: recoveryCodes.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'recoveryCodes';
        recoveryCodes.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'RecoveryCodesResponse', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
