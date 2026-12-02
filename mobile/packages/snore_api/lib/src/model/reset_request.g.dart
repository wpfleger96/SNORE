// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'reset_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$ResetRequest extends ResetRequest {
  @override
  final bool? includeAccounts;

  factory _$ResetRequest([void Function(ResetRequestBuilder)? updates]) =>
      (ResetRequestBuilder()..update(updates))._build();

  _$ResetRequest._({this.includeAccounts}) : super._();
  @override
  ResetRequest rebuild(void Function(ResetRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  ResetRequestBuilder toBuilder() => ResetRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is ResetRequest && includeAccounts == other.includeAccounts;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, includeAccounts.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'ResetRequest')
          ..add('includeAccounts', includeAccounts))
        .toString();
  }
}

class ResetRequestBuilder
    implements Builder<ResetRequest, ResetRequestBuilder> {
  _$ResetRequest? _$v;

  bool? _includeAccounts;
  bool? get includeAccounts => _$this._includeAccounts;
  set includeAccounts(bool? includeAccounts) =>
      _$this._includeAccounts = includeAccounts;

  ResetRequestBuilder() {
    ResetRequest._defaults(this);
  }

  ResetRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _includeAccounts = $v.includeAccounts;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(ResetRequest other) {
    _$v = other as _$ResetRequest;
  }

  @override
  void update(void Function(ResetRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  ResetRequest build() => _build();

  _$ResetRequest _build() {
    final _$result = _$v ??
        _$ResetRequest._(
          includeAccounts: includeAccounts,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
