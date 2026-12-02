// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'totp_challenge_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$TotpChallengeRequest extends TotpChallengeRequest {
  @override
  final String code;
  @override
  final String pendingToken;

  factory _$TotpChallengeRequest(
          [void Function(TotpChallengeRequestBuilder)? updates]) =>
      (TotpChallengeRequestBuilder()..update(updates))._build();

  _$TotpChallengeRequest._({required this.code, required this.pendingToken})
      : super._();
  @override
  TotpChallengeRequest rebuild(
          void Function(TotpChallengeRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  TotpChallengeRequestBuilder toBuilder() =>
      TotpChallengeRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is TotpChallengeRequest &&
        code == other.code &&
        pendingToken == other.pendingToken;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, code.hashCode);
    _$hash = $jc(_$hash, pendingToken.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'TotpChallengeRequest')
          ..add('code', code)
          ..add('pendingToken', pendingToken))
        .toString();
  }
}

class TotpChallengeRequestBuilder
    implements Builder<TotpChallengeRequest, TotpChallengeRequestBuilder> {
  _$TotpChallengeRequest? _$v;

  String? _code;
  String? get code => _$this._code;
  set code(String? code) => _$this._code = code;

  String? _pendingToken;
  String? get pendingToken => _$this._pendingToken;
  set pendingToken(String? pendingToken) => _$this._pendingToken = pendingToken;

  TotpChallengeRequestBuilder() {
    TotpChallengeRequest._defaults(this);
  }

  TotpChallengeRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _code = $v.code;
      _pendingToken = $v.pendingToken;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(TotpChallengeRequest other) {
    _$v = other as _$TotpChallengeRequest;
  }

  @override
  void update(void Function(TotpChallengeRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  TotpChallengeRequest build() => _build();

  _$TotpChallengeRequest _build() {
    final _$result = _$v ??
        _$TotpChallengeRequest._(
          code: BuiltValueNullFieldError.checkNotNull(
              code, r'TotpChallengeRequest', 'code'),
          pendingToken: BuiltValueNullFieldError.checkNotNull(
              pendingToken, r'TotpChallengeRequest', 'pendingToken'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
