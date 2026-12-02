// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'session_enabled_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$SessionEnabledRequest extends SessionEnabledRequest {
  @override
  final bool enabled;

  factory _$SessionEnabledRequest(
          [void Function(SessionEnabledRequestBuilder)? updates]) =>
      (SessionEnabledRequestBuilder()..update(updates))._build();

  _$SessionEnabledRequest._({required this.enabled}) : super._();
  @override
  SessionEnabledRequest rebuild(
          void Function(SessionEnabledRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  SessionEnabledRequestBuilder toBuilder() =>
      SessionEnabledRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is SessionEnabledRequest && enabled == other.enabled;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, enabled.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'SessionEnabledRequest')
          ..add('enabled', enabled))
        .toString();
  }
}

class SessionEnabledRequestBuilder
    implements Builder<SessionEnabledRequest, SessionEnabledRequestBuilder> {
  _$SessionEnabledRequest? _$v;

  bool? _enabled;
  bool? get enabled => _$this._enabled;
  set enabled(bool? enabled) => _$this._enabled = enabled;

  SessionEnabledRequestBuilder() {
    SessionEnabledRequest._defaults(this);
  }

  SessionEnabledRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _enabled = $v.enabled;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(SessionEnabledRequest other) {
    _$v = other as _$SessionEnabledRequest;
  }

  @override
  void update(void Function(SessionEnabledRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  SessionEnabledRequest build() => _build();

  _$SessionEnabledRequest _build() {
    final _$result = _$v ??
        _$SessionEnabledRequest._(
          enabled: BuiltValueNullFieldError.checkNotNull(
              enabled, r'SessionEnabledRequest', 'enabled'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
