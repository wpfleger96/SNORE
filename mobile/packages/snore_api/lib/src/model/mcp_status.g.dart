// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'mcp_status.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$McpStatus extends McpStatus {
  @override
  final String? authProvider;
  @override
  final String? disabledReason;
  @override
  final bool enabled;
  @override
  final String? endpointUrl;
  @override
  final int linkedGoogleIdentities;
  @override
  final String? transport;

  factory _$McpStatus([void Function(McpStatusBuilder)? updates]) =>
      (McpStatusBuilder()..update(updates))._build();

  _$McpStatus._(
      {this.authProvider,
      this.disabledReason,
      required this.enabled,
      this.endpointUrl,
      required this.linkedGoogleIdentities,
      this.transport})
      : super._();
  @override
  McpStatus rebuild(void Function(McpStatusBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  McpStatusBuilder toBuilder() => McpStatusBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is McpStatus &&
        authProvider == other.authProvider &&
        disabledReason == other.disabledReason &&
        enabled == other.enabled &&
        endpointUrl == other.endpointUrl &&
        linkedGoogleIdentities == other.linkedGoogleIdentities &&
        transport == other.transport;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, authProvider.hashCode);
    _$hash = $jc(_$hash, disabledReason.hashCode);
    _$hash = $jc(_$hash, enabled.hashCode);
    _$hash = $jc(_$hash, endpointUrl.hashCode);
    _$hash = $jc(_$hash, linkedGoogleIdentities.hashCode);
    _$hash = $jc(_$hash, transport.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'McpStatus')
          ..add('authProvider', authProvider)
          ..add('disabledReason', disabledReason)
          ..add('enabled', enabled)
          ..add('endpointUrl', endpointUrl)
          ..add('linkedGoogleIdentities', linkedGoogleIdentities)
          ..add('transport', transport))
        .toString();
  }
}

class McpStatusBuilder implements Builder<McpStatus, McpStatusBuilder> {
  _$McpStatus? _$v;

  String? _authProvider;
  String? get authProvider => _$this._authProvider;
  set authProvider(String? authProvider) => _$this._authProvider = authProvider;

  String? _disabledReason;
  String? get disabledReason => _$this._disabledReason;
  set disabledReason(String? disabledReason) =>
      _$this._disabledReason = disabledReason;

  bool? _enabled;
  bool? get enabled => _$this._enabled;
  set enabled(bool? enabled) => _$this._enabled = enabled;

  String? _endpointUrl;
  String? get endpointUrl => _$this._endpointUrl;
  set endpointUrl(String? endpointUrl) => _$this._endpointUrl = endpointUrl;

  int? _linkedGoogleIdentities;
  int? get linkedGoogleIdentities => _$this._linkedGoogleIdentities;
  set linkedGoogleIdentities(int? linkedGoogleIdentities) =>
      _$this._linkedGoogleIdentities = linkedGoogleIdentities;

  String? _transport;
  String? get transport => _$this._transport;
  set transport(String? transport) => _$this._transport = transport;

  McpStatusBuilder() {
    McpStatus._defaults(this);
  }

  McpStatusBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _authProvider = $v.authProvider;
      _disabledReason = $v.disabledReason;
      _enabled = $v.enabled;
      _endpointUrl = $v.endpointUrl;
      _linkedGoogleIdentities = $v.linkedGoogleIdentities;
      _transport = $v.transport;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(McpStatus other) {
    _$v = other as _$McpStatus;
  }

  @override
  void update(void Function(McpStatusBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  McpStatus build() => _build();

  _$McpStatus _build() {
    final _$result = _$v ??
        _$McpStatus._(
          authProvider: authProvider,
          disabledReason: disabledReason,
          enabled: BuiltValueNullFieldError.checkNotNull(
              enabled, r'McpStatus', 'enabled'),
          endpointUrl: endpointUrl,
          linkedGoogleIdentities: BuiltValueNullFieldError.checkNotNull(
              linkedGoogleIdentities, r'McpStatus', 'linkedGoogleIdentities'),
          transport: transport,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
