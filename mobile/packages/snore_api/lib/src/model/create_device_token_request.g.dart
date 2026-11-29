// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'create_device_token_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$CreateDeviceTokenRequest extends CreateDeviceTokenRequest {
  @override
  final String name;
  @override
  final int? syncProfileId;

  factory _$CreateDeviceTokenRequest(
          [void Function(CreateDeviceTokenRequestBuilder)? updates]) =>
      (CreateDeviceTokenRequestBuilder()..update(updates))._build();

  _$CreateDeviceTokenRequest._({required this.name, this.syncProfileId})
      : super._();
  @override
  CreateDeviceTokenRequest rebuild(
          void Function(CreateDeviceTokenRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  CreateDeviceTokenRequestBuilder toBuilder() =>
      CreateDeviceTokenRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is CreateDeviceTokenRequest &&
        name == other.name &&
        syncProfileId == other.syncProfileId;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, name.hashCode);
    _$hash = $jc(_$hash, syncProfileId.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'CreateDeviceTokenRequest')
          ..add('name', name)
          ..add('syncProfileId', syncProfileId))
        .toString();
  }
}

class CreateDeviceTokenRequestBuilder
    implements
        Builder<CreateDeviceTokenRequest, CreateDeviceTokenRequestBuilder> {
  _$CreateDeviceTokenRequest? _$v;

  String? _name;
  String? get name => _$this._name;
  set name(String? name) => _$this._name = name;

  int? _syncProfileId;
  int? get syncProfileId => _$this._syncProfileId;
  set syncProfileId(int? syncProfileId) =>
      _$this._syncProfileId = syncProfileId;

  CreateDeviceTokenRequestBuilder() {
    CreateDeviceTokenRequest._defaults(this);
  }

  CreateDeviceTokenRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _name = $v.name;
      _syncProfileId = $v.syncProfileId;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(CreateDeviceTokenRequest other) {
    _$v = other as _$CreateDeviceTokenRequest;
  }

  @override
  void update(void Function(CreateDeviceTokenRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  CreateDeviceTokenRequest build() => _build();

  _$CreateDeviceTokenRequest _build() {
    final _$result = _$v ??
        _$CreateDeviceTokenRequest._(
          name: BuiltValueNullFieldError.checkNotNull(
              name, r'CreateDeviceTokenRequest', 'name'),
          syncProfileId: syncProfileId,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
