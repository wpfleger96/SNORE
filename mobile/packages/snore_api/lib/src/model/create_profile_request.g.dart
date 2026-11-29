// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'create_profile_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$CreateProfileRequest extends CreateProfileRequest {
  @override
  final String name;

  factory _$CreateProfileRequest(
          [void Function(CreateProfileRequestBuilder)? updates]) =>
      (CreateProfileRequestBuilder()..update(updates))._build();

  _$CreateProfileRequest._({required this.name}) : super._();
  @override
  CreateProfileRequest rebuild(
          void Function(CreateProfileRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  CreateProfileRequestBuilder toBuilder() =>
      CreateProfileRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is CreateProfileRequest && name == other.name;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, name.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'CreateProfileRequest')
          ..add('name', name))
        .toString();
  }
}

class CreateProfileRequestBuilder
    implements Builder<CreateProfileRequest, CreateProfileRequestBuilder> {
  _$CreateProfileRequest? _$v;

  String? _name;
  String? get name => _$this._name;
  set name(String? name) => _$this._name = name;

  CreateProfileRequestBuilder() {
    CreateProfileRequest._defaults(this);
  }

  CreateProfileRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _name = $v.name;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(CreateProfileRequest other) {
    _$v = other as _$CreateProfileRequest;
  }

  @override
  void update(void Function(CreateProfileRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  CreateProfileRequest build() => _build();

  _$CreateProfileRequest _build() {
    final _$result = _$v ??
        _$CreateProfileRequest._(
          name: BuiltValueNullFieldError.checkNotNull(
              name, r'CreateProfileRequest', 'name'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
