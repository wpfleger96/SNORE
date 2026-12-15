// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'rename_profile_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$RenameProfileRequest extends RenameProfileRequest {
  @override
  final bool? default_;
  @override
  final num? heightCm;
  @override
  final String? name;
  @override
  final String? timezone;

  factory _$RenameProfileRequest(
          [void Function(RenameProfileRequestBuilder)? updates]) =>
      (RenameProfileRequestBuilder()..update(updates))._build();

  _$RenameProfileRequest._(
      {this.default_, this.heightCm, this.name, this.timezone})
      : super._();
  @override
  RenameProfileRequest rebuild(
          void Function(RenameProfileRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  RenameProfileRequestBuilder toBuilder() =>
      RenameProfileRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is RenameProfileRequest &&
        default_ == other.default_ &&
        heightCm == other.heightCm &&
        name == other.name &&
        timezone == other.timezone;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, default_.hashCode);
    _$hash = $jc(_$hash, heightCm.hashCode);
    _$hash = $jc(_$hash, name.hashCode);
    _$hash = $jc(_$hash, timezone.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'RenameProfileRequest')
          ..add('default_', default_)
          ..add('heightCm', heightCm)
          ..add('name', name)
          ..add('timezone', timezone))
        .toString();
  }
}

class RenameProfileRequestBuilder
    implements Builder<RenameProfileRequest, RenameProfileRequestBuilder> {
  _$RenameProfileRequest? _$v;

  bool? _default_;
  bool? get default_ => _$this._default_;
  set default_(bool? default_) => _$this._default_ = default_;

  num? _heightCm;
  num? get heightCm => _$this._heightCm;
  set heightCm(num? heightCm) => _$this._heightCm = heightCm;

  String? _name;
  String? get name => _$this._name;
  set name(String? name) => _$this._name = name;

  String? _timezone;
  String? get timezone => _$this._timezone;
  set timezone(String? timezone) => _$this._timezone = timezone;

  RenameProfileRequestBuilder() {
    RenameProfileRequest._defaults(this);
  }

  RenameProfileRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _default_ = $v.default_;
      _heightCm = $v.heightCm;
      _name = $v.name;
      _timezone = $v.timezone;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(RenameProfileRequest other) {
    _$v = other as _$RenameProfileRequest;
  }

  @override
  void update(void Function(RenameProfileRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  RenameProfileRequest build() => _build();

  _$RenameProfileRequest _build() {
    final _$result = _$v ??
        _$RenameProfileRequest._(
          default_: default_,
          heightCm: heightCm,
          name: name,
          timezone: timezone,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
