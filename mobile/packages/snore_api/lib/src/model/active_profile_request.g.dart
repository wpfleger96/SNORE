// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'active_profile_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$ActiveProfileRequest extends ActiveProfileRequest {
  @override
  final int profileId;

  factory _$ActiveProfileRequest(
          [void Function(ActiveProfileRequestBuilder)? updates]) =>
      (ActiveProfileRequestBuilder()..update(updates))._build();

  _$ActiveProfileRequest._({required this.profileId}) : super._();
  @override
  ActiveProfileRequest rebuild(
          void Function(ActiveProfileRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  ActiveProfileRequestBuilder toBuilder() =>
      ActiveProfileRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is ActiveProfileRequest && profileId == other.profileId;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, profileId.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'ActiveProfileRequest')
          ..add('profileId', profileId))
        .toString();
  }
}

class ActiveProfileRequestBuilder
    implements Builder<ActiveProfileRequest, ActiveProfileRequestBuilder> {
  _$ActiveProfileRequest? _$v;

  int? _profileId;
  int? get profileId => _$this._profileId;
  set profileId(int? profileId) => _$this._profileId = profileId;

  ActiveProfileRequestBuilder() {
    ActiveProfileRequest._defaults(this);
  }

  ActiveProfileRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _profileId = $v.profileId;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(ActiveProfileRequest other) {
    _$v = other as _$ActiveProfileRequest;
  }

  @override
  void update(void Function(ActiveProfileRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  ActiveProfileRequest build() => _build();

  _$ActiveProfileRequest _build() {
    final _$result = _$v ??
        _$ActiveProfileRequest._(
          profileId: BuiltValueNullFieldError.checkNotNull(
              profileId, r'ActiveProfileRequest', 'profileId'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
