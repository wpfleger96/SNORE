// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'sync_profile_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$SyncProfileRequest extends SyncProfileRequest {
  @override
  final int? profileId;

  factory _$SyncProfileRequest(
          [void Function(SyncProfileRequestBuilder)? updates]) =>
      (SyncProfileRequestBuilder()..update(updates))._build();

  _$SyncProfileRequest._({this.profileId}) : super._();
  @override
  SyncProfileRequest rebuild(
          void Function(SyncProfileRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  SyncProfileRequestBuilder toBuilder() =>
      SyncProfileRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is SyncProfileRequest && profileId == other.profileId;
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
    return (newBuiltValueToStringHelper(r'SyncProfileRequest')
          ..add('profileId', profileId))
        .toString();
  }
}

class SyncProfileRequestBuilder
    implements Builder<SyncProfileRequest, SyncProfileRequestBuilder> {
  _$SyncProfileRequest? _$v;

  int? _profileId;
  int? get profileId => _$this._profileId;
  set profileId(int? profileId) => _$this._profileId = profileId;

  SyncProfileRequestBuilder() {
    SyncProfileRequest._defaults(this);
  }

  SyncProfileRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _profileId = $v.profileId;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(SyncProfileRequest other) {
    _$v = other as _$SyncProfileRequest;
  }

  @override
  void update(void Function(SyncProfileRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  SyncProfileRequest build() => _build();

  _$SyncProfileRequest _build() {
    final _$result = _$v ??
        _$SyncProfileRequest._(
          profileId: profileId,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
