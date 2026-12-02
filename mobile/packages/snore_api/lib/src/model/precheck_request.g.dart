// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'precheck_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$PrecheckRequest extends PrecheckRequest {
  @override
  final BuiltList<PrecheckFileEntry> files;
  @override
  final int? profileId;

  factory _$PrecheckRequest([void Function(PrecheckRequestBuilder)? updates]) =>
      (PrecheckRequestBuilder()..update(updates))._build();

  _$PrecheckRequest._({required this.files, this.profileId}) : super._();
  @override
  PrecheckRequest rebuild(void Function(PrecheckRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  PrecheckRequestBuilder toBuilder() => PrecheckRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is PrecheckRequest &&
        files == other.files &&
        profileId == other.profileId;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, files.hashCode);
    _$hash = $jc(_$hash, profileId.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'PrecheckRequest')
          ..add('files', files)
          ..add('profileId', profileId))
        .toString();
  }
}

class PrecheckRequestBuilder
    implements Builder<PrecheckRequest, PrecheckRequestBuilder> {
  _$PrecheckRequest? _$v;

  ListBuilder<PrecheckFileEntry>? _files;
  ListBuilder<PrecheckFileEntry> get files =>
      _$this._files ??= ListBuilder<PrecheckFileEntry>();
  set files(ListBuilder<PrecheckFileEntry>? files) => _$this._files = files;

  int? _profileId;
  int? get profileId => _$this._profileId;
  set profileId(int? profileId) => _$this._profileId = profileId;

  PrecheckRequestBuilder() {
    PrecheckRequest._defaults(this);
  }

  PrecheckRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _files = $v.files.toBuilder();
      _profileId = $v.profileId;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(PrecheckRequest other) {
    _$v = other as _$PrecheckRequest;
  }

  @override
  void update(void Function(PrecheckRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  PrecheckRequest build() => _build();

  _$PrecheckRequest _build() {
    _$PrecheckRequest _$result;
    try {
      _$result = _$v ??
          _$PrecheckRequest._(
            files: files.build(),
            profileId: profileId,
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'files';
        files.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'PrecheckRequest', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
