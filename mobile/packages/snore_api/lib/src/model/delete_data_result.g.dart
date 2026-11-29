// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'delete_data_result.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$DeleteDataResult extends DeleteDataResult {
  @override
  final int devicesDeleted;
  @override
  final int importJobsDeleted;
  @override
  final int profilesProcessed;
  @override
  final num sizeAfterMb;
  @override
  final num sizeBeforeMb;
  @override
  final String status;

  factory _$DeleteDataResult(
          [void Function(DeleteDataResultBuilder)? updates]) =>
      (DeleteDataResultBuilder()..update(updates))._build();

  _$DeleteDataResult._(
      {required this.devicesDeleted,
      required this.importJobsDeleted,
      required this.profilesProcessed,
      required this.sizeAfterMb,
      required this.sizeBeforeMb,
      required this.status})
      : super._();
  @override
  DeleteDataResult rebuild(void Function(DeleteDataResultBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  DeleteDataResultBuilder toBuilder() =>
      DeleteDataResultBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is DeleteDataResult &&
        devicesDeleted == other.devicesDeleted &&
        importJobsDeleted == other.importJobsDeleted &&
        profilesProcessed == other.profilesProcessed &&
        sizeAfterMb == other.sizeAfterMb &&
        sizeBeforeMb == other.sizeBeforeMb &&
        status == other.status;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, devicesDeleted.hashCode);
    _$hash = $jc(_$hash, importJobsDeleted.hashCode);
    _$hash = $jc(_$hash, profilesProcessed.hashCode);
    _$hash = $jc(_$hash, sizeAfterMb.hashCode);
    _$hash = $jc(_$hash, sizeBeforeMb.hashCode);
    _$hash = $jc(_$hash, status.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'DeleteDataResult')
          ..add('devicesDeleted', devicesDeleted)
          ..add('importJobsDeleted', importJobsDeleted)
          ..add('profilesProcessed', profilesProcessed)
          ..add('sizeAfterMb', sizeAfterMb)
          ..add('sizeBeforeMb', sizeBeforeMb)
          ..add('status', status))
        .toString();
  }
}

class DeleteDataResultBuilder
    implements Builder<DeleteDataResult, DeleteDataResultBuilder> {
  _$DeleteDataResult? _$v;

  int? _devicesDeleted;
  int? get devicesDeleted => _$this._devicesDeleted;
  set devicesDeleted(int? devicesDeleted) =>
      _$this._devicesDeleted = devicesDeleted;

  int? _importJobsDeleted;
  int? get importJobsDeleted => _$this._importJobsDeleted;
  set importJobsDeleted(int? importJobsDeleted) =>
      _$this._importJobsDeleted = importJobsDeleted;

  int? _profilesProcessed;
  int? get profilesProcessed => _$this._profilesProcessed;
  set profilesProcessed(int? profilesProcessed) =>
      _$this._profilesProcessed = profilesProcessed;

  num? _sizeAfterMb;
  num? get sizeAfterMb => _$this._sizeAfterMb;
  set sizeAfterMb(num? sizeAfterMb) => _$this._sizeAfterMb = sizeAfterMb;

  num? _sizeBeforeMb;
  num? get sizeBeforeMb => _$this._sizeBeforeMb;
  set sizeBeforeMb(num? sizeBeforeMb) => _$this._sizeBeforeMb = sizeBeforeMb;

  String? _status;
  String? get status => _$this._status;
  set status(String? status) => _$this._status = status;

  DeleteDataResultBuilder() {
    DeleteDataResult._defaults(this);
  }

  DeleteDataResultBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _devicesDeleted = $v.devicesDeleted;
      _importJobsDeleted = $v.importJobsDeleted;
      _profilesProcessed = $v.profilesProcessed;
      _sizeAfterMb = $v.sizeAfterMb;
      _sizeBeforeMb = $v.sizeBeforeMb;
      _status = $v.status;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(DeleteDataResult other) {
    _$v = other as _$DeleteDataResult;
  }

  @override
  void update(void Function(DeleteDataResultBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  DeleteDataResult build() => _build();

  _$DeleteDataResult _build() {
    final _$result = _$v ??
        _$DeleteDataResult._(
          devicesDeleted: BuiltValueNullFieldError.checkNotNull(
              devicesDeleted, r'DeleteDataResult', 'devicesDeleted'),
          importJobsDeleted: BuiltValueNullFieldError.checkNotNull(
              importJobsDeleted, r'DeleteDataResult', 'importJobsDeleted'),
          profilesProcessed: BuiltValueNullFieldError.checkNotNull(
              profilesProcessed, r'DeleteDataResult', 'profilesProcessed'),
          sizeAfterMb: BuiltValueNullFieldError.checkNotNull(
              sizeAfterMb, r'DeleteDataResult', 'sizeAfterMb'),
          sizeBeforeMb: BuiltValueNullFieldError.checkNotNull(
              sizeBeforeMb, r'DeleteDataResult', 'sizeBeforeMb'),
          status: BuiltValueNullFieldError.checkNotNull(
              status, r'DeleteDataResult', 'status'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
