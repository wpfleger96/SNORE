// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'bulk_delete_preview_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$BulkDeletePreviewRequest extends BulkDeletePreviewRequest {
  @override
  final bool? deleteAll;
  @override
  final String? device;
  @override
  final Date? fromDate;
  @override
  final BuiltList<int>? sessionIds;
  @override
  final Date? toDate;

  factory _$BulkDeletePreviewRequest(
          [void Function(BulkDeletePreviewRequestBuilder)? updates]) =>
      (BulkDeletePreviewRequestBuilder()..update(updates))._build();

  _$BulkDeletePreviewRequest._(
      {this.deleteAll,
      this.device,
      this.fromDate,
      this.sessionIds,
      this.toDate})
      : super._();
  @override
  BulkDeletePreviewRequest rebuild(
          void Function(BulkDeletePreviewRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  BulkDeletePreviewRequestBuilder toBuilder() =>
      BulkDeletePreviewRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is BulkDeletePreviewRequest &&
        deleteAll == other.deleteAll &&
        device == other.device &&
        fromDate == other.fromDate &&
        sessionIds == other.sessionIds &&
        toDate == other.toDate;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, deleteAll.hashCode);
    _$hash = $jc(_$hash, device.hashCode);
    _$hash = $jc(_$hash, fromDate.hashCode);
    _$hash = $jc(_$hash, sessionIds.hashCode);
    _$hash = $jc(_$hash, toDate.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'BulkDeletePreviewRequest')
          ..add('deleteAll', deleteAll)
          ..add('device', device)
          ..add('fromDate', fromDate)
          ..add('sessionIds', sessionIds)
          ..add('toDate', toDate))
        .toString();
  }
}

class BulkDeletePreviewRequestBuilder
    implements
        Builder<BulkDeletePreviewRequest, BulkDeletePreviewRequestBuilder> {
  _$BulkDeletePreviewRequest? _$v;

  bool? _deleteAll;
  bool? get deleteAll => _$this._deleteAll;
  set deleteAll(bool? deleteAll) => _$this._deleteAll = deleteAll;

  String? _device;
  String? get device => _$this._device;
  set device(String? device) => _$this._device = device;

  Date? _fromDate;
  Date? get fromDate => _$this._fromDate;
  set fromDate(Date? fromDate) => _$this._fromDate = fromDate;

  ListBuilder<int>? _sessionIds;
  ListBuilder<int> get sessionIds => _$this._sessionIds ??= ListBuilder<int>();
  set sessionIds(ListBuilder<int>? sessionIds) =>
      _$this._sessionIds = sessionIds;

  Date? _toDate;
  Date? get toDate => _$this._toDate;
  set toDate(Date? toDate) => _$this._toDate = toDate;

  BulkDeletePreviewRequestBuilder() {
    BulkDeletePreviewRequest._defaults(this);
  }

  BulkDeletePreviewRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _deleteAll = $v.deleteAll;
      _device = $v.device;
      _fromDate = $v.fromDate;
      _sessionIds = $v.sessionIds?.toBuilder();
      _toDate = $v.toDate;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(BulkDeletePreviewRequest other) {
    _$v = other as _$BulkDeletePreviewRequest;
  }

  @override
  void update(void Function(BulkDeletePreviewRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  BulkDeletePreviewRequest build() => _build();

  _$BulkDeletePreviewRequest _build() {
    _$BulkDeletePreviewRequest _$result;
    try {
      _$result = _$v ??
          _$BulkDeletePreviewRequest._(
            deleteAll: deleteAll,
            device: device,
            fromDate: fromDate,
            sessionIds: _sessionIds?.build(),
            toDate: toDate,
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'sessionIds';
        _sessionIds?.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'BulkDeletePreviewRequest', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
