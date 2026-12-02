// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'apple_cross_validation_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$AppleCrossValidationRequest extends AppleCrossValidationRequest {
  @override
  final int? deviceId;
  @override
  final Date fromDate;
  @override
  final Date toDate;

  factory _$AppleCrossValidationRequest(
          [void Function(AppleCrossValidationRequestBuilder)? updates]) =>
      (AppleCrossValidationRequestBuilder()..update(updates))._build();

  _$AppleCrossValidationRequest._(
      {this.deviceId, required this.fromDate, required this.toDate})
      : super._();
  @override
  AppleCrossValidationRequest rebuild(
          void Function(AppleCrossValidationRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  AppleCrossValidationRequestBuilder toBuilder() =>
      AppleCrossValidationRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is AppleCrossValidationRequest &&
        deviceId == other.deviceId &&
        fromDate == other.fromDate &&
        toDate == other.toDate;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, deviceId.hashCode);
    _$hash = $jc(_$hash, fromDate.hashCode);
    _$hash = $jc(_$hash, toDate.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'AppleCrossValidationRequest')
          ..add('deviceId', deviceId)
          ..add('fromDate', fromDate)
          ..add('toDate', toDate))
        .toString();
  }
}

class AppleCrossValidationRequestBuilder
    implements
        Builder<AppleCrossValidationRequest,
            AppleCrossValidationRequestBuilder> {
  _$AppleCrossValidationRequest? _$v;

  int? _deviceId;
  int? get deviceId => _$this._deviceId;
  set deviceId(int? deviceId) => _$this._deviceId = deviceId;

  Date? _fromDate;
  Date? get fromDate => _$this._fromDate;
  set fromDate(Date? fromDate) => _$this._fromDate = fromDate;

  Date? _toDate;
  Date? get toDate => _$this._toDate;
  set toDate(Date? toDate) => _$this._toDate = toDate;

  AppleCrossValidationRequestBuilder() {
    AppleCrossValidationRequest._defaults(this);
  }

  AppleCrossValidationRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _deviceId = $v.deviceId;
      _fromDate = $v.fromDate;
      _toDate = $v.toDate;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(AppleCrossValidationRequest other) {
    _$v = other as _$AppleCrossValidationRequest;
  }

  @override
  void update(void Function(AppleCrossValidationRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  AppleCrossValidationRequest build() => _build();

  _$AppleCrossValidationRequest _build() {
    final _$result = _$v ??
        _$AppleCrossValidationRequest._(
          deviceId: deviceId,
          fromDate: BuiltValueNullFieldError.checkNotNull(
              fromDate, r'AppleCrossValidationRequest', 'fromDate'),
          toDate: BuiltValueNullFieldError.checkNotNull(
              toDate, r'AppleCrossValidationRequest', 'toDate'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
