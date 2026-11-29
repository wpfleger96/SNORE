// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'rera_validation_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$ReraValidationRequest extends ReraValidationRequest {
  @override
  final Date fromDate;
  @override
  final Date toDate;

  factory _$ReraValidationRequest(
          [void Function(ReraValidationRequestBuilder)? updates]) =>
      (ReraValidationRequestBuilder()..update(updates))._build();

  _$ReraValidationRequest._({required this.fromDate, required this.toDate})
      : super._();
  @override
  ReraValidationRequest rebuild(
          void Function(ReraValidationRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  ReraValidationRequestBuilder toBuilder() =>
      ReraValidationRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is ReraValidationRequest &&
        fromDate == other.fromDate &&
        toDate == other.toDate;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, fromDate.hashCode);
    _$hash = $jc(_$hash, toDate.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'ReraValidationRequest')
          ..add('fromDate', fromDate)
          ..add('toDate', toDate))
        .toString();
  }
}

class ReraValidationRequestBuilder
    implements Builder<ReraValidationRequest, ReraValidationRequestBuilder> {
  _$ReraValidationRequest? _$v;

  Date? _fromDate;
  Date? get fromDate => _$this._fromDate;
  set fromDate(Date? fromDate) => _$this._fromDate = fromDate;

  Date? _toDate;
  Date? get toDate => _$this._toDate;
  set toDate(Date? toDate) => _$this._toDate = toDate;

  ReraValidationRequestBuilder() {
    ReraValidationRequest._defaults(this);
  }

  ReraValidationRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _fromDate = $v.fromDate;
      _toDate = $v.toDate;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(ReraValidationRequest other) {
    _$v = other as _$ReraValidationRequest;
  }

  @override
  void update(void Function(ReraValidationRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  ReraValidationRequest build() => _build();

  _$ReraValidationRequest _build() {
    final _$result = _$v ??
        _$ReraValidationRequest._(
          fromDate: BuiltValueNullFieldError.checkNotNull(
              fromDate, r'ReraValidationRequest', 'fromDate'),
          toDate: BuiltValueNullFieldError.checkNotNull(
              toDate, r'ReraValidationRequest', 'toDate'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
