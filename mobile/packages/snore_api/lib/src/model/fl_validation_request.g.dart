// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'fl_validation_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$FlValidationRequest extends FlValidationRequest {
  @override
  final Date fromDate;
  @override
  final Date toDate;

  factory _$FlValidationRequest(
          [void Function(FlValidationRequestBuilder)? updates]) =>
      (FlValidationRequestBuilder()..update(updates))._build();

  _$FlValidationRequest._({required this.fromDate, required this.toDate})
      : super._();
  @override
  FlValidationRequest rebuild(
          void Function(FlValidationRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  FlValidationRequestBuilder toBuilder() =>
      FlValidationRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is FlValidationRequest &&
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
    return (newBuiltValueToStringHelper(r'FlValidationRequest')
          ..add('fromDate', fromDate)
          ..add('toDate', toDate))
        .toString();
  }
}

class FlValidationRequestBuilder
    implements Builder<FlValidationRequest, FlValidationRequestBuilder> {
  _$FlValidationRequest? _$v;

  Date? _fromDate;
  Date? get fromDate => _$this._fromDate;
  set fromDate(Date? fromDate) => _$this._fromDate = fromDate;

  Date? _toDate;
  Date? get toDate => _$this._toDate;
  set toDate(Date? toDate) => _$this._toDate = toDate;

  FlValidationRequestBuilder() {
    FlValidationRequest._defaults(this);
  }

  FlValidationRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _fromDate = $v.fromDate;
      _toDate = $v.toDate;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(FlValidationRequest other) {
    _$v = other as _$FlValidationRequest;
  }

  @override
  void update(void Function(FlValidationRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  FlValidationRequest build() => _build();

  _$FlValidationRequest _build() {
    final _$result = _$v ??
        _$FlValidationRequest._(
          fromDate: BuiltValueNullFieldError.checkNotNull(
              fromDate, r'FlValidationRequest', 'fromDate'),
          toDate: BuiltValueNullFieldError.checkNotNull(
              toDate, r'FlValidationRequest', 'toDate'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
