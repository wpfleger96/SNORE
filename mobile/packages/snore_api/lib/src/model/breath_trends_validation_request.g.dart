// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'breath_trends_validation_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$BreathTrendsValidationRequest extends BreathTrendsValidationRequest {
  @override
  final Date fromDate;
  @override
  final Date toDate;

  factory _$BreathTrendsValidationRequest(
          [void Function(BreathTrendsValidationRequestBuilder)? updates]) =>
      (BreathTrendsValidationRequestBuilder()..update(updates))._build();

  _$BreathTrendsValidationRequest._(
      {required this.fromDate, required this.toDate})
      : super._();
  @override
  BreathTrendsValidationRequest rebuild(
          void Function(BreathTrendsValidationRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  BreathTrendsValidationRequestBuilder toBuilder() =>
      BreathTrendsValidationRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is BreathTrendsValidationRequest &&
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
    return (newBuiltValueToStringHelper(r'BreathTrendsValidationRequest')
          ..add('fromDate', fromDate)
          ..add('toDate', toDate))
        .toString();
  }
}

class BreathTrendsValidationRequestBuilder
    implements
        Builder<BreathTrendsValidationRequest,
            BreathTrendsValidationRequestBuilder> {
  _$BreathTrendsValidationRequest? _$v;

  Date? _fromDate;
  Date? get fromDate => _$this._fromDate;
  set fromDate(Date? fromDate) => _$this._fromDate = fromDate;

  Date? _toDate;
  Date? get toDate => _$this._toDate;
  set toDate(Date? toDate) => _$this._toDate = toDate;

  BreathTrendsValidationRequestBuilder() {
    BreathTrendsValidationRequest._defaults(this);
  }

  BreathTrendsValidationRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _fromDate = $v.fromDate;
      _toDate = $v.toDate;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(BreathTrendsValidationRequest other) {
    _$v = other as _$BreathTrendsValidationRequest;
  }

  @override
  void update(void Function(BreathTrendsValidationRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  BreathTrendsValidationRequest build() => _build();

  _$BreathTrendsValidationRequest _build() {
    final _$result = _$v ??
        _$BreathTrendsValidationRequest._(
          fromDate: BuiltValueNullFieldError.checkNotNull(
              fromDate, r'BreathTrendsValidationRequest', 'fromDate'),
          toDate: BuiltValueNullFieldError.checkNotNull(
              toDate, r'BreathTrendsValidationRequest', 'toDate'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
