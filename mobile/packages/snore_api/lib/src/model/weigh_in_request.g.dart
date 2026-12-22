// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'weigh_in_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$WeighInRequest extends WeighInRequest {
  @override
  final DateTime measuredAt;
  @override
  final num weightKg;

  factory _$WeighInRequest([void Function(WeighInRequestBuilder)? updates]) =>
      (WeighInRequestBuilder()..update(updates))._build();

  _$WeighInRequest._({required this.measuredAt, required this.weightKg})
      : super._();
  @override
  WeighInRequest rebuild(void Function(WeighInRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  WeighInRequestBuilder toBuilder() => WeighInRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is WeighInRequest &&
        measuredAt == other.measuredAt &&
        weightKg == other.weightKg;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, measuredAt.hashCode);
    _$hash = $jc(_$hash, weightKg.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'WeighInRequest')
          ..add('measuredAt', measuredAt)
          ..add('weightKg', weightKg))
        .toString();
  }
}

class WeighInRequestBuilder
    implements Builder<WeighInRequest, WeighInRequestBuilder> {
  _$WeighInRequest? _$v;

  DateTime? _measuredAt;
  DateTime? get measuredAt => _$this._measuredAt;
  set measuredAt(DateTime? measuredAt) => _$this._measuredAt = measuredAt;

  num? _weightKg;
  num? get weightKg => _$this._weightKg;
  set weightKg(num? weightKg) => _$this._weightKg = weightKg;

  WeighInRequestBuilder() {
    WeighInRequest._defaults(this);
  }

  WeighInRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _measuredAt = $v.measuredAt;
      _weightKg = $v.weightKg;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(WeighInRequest other) {
    _$v = other as _$WeighInRequest;
  }

  @override
  void update(void Function(WeighInRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  WeighInRequest build() => _build();

  _$WeighInRequest _build() {
    final _$result = _$v ??
        _$WeighInRequest._(
          measuredAt: BuiltValueNullFieldError.checkNotNull(
              measuredAt, r'WeighInRequest', 'measuredAt'),
          weightKg: BuiltValueNullFieldError.checkNotNull(
              weightKg, r'WeighInRequest', 'weightKg'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
