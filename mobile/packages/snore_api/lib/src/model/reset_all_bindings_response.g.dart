// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'reset_all_bindings_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$ResetAllBindingsResponse extends ResetAllBindingsResponse {
  @override
  final int reset;
  @override
  final int skipped;

  factory _$ResetAllBindingsResponse(
          [void Function(ResetAllBindingsResponseBuilder)? updates]) =>
      (ResetAllBindingsResponseBuilder()..update(updates))._build();

  _$ResetAllBindingsResponse._({required this.reset, required this.skipped})
      : super._();
  @override
  ResetAllBindingsResponse rebuild(
          void Function(ResetAllBindingsResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  ResetAllBindingsResponseBuilder toBuilder() =>
      ResetAllBindingsResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is ResetAllBindingsResponse &&
        reset == other.reset &&
        skipped == other.skipped;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, reset.hashCode);
    _$hash = $jc(_$hash, skipped.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'ResetAllBindingsResponse')
          ..add('reset', reset)
          ..add('skipped', skipped))
        .toString();
  }
}

class ResetAllBindingsResponseBuilder
    implements
        Builder<ResetAllBindingsResponse, ResetAllBindingsResponseBuilder> {
  _$ResetAllBindingsResponse? _$v;

  int? _reset;
  int? get reset => _$this._reset;
  set reset(int? reset) => _$this._reset = reset;

  int? _skipped;
  int? get skipped => _$this._skipped;
  set skipped(int? skipped) => _$this._skipped = skipped;

  ResetAllBindingsResponseBuilder() {
    ResetAllBindingsResponse._defaults(this);
  }

  ResetAllBindingsResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _reset = $v.reset;
      _skipped = $v.skipped;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(ResetAllBindingsResponse other) {
    _$v = other as _$ResetAllBindingsResponse;
  }

  @override
  void update(void Function(ResetAllBindingsResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  ResetAllBindingsResponse build() => _build();

  _$ResetAllBindingsResponse _build() {
    final _$result = _$v ??
        _$ResetAllBindingsResponse._(
          reset: BuiltValueNullFieldError.checkNotNull(
              reset, r'ResetAllBindingsResponse', 'reset'),
          skipped: BuiltValueNullFieldError.checkNotNull(
              skipped, r'ResetAllBindingsResponse', 'skipped'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
