// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'precheck_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$PrecheckResponse extends PrecheckResponse {
  @override
  final BuiltList<String> skippable;

  factory _$PrecheckResponse(
          [void Function(PrecheckResponseBuilder)? updates]) =>
      (PrecheckResponseBuilder()..update(updates))._build();

  _$PrecheckResponse._({required this.skippable}) : super._();
  @override
  PrecheckResponse rebuild(void Function(PrecheckResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  PrecheckResponseBuilder toBuilder() =>
      PrecheckResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is PrecheckResponse && skippable == other.skippable;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, skippable.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'PrecheckResponse')
          ..add('skippable', skippable))
        .toString();
  }
}

class PrecheckResponseBuilder
    implements Builder<PrecheckResponse, PrecheckResponseBuilder> {
  _$PrecheckResponse? _$v;

  ListBuilder<String>? _skippable;
  ListBuilder<String> get skippable =>
      _$this._skippable ??= ListBuilder<String>();
  set skippable(ListBuilder<String>? skippable) =>
      _$this._skippable = skippable;

  PrecheckResponseBuilder() {
    PrecheckResponse._defaults(this);
  }

  PrecheckResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _skippable = $v.skippable.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(PrecheckResponse other) {
    _$v = other as _$PrecheckResponse;
  }

  @override
  void update(void Function(PrecheckResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  PrecheckResponse build() => _build();

  _$PrecheckResponse _build() {
    _$PrecheckResponse _$result;
    try {
      _$result = _$v ??
          _$PrecheckResponse._(
            skippable: skippable.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'skippable';
        skippable.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'PrecheckResponse', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
