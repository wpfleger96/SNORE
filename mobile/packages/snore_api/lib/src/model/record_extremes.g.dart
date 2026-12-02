// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'record_extremes.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$RecordExtremes extends RecordExtremes {
  @override
  final BuiltList<BuiltList<JsonObject?>> best;
  @override
  final BuiltList<BuiltList<JsonObject?>> worst;

  factory _$RecordExtremes([void Function(RecordExtremesBuilder)? updates]) =>
      (RecordExtremesBuilder()..update(updates))._build();

  _$RecordExtremes._({required this.best, required this.worst}) : super._();
  @override
  RecordExtremes rebuild(void Function(RecordExtremesBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  RecordExtremesBuilder toBuilder() => RecordExtremesBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is RecordExtremes &&
        best == other.best &&
        worst == other.worst;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, best.hashCode);
    _$hash = $jc(_$hash, worst.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'RecordExtremes')
          ..add('best', best)
          ..add('worst', worst))
        .toString();
  }
}

class RecordExtremesBuilder
    implements Builder<RecordExtremes, RecordExtremesBuilder> {
  _$RecordExtremes? _$v;

  ListBuilder<BuiltList<JsonObject?>>? _best;
  ListBuilder<BuiltList<JsonObject?>> get best =>
      _$this._best ??= ListBuilder<BuiltList<JsonObject?>>();
  set best(ListBuilder<BuiltList<JsonObject?>>? best) => _$this._best = best;

  ListBuilder<BuiltList<JsonObject?>>? _worst;
  ListBuilder<BuiltList<JsonObject?>> get worst =>
      _$this._worst ??= ListBuilder<BuiltList<JsonObject?>>();
  set worst(ListBuilder<BuiltList<JsonObject?>>? worst) =>
      _$this._worst = worst;

  RecordExtremesBuilder() {
    RecordExtremes._defaults(this);
  }

  RecordExtremesBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _best = $v.best.toBuilder();
      _worst = $v.worst.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(RecordExtremes other) {
    _$v = other as _$RecordExtremes;
  }

  @override
  void update(void Function(RecordExtremesBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  RecordExtremes build() => _build();

  _$RecordExtremes _build() {
    _$RecordExtremes _$result;
    try {
      _$result = _$v ??
          _$RecordExtremes._(
            best: best.build(),
            worst: worst.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'best';
        best.build();
        _$failedField = 'worst';
        worst.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'RecordExtremes', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
