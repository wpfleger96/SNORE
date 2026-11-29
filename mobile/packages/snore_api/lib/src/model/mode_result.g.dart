// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'mode_result.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$ModeResult extends ModeResult {
  @override
  final num ahi;
  @override
  final int apneaCount;
  @override
  final BuiltList<ApneaEvent> apneas;
  @override
  final int hypopneaCount;
  @override
  final BuiltList<HypopneaEvent> hypopneas;
  @override
  final JsonObject? metadata;
  @override
  final String modeName;
  @override
  final num rdi;
  @override
  final int reraCount;
  @override
  final BuiltList<RERAEvent>? reras;

  factory _$ModeResult([void Function(ModeResultBuilder)? updates]) =>
      (ModeResultBuilder()..update(updates))._build();

  _$ModeResult._(
      {required this.ahi,
      required this.apneaCount,
      required this.apneas,
      required this.hypopneaCount,
      required this.hypopneas,
      this.metadata,
      required this.modeName,
      required this.rdi,
      required this.reraCount,
      this.reras})
      : super._();
  @override
  ModeResult rebuild(void Function(ModeResultBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  ModeResultBuilder toBuilder() => ModeResultBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is ModeResult &&
        ahi == other.ahi &&
        apneaCount == other.apneaCount &&
        apneas == other.apneas &&
        hypopneaCount == other.hypopneaCount &&
        hypopneas == other.hypopneas &&
        metadata == other.metadata &&
        modeName == other.modeName &&
        rdi == other.rdi &&
        reraCount == other.reraCount &&
        reras == other.reras;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, ahi.hashCode);
    _$hash = $jc(_$hash, apneaCount.hashCode);
    _$hash = $jc(_$hash, apneas.hashCode);
    _$hash = $jc(_$hash, hypopneaCount.hashCode);
    _$hash = $jc(_$hash, hypopneas.hashCode);
    _$hash = $jc(_$hash, metadata.hashCode);
    _$hash = $jc(_$hash, modeName.hashCode);
    _$hash = $jc(_$hash, rdi.hashCode);
    _$hash = $jc(_$hash, reraCount.hashCode);
    _$hash = $jc(_$hash, reras.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'ModeResult')
          ..add('ahi', ahi)
          ..add('apneaCount', apneaCount)
          ..add('apneas', apneas)
          ..add('hypopneaCount', hypopneaCount)
          ..add('hypopneas', hypopneas)
          ..add('metadata', metadata)
          ..add('modeName', modeName)
          ..add('rdi', rdi)
          ..add('reraCount', reraCount)
          ..add('reras', reras))
        .toString();
  }
}

class ModeResultBuilder implements Builder<ModeResult, ModeResultBuilder> {
  _$ModeResult? _$v;

  num? _ahi;
  num? get ahi => _$this._ahi;
  set ahi(num? ahi) => _$this._ahi = ahi;

  int? _apneaCount;
  int? get apneaCount => _$this._apneaCount;
  set apneaCount(int? apneaCount) => _$this._apneaCount = apneaCount;

  ListBuilder<ApneaEvent>? _apneas;
  ListBuilder<ApneaEvent> get apneas =>
      _$this._apneas ??= ListBuilder<ApneaEvent>();
  set apneas(ListBuilder<ApneaEvent>? apneas) => _$this._apneas = apneas;

  int? _hypopneaCount;
  int? get hypopneaCount => _$this._hypopneaCount;
  set hypopneaCount(int? hypopneaCount) =>
      _$this._hypopneaCount = hypopneaCount;

  ListBuilder<HypopneaEvent>? _hypopneas;
  ListBuilder<HypopneaEvent> get hypopneas =>
      _$this._hypopneas ??= ListBuilder<HypopneaEvent>();
  set hypopneas(ListBuilder<HypopneaEvent>? hypopneas) =>
      _$this._hypopneas = hypopneas;

  JsonObject? _metadata;
  JsonObject? get metadata => _$this._metadata;
  set metadata(JsonObject? metadata) => _$this._metadata = metadata;

  String? _modeName;
  String? get modeName => _$this._modeName;
  set modeName(String? modeName) => _$this._modeName = modeName;

  num? _rdi;
  num? get rdi => _$this._rdi;
  set rdi(num? rdi) => _$this._rdi = rdi;

  int? _reraCount;
  int? get reraCount => _$this._reraCount;
  set reraCount(int? reraCount) => _$this._reraCount = reraCount;

  ListBuilder<RERAEvent>? _reras;
  ListBuilder<RERAEvent> get reras =>
      _$this._reras ??= ListBuilder<RERAEvent>();
  set reras(ListBuilder<RERAEvent>? reras) => _$this._reras = reras;

  ModeResultBuilder() {
    ModeResult._defaults(this);
  }

  ModeResultBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _ahi = $v.ahi;
      _apneaCount = $v.apneaCount;
      _apneas = $v.apneas.toBuilder();
      _hypopneaCount = $v.hypopneaCount;
      _hypopneas = $v.hypopneas.toBuilder();
      _metadata = $v.metadata;
      _modeName = $v.modeName;
      _rdi = $v.rdi;
      _reraCount = $v.reraCount;
      _reras = $v.reras?.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(ModeResult other) {
    _$v = other as _$ModeResult;
  }

  @override
  void update(void Function(ModeResultBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  ModeResult build() => _build();

  _$ModeResult _build() {
    _$ModeResult _$result;
    try {
      _$result = _$v ??
          _$ModeResult._(
            ahi: BuiltValueNullFieldError.checkNotNull(
                ahi, r'ModeResult', 'ahi'),
            apneaCount: BuiltValueNullFieldError.checkNotNull(
                apneaCount, r'ModeResult', 'apneaCount'),
            apneas: apneas.build(),
            hypopneaCount: BuiltValueNullFieldError.checkNotNull(
                hypopneaCount, r'ModeResult', 'hypopneaCount'),
            hypopneas: hypopneas.build(),
            metadata: metadata,
            modeName: BuiltValueNullFieldError.checkNotNull(
                modeName, r'ModeResult', 'modeName'),
            rdi: BuiltValueNullFieldError.checkNotNull(
                rdi, r'ModeResult', 'rdi'),
            reraCount: BuiltValueNullFieldError.checkNotNull(
                reraCount, r'ModeResult', 'reraCount'),
            reras: _reras?.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'apneas';
        apneas.build();

        _$failedField = 'hypopneas';
        hypopneas.build();

        _$failedField = 'reras';
        _reras?.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'ModeResult', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
