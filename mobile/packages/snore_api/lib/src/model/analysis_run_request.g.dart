// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'analysis_run_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const AnalysisRunRequestModesEnum _$analysisRunRequestModesEnum_aasm =
    const AnalysisRunRequestModesEnum._('aasm');
const AnalysisRunRequestModesEnum _$analysisRunRequestModesEnum_aasmRelaxed =
    const AnalysisRunRequestModesEnum._('aasmRelaxed');
const AnalysisRunRequestModesEnum _$analysisRunRequestModesEnum_resmed =
    const AnalysisRunRequestModesEnum._('resmed');

AnalysisRunRequestModesEnum _$analysisRunRequestModesEnumValueOf(String name) {
  switch (name) {
    case 'aasm':
      return _$analysisRunRequestModesEnum_aasm;
    case 'aasmRelaxed':
      return _$analysisRunRequestModesEnum_aasmRelaxed;
    case 'resmed':
      return _$analysisRunRequestModesEnum_resmed;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<AnalysisRunRequestModesEnum>
    _$analysisRunRequestModesEnumValues =
    BuiltSet<AnalysisRunRequestModesEnum>(const <AnalysisRunRequestModesEnum>[
  _$analysisRunRequestModesEnum_aasm,
  _$analysisRunRequestModesEnum_aasmRelaxed,
  _$analysisRunRequestModesEnum_resmed,
]);

Serializer<AnalysisRunRequestModesEnum>
    _$analysisRunRequestModesEnumSerializer =
    _$AnalysisRunRequestModesEnumSerializer();

class _$AnalysisRunRequestModesEnumSerializer
    implements PrimitiveSerializer<AnalysisRunRequestModesEnum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'aasm': 'aasm',
    'aasmRelaxed': 'aasm_relaxed',
    'resmed': 'resmed',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'aasm': 'aasm',
    'aasm_relaxed': 'aasmRelaxed',
    'resmed': 'resmed',
  };

  @override
  final Iterable<Type> types = const <Type>[AnalysisRunRequestModesEnum];
  @override
  final String wireName = 'AnalysisRunRequestModesEnum';

  @override
  Object serialize(Serializers serializers, AnalysisRunRequestModesEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  AnalysisRunRequestModesEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      AnalysisRunRequestModesEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$AnalysisRunRequest extends AnalysisRunRequest {
  @override
  final BuiltList<AnalysisRunRequestModesEnum>? modes;
  @override
  final String? primaryMode;
  @override
  final bool? storeResults;

  factory _$AnalysisRunRequest(
          [void Function(AnalysisRunRequestBuilder)? updates]) =>
      (AnalysisRunRequestBuilder()..update(updates))._build();

  _$AnalysisRunRequest._({this.modes, this.primaryMode, this.storeResults})
      : super._();
  @override
  AnalysisRunRequest rebuild(
          void Function(AnalysisRunRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  AnalysisRunRequestBuilder toBuilder() =>
      AnalysisRunRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is AnalysisRunRequest &&
        modes == other.modes &&
        primaryMode == other.primaryMode &&
        storeResults == other.storeResults;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, modes.hashCode);
    _$hash = $jc(_$hash, primaryMode.hashCode);
    _$hash = $jc(_$hash, storeResults.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'AnalysisRunRequest')
          ..add('modes', modes)
          ..add('primaryMode', primaryMode)
          ..add('storeResults', storeResults))
        .toString();
  }
}

class AnalysisRunRequestBuilder
    implements Builder<AnalysisRunRequest, AnalysisRunRequestBuilder> {
  _$AnalysisRunRequest? _$v;

  ListBuilder<AnalysisRunRequestModesEnum>? _modes;
  ListBuilder<AnalysisRunRequestModesEnum> get modes =>
      _$this._modes ??= ListBuilder<AnalysisRunRequestModesEnum>();
  set modes(ListBuilder<AnalysisRunRequestModesEnum>? modes) =>
      _$this._modes = modes;

  String? _primaryMode;
  String? get primaryMode => _$this._primaryMode;
  set primaryMode(String? primaryMode) => _$this._primaryMode = primaryMode;

  bool? _storeResults;
  bool? get storeResults => _$this._storeResults;
  set storeResults(bool? storeResults) => _$this._storeResults = storeResults;

  AnalysisRunRequestBuilder() {
    AnalysisRunRequest._defaults(this);
  }

  AnalysisRunRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _modes = $v.modes?.toBuilder();
      _primaryMode = $v.primaryMode;
      _storeResults = $v.storeResults;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(AnalysisRunRequest other) {
    _$v = other as _$AnalysisRunRequest;
  }

  @override
  void update(void Function(AnalysisRunRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  AnalysisRunRequest build() => _build();

  _$AnalysisRunRequest _build() {
    _$AnalysisRunRequest _$result;
    try {
      _$result = _$v ??
          _$AnalysisRunRequest._(
            modes: _modes?.build(),
            primaryMode: primaryMode,
            storeResults: storeResults,
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'modes';
        _modes?.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'AnalysisRunRequest', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
