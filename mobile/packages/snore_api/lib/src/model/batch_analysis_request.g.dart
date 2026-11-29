// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'batch_analysis_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const BatchAnalysisRequestModesEnum _$batchAnalysisRequestModesEnum_aasm =
    const BatchAnalysisRequestModesEnum._('aasm');
const BatchAnalysisRequestModesEnum
    _$batchAnalysisRequestModesEnum_aasmRelaxed =
    const BatchAnalysisRequestModesEnum._('aasmRelaxed');
const BatchAnalysisRequestModesEnum _$batchAnalysisRequestModesEnum_resmed =
    const BatchAnalysisRequestModesEnum._('resmed');

BatchAnalysisRequestModesEnum _$batchAnalysisRequestModesEnumValueOf(
    String name) {
  switch (name) {
    case 'aasm':
      return _$batchAnalysisRequestModesEnum_aasm;
    case 'aasmRelaxed':
      return _$batchAnalysisRequestModesEnum_aasmRelaxed;
    case 'resmed':
      return _$batchAnalysisRequestModesEnum_resmed;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<BatchAnalysisRequestModesEnum>
    _$batchAnalysisRequestModesEnumValues = BuiltSet<
        BatchAnalysisRequestModesEnum>(const <BatchAnalysisRequestModesEnum>[
  _$batchAnalysisRequestModesEnum_aasm,
  _$batchAnalysisRequestModesEnum_aasmRelaxed,
  _$batchAnalysisRequestModesEnum_resmed,
]);

const BatchAnalysisRequestOnlyEnum _$batchAnalysisRequestOnlyEnum_missing =
    const BatchAnalysisRequestOnlyEnum._('missing');
const BatchAnalysisRequestOnlyEnum _$batchAnalysisRequestOnlyEnum_stale =
    const BatchAnalysisRequestOnlyEnum._('stale');

BatchAnalysisRequestOnlyEnum _$batchAnalysisRequestOnlyEnumValueOf(
    String name) {
  switch (name) {
    case 'missing':
      return _$batchAnalysisRequestOnlyEnum_missing;
    case 'stale':
      return _$batchAnalysisRequestOnlyEnum_stale;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<BatchAnalysisRequestOnlyEnum>
    _$batchAnalysisRequestOnlyEnumValues =
    BuiltSet<BatchAnalysisRequestOnlyEnum>(const <BatchAnalysisRequestOnlyEnum>[
  _$batchAnalysisRequestOnlyEnum_missing,
  _$batchAnalysisRequestOnlyEnum_stale,
]);

Serializer<BatchAnalysisRequestModesEnum>
    _$batchAnalysisRequestModesEnumSerializer =
    _$BatchAnalysisRequestModesEnumSerializer();
Serializer<BatchAnalysisRequestOnlyEnum>
    _$batchAnalysisRequestOnlyEnumSerializer =
    _$BatchAnalysisRequestOnlyEnumSerializer();

class _$BatchAnalysisRequestModesEnumSerializer
    implements PrimitiveSerializer<BatchAnalysisRequestModesEnum> {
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
  final Iterable<Type> types = const <Type>[BatchAnalysisRequestModesEnum];
  @override
  final String wireName = 'BatchAnalysisRequestModesEnum';

  @override
  Object serialize(
          Serializers serializers, BatchAnalysisRequestModesEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  BatchAnalysisRequestModesEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      BatchAnalysisRequestModesEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$BatchAnalysisRequestOnlyEnumSerializer
    implements PrimitiveSerializer<BatchAnalysisRequestOnlyEnum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'missing': 'missing',
    'stale': 'stale',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'missing': 'missing',
    'stale': 'stale',
  };

  @override
  final Iterable<Type> types = const <Type>[BatchAnalysisRequestOnlyEnum];
  @override
  final String wireName = 'BatchAnalysisRequestOnlyEnum';

  @override
  Object serialize(Serializers serializers, BatchAnalysisRequestOnlyEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  BatchAnalysisRequestOnlyEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      BatchAnalysisRequestOnlyEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$BatchAnalysisRequest extends BatchAnalysisRequest {
  @override
  final Date? fromDate;
  @override
  final BuiltList<BatchAnalysisRequestModesEnum>? modes;
  @override
  final BatchAnalysisRequestOnlyEnum? only;
  @override
  final String? primaryMode;
  @override
  final bool? storeResults;
  @override
  final Date? toDate;

  factory _$BatchAnalysisRequest(
          [void Function(BatchAnalysisRequestBuilder)? updates]) =>
      (BatchAnalysisRequestBuilder()..update(updates))._build();

  _$BatchAnalysisRequest._(
      {this.fromDate,
      this.modes,
      this.only,
      this.primaryMode,
      this.storeResults,
      this.toDate})
      : super._();
  @override
  BatchAnalysisRequest rebuild(
          void Function(BatchAnalysisRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  BatchAnalysisRequestBuilder toBuilder() =>
      BatchAnalysisRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is BatchAnalysisRequest &&
        fromDate == other.fromDate &&
        modes == other.modes &&
        only == other.only &&
        primaryMode == other.primaryMode &&
        storeResults == other.storeResults &&
        toDate == other.toDate;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, fromDate.hashCode);
    _$hash = $jc(_$hash, modes.hashCode);
    _$hash = $jc(_$hash, only.hashCode);
    _$hash = $jc(_$hash, primaryMode.hashCode);
    _$hash = $jc(_$hash, storeResults.hashCode);
    _$hash = $jc(_$hash, toDate.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'BatchAnalysisRequest')
          ..add('fromDate', fromDate)
          ..add('modes', modes)
          ..add('only', only)
          ..add('primaryMode', primaryMode)
          ..add('storeResults', storeResults)
          ..add('toDate', toDate))
        .toString();
  }
}

class BatchAnalysisRequestBuilder
    implements Builder<BatchAnalysisRequest, BatchAnalysisRequestBuilder> {
  _$BatchAnalysisRequest? _$v;

  Date? _fromDate;
  Date? get fromDate => _$this._fromDate;
  set fromDate(Date? fromDate) => _$this._fromDate = fromDate;

  ListBuilder<BatchAnalysisRequestModesEnum>? _modes;
  ListBuilder<BatchAnalysisRequestModesEnum> get modes =>
      _$this._modes ??= ListBuilder<BatchAnalysisRequestModesEnum>();
  set modes(ListBuilder<BatchAnalysisRequestModesEnum>? modes) =>
      _$this._modes = modes;

  BatchAnalysisRequestOnlyEnum? _only;
  BatchAnalysisRequestOnlyEnum? get only => _$this._only;
  set only(BatchAnalysisRequestOnlyEnum? only) => _$this._only = only;

  String? _primaryMode;
  String? get primaryMode => _$this._primaryMode;
  set primaryMode(String? primaryMode) => _$this._primaryMode = primaryMode;

  bool? _storeResults;
  bool? get storeResults => _$this._storeResults;
  set storeResults(bool? storeResults) => _$this._storeResults = storeResults;

  Date? _toDate;
  Date? get toDate => _$this._toDate;
  set toDate(Date? toDate) => _$this._toDate = toDate;

  BatchAnalysisRequestBuilder() {
    BatchAnalysisRequest._defaults(this);
  }

  BatchAnalysisRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _fromDate = $v.fromDate;
      _modes = $v.modes?.toBuilder();
      _only = $v.only;
      _primaryMode = $v.primaryMode;
      _storeResults = $v.storeResults;
      _toDate = $v.toDate;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(BatchAnalysisRequest other) {
    _$v = other as _$BatchAnalysisRequest;
  }

  @override
  void update(void Function(BatchAnalysisRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  BatchAnalysisRequest build() => _build();

  _$BatchAnalysisRequest _build() {
    _$BatchAnalysisRequest _$result;
    try {
      _$result = _$v ??
          _$BatchAnalysisRequest._(
            fromDate: fromDate,
            modes: _modes?.build(),
            only: only,
            primaryMode: primaryMode,
            storeResults: storeResults,
            toDate: toDate,
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'modes';
        _modes?.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'BatchAnalysisRequest', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
