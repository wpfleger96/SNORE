// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'validation_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const ValidationRequestModeEnum _$validationRequestModeEnum_aasm =
    const ValidationRequestModeEnum._('aasm');
const ValidationRequestModeEnum _$validationRequestModeEnum_aasmRelaxed =
    const ValidationRequestModeEnum._('aasmRelaxed');
const ValidationRequestModeEnum _$validationRequestModeEnum_resmed =
    const ValidationRequestModeEnum._('resmed');

ValidationRequestModeEnum _$validationRequestModeEnumValueOf(String name) {
  switch (name) {
    case 'aasm':
      return _$validationRequestModeEnum_aasm;
    case 'aasmRelaxed':
      return _$validationRequestModeEnum_aasmRelaxed;
    case 'resmed':
      return _$validationRequestModeEnum_resmed;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<ValidationRequestModeEnum> _$validationRequestModeEnumValues =
    BuiltSet<ValidationRequestModeEnum>(const <ValidationRequestModeEnum>[
  _$validationRequestModeEnum_aasm,
  _$validationRequestModeEnum_aasmRelaxed,
  _$validationRequestModeEnum_resmed,
]);

Serializer<ValidationRequestModeEnum> _$validationRequestModeEnumSerializer =
    _$ValidationRequestModeEnumSerializer();

class _$ValidationRequestModeEnumSerializer
    implements PrimitiveSerializer<ValidationRequestModeEnum> {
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
  final Iterable<Type> types = const <Type>[ValidationRequestModeEnum];
  @override
  final String wireName = 'ValidationRequestModeEnum';

  @override
  Object serialize(Serializers serializers, ValidationRequestModeEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  ValidationRequestModeEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      ValidationRequestModeEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$ValidationRequest extends ValidationRequest {
  @override
  final Date fromDate;
  @override
  final ValidationRequestModeEnum? mode;
  @override
  final Date toDate;

  factory _$ValidationRequest(
          [void Function(ValidationRequestBuilder)? updates]) =>
      (ValidationRequestBuilder()..update(updates))._build();

  _$ValidationRequest._(
      {required this.fromDate, this.mode, required this.toDate})
      : super._();
  @override
  ValidationRequest rebuild(void Function(ValidationRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  ValidationRequestBuilder toBuilder() =>
      ValidationRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is ValidationRequest &&
        fromDate == other.fromDate &&
        mode == other.mode &&
        toDate == other.toDate;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, fromDate.hashCode);
    _$hash = $jc(_$hash, mode.hashCode);
    _$hash = $jc(_$hash, toDate.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'ValidationRequest')
          ..add('fromDate', fromDate)
          ..add('mode', mode)
          ..add('toDate', toDate))
        .toString();
  }
}

class ValidationRequestBuilder
    implements Builder<ValidationRequest, ValidationRequestBuilder> {
  _$ValidationRequest? _$v;

  Date? _fromDate;
  Date? get fromDate => _$this._fromDate;
  set fromDate(Date? fromDate) => _$this._fromDate = fromDate;

  ValidationRequestModeEnum? _mode;
  ValidationRequestModeEnum? get mode => _$this._mode;
  set mode(ValidationRequestModeEnum? mode) => _$this._mode = mode;

  Date? _toDate;
  Date? get toDate => _$this._toDate;
  set toDate(Date? toDate) => _$this._toDate = toDate;

  ValidationRequestBuilder() {
    ValidationRequest._defaults(this);
  }

  ValidationRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _fromDate = $v.fromDate;
      _mode = $v.mode;
      _toDate = $v.toDate;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(ValidationRequest other) {
    _$v = other as _$ValidationRequest;
  }

  @override
  void update(void Function(ValidationRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  ValidationRequest build() => _build();

  _$ValidationRequest _build() {
    final _$result = _$v ??
        _$ValidationRequest._(
          fromDate: BuiltValueNullFieldError.checkNotNull(
              fromDate, r'ValidationRequest', 'fromDate'),
          mode: mode,
          toDate: BuiltValueNullFieldError.checkNotNull(
              toDate, r'ValidationRequest', 'toDate'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
