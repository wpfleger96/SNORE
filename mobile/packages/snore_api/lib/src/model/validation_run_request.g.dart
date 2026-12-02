// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'validation_run_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const ValidationRunRequestValidatorTypeEnum
    _$validationRunRequestValidatorTypeEnum_events =
    const ValidationRunRequestValidatorTypeEnum._('events');
const ValidationRunRequestValidatorTypeEnum
    _$validationRunRequestValidatorTypeEnum_fl =
    const ValidationRunRequestValidatorTypeEnum._('fl');
const ValidationRunRequestValidatorTypeEnum
    _$validationRunRequestValidatorTypeEnum_breaths =
    const ValidationRunRequestValidatorTypeEnum._('breaths');
const ValidationRunRequestValidatorTypeEnum
    _$validationRunRequestValidatorTypeEnum_rera =
    const ValidationRunRequestValidatorTypeEnum._('rera');
const ValidationRunRequestValidatorTypeEnum
    _$validationRunRequestValidatorTypeEnum_apple =
    const ValidationRunRequestValidatorTypeEnum._('apple');

ValidationRunRequestValidatorTypeEnum
    _$validationRunRequestValidatorTypeEnumValueOf(String name) {
  switch (name) {
    case 'events':
      return _$validationRunRequestValidatorTypeEnum_events;
    case 'fl':
      return _$validationRunRequestValidatorTypeEnum_fl;
    case 'breaths':
      return _$validationRunRequestValidatorTypeEnum_breaths;
    case 'rera':
      return _$validationRunRequestValidatorTypeEnum_rera;
    case 'apple':
      return _$validationRunRequestValidatorTypeEnum_apple;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<ValidationRunRequestValidatorTypeEnum>
    _$validationRunRequestValidatorTypeEnumValues = BuiltSet<
        ValidationRunRequestValidatorTypeEnum>(const <ValidationRunRequestValidatorTypeEnum>[
  _$validationRunRequestValidatorTypeEnum_events,
  _$validationRunRequestValidatorTypeEnum_fl,
  _$validationRunRequestValidatorTypeEnum_breaths,
  _$validationRunRequestValidatorTypeEnum_rera,
  _$validationRunRequestValidatorTypeEnum_apple,
]);

Serializer<ValidationRunRequestValidatorTypeEnum>
    _$validationRunRequestValidatorTypeEnumSerializer =
    _$ValidationRunRequestValidatorTypeEnumSerializer();

class _$ValidationRunRequestValidatorTypeEnumSerializer
    implements PrimitiveSerializer<ValidationRunRequestValidatorTypeEnum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'events': 'events',
    'fl': 'fl',
    'breaths': 'breaths',
    'rera': 'rera',
    'apple': 'apple',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'events': 'events',
    'fl': 'fl',
    'breaths': 'breaths',
    'rera': 'rera',
    'apple': 'apple',
  };

  @override
  final Iterable<Type> types = const <Type>[
    ValidationRunRequestValidatorTypeEnum
  ];
  @override
  final String wireName = 'ValidationRunRequestValidatorTypeEnum';

  @override
  Object serialize(
          Serializers serializers, ValidationRunRequestValidatorTypeEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  ValidationRunRequestValidatorTypeEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      ValidationRunRequestValidatorTypeEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$ValidationRunRequest extends ValidationRunRequest {
  @override
  final bool? force;
  @override
  final Date fromDate;
  @override
  final JsonObject? params;
  @override
  final Date toDate;
  @override
  final ValidationRunRequestValidatorTypeEnum validatorType;

  factory _$ValidationRunRequest(
          [void Function(ValidationRunRequestBuilder)? updates]) =>
      (ValidationRunRequestBuilder()..update(updates))._build();

  _$ValidationRunRequest._(
      {this.force,
      required this.fromDate,
      this.params,
      required this.toDate,
      required this.validatorType})
      : super._();
  @override
  ValidationRunRequest rebuild(
          void Function(ValidationRunRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  ValidationRunRequestBuilder toBuilder() =>
      ValidationRunRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is ValidationRunRequest &&
        force == other.force &&
        fromDate == other.fromDate &&
        params == other.params &&
        toDate == other.toDate &&
        validatorType == other.validatorType;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, force.hashCode);
    _$hash = $jc(_$hash, fromDate.hashCode);
    _$hash = $jc(_$hash, params.hashCode);
    _$hash = $jc(_$hash, toDate.hashCode);
    _$hash = $jc(_$hash, validatorType.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'ValidationRunRequest')
          ..add('force', force)
          ..add('fromDate', fromDate)
          ..add('params', params)
          ..add('toDate', toDate)
          ..add('validatorType', validatorType))
        .toString();
  }
}

class ValidationRunRequestBuilder
    implements Builder<ValidationRunRequest, ValidationRunRequestBuilder> {
  _$ValidationRunRequest? _$v;

  bool? _force;
  bool? get force => _$this._force;
  set force(bool? force) => _$this._force = force;

  Date? _fromDate;
  Date? get fromDate => _$this._fromDate;
  set fromDate(Date? fromDate) => _$this._fromDate = fromDate;

  JsonObject? _params;
  JsonObject? get params => _$this._params;
  set params(JsonObject? params) => _$this._params = params;

  Date? _toDate;
  Date? get toDate => _$this._toDate;
  set toDate(Date? toDate) => _$this._toDate = toDate;

  ValidationRunRequestValidatorTypeEnum? _validatorType;
  ValidationRunRequestValidatorTypeEnum? get validatorType =>
      _$this._validatorType;
  set validatorType(ValidationRunRequestValidatorTypeEnum? validatorType) =>
      _$this._validatorType = validatorType;

  ValidationRunRequestBuilder() {
    ValidationRunRequest._defaults(this);
  }

  ValidationRunRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _force = $v.force;
      _fromDate = $v.fromDate;
      _params = $v.params;
      _toDate = $v.toDate;
      _validatorType = $v.validatorType;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(ValidationRunRequest other) {
    _$v = other as _$ValidationRunRequest;
  }

  @override
  void update(void Function(ValidationRunRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  ValidationRunRequest build() => _build();

  _$ValidationRunRequest _build() {
    final _$result = _$v ??
        _$ValidationRunRequest._(
          force: force,
          fromDate: BuiltValueNullFieldError.checkNotNull(
              fromDate, r'ValidationRunRequest', 'fromDate'),
          params: params,
          toDate: BuiltValueNullFieldError.checkNotNull(
              toDate, r'ValidationRunRequest', 'toDate'),
          validatorType: BuiltValueNullFieldError.checkNotNull(
              validatorType, r'ValidationRunRequest', 'validatorType'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
