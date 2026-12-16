// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'number_condition.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const NumberConditionFieldEnum _$numberConditionFieldEnum_ahi =
    const NumberConditionFieldEnum._('ahi');
const NumberConditionFieldEnum _$numberConditionFieldEnum_hoursUsed =
    const NumberConditionFieldEnum._('hoursUsed');
const NumberConditionFieldEnum _$numberConditionFieldEnum_leak95th =
    const NumberConditionFieldEnum._('leak95th');
const NumberConditionFieldEnum _$numberConditionFieldEnum_leakMedian =
    const NumberConditionFieldEnum._('leakMedian');
const NumberConditionFieldEnum _$numberConditionFieldEnum_feeling =
    const NumberConditionFieldEnum._('feeling');
const NumberConditionFieldEnum _$numberConditionFieldEnum_weightKg =
    const NumberConditionFieldEnum._('weightKg');
const NumberConditionFieldEnum _$numberConditionFieldEnum_bmi =
    const NumberConditionFieldEnum._('bmi');

NumberConditionFieldEnum _$numberConditionFieldEnumValueOf(String name) {
  switch (name) {
    case 'ahi':
      return _$numberConditionFieldEnum_ahi;
    case 'hoursUsed':
      return _$numberConditionFieldEnum_hoursUsed;
    case 'leak95th':
      return _$numberConditionFieldEnum_leak95th;
    case 'leakMedian':
      return _$numberConditionFieldEnum_leakMedian;
    case 'feeling':
      return _$numberConditionFieldEnum_feeling;
    case 'weightKg':
      return _$numberConditionFieldEnum_weightKg;
    case 'bmi':
      return _$numberConditionFieldEnum_bmi;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<NumberConditionFieldEnum> _$numberConditionFieldEnumValues =
    BuiltSet<NumberConditionFieldEnum>(const <NumberConditionFieldEnum>[
  _$numberConditionFieldEnum_ahi,
  _$numberConditionFieldEnum_hoursUsed,
  _$numberConditionFieldEnum_leak95th,
  _$numberConditionFieldEnum_leakMedian,
  _$numberConditionFieldEnum_feeling,
  _$numberConditionFieldEnum_weightKg,
  _$numberConditionFieldEnum_bmi,
]);

const NumberConditionOpEnum _$numberConditionOpEnum_lessThan =
    const NumberConditionOpEnum._('lessThan');
const NumberConditionOpEnum _$numberConditionOpEnum_lessThanEqual =
    const NumberConditionOpEnum._('lessThanEqual');
const NumberConditionOpEnum _$numberConditionOpEnum_greaterThan =
    const NumberConditionOpEnum._('greaterThan');
const NumberConditionOpEnum _$numberConditionOpEnum_greaterThanEqual =
    const NumberConditionOpEnum._('greaterThanEqual');
const NumberConditionOpEnum _$numberConditionOpEnum_equal =
    const NumberConditionOpEnum._('equal');
const NumberConditionOpEnum _$numberConditionOpEnum_exclamationEqual =
    const NumberConditionOpEnum._('exclamationEqual');

NumberConditionOpEnum _$numberConditionOpEnumValueOf(String name) {
  switch (name) {
    case 'lessThan':
      return _$numberConditionOpEnum_lessThan;
    case 'lessThanEqual':
      return _$numberConditionOpEnum_lessThanEqual;
    case 'greaterThan':
      return _$numberConditionOpEnum_greaterThan;
    case 'greaterThanEqual':
      return _$numberConditionOpEnum_greaterThanEqual;
    case 'equal':
      return _$numberConditionOpEnum_equal;
    case 'exclamationEqual':
      return _$numberConditionOpEnum_exclamationEqual;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<NumberConditionOpEnum> _$numberConditionOpEnumValues =
    BuiltSet<NumberConditionOpEnum>(const <NumberConditionOpEnum>[
  _$numberConditionOpEnum_lessThan,
  _$numberConditionOpEnum_lessThanEqual,
  _$numberConditionOpEnum_greaterThan,
  _$numberConditionOpEnum_greaterThanEqual,
  _$numberConditionOpEnum_equal,
  _$numberConditionOpEnum_exclamationEqual,
]);

Serializer<NumberConditionFieldEnum> _$numberConditionFieldEnumSerializer =
    _$NumberConditionFieldEnumSerializer();
Serializer<NumberConditionOpEnum> _$numberConditionOpEnumSerializer =
    _$NumberConditionOpEnumSerializer();

class _$NumberConditionFieldEnumSerializer
    implements PrimitiveSerializer<NumberConditionFieldEnum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'ahi': 'ahi',
    'hoursUsed': 'hours_used',
    'leak95th': 'leak_95th',
    'leakMedian': 'leak_median',
    'feeling': 'feeling',
    'weightKg': 'weight_kg',
    'bmi': 'bmi',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'ahi': 'ahi',
    'hours_used': 'hoursUsed',
    'leak_95th': 'leak95th',
    'leak_median': 'leakMedian',
    'feeling': 'feeling',
    'weight_kg': 'weightKg',
    'bmi': 'bmi',
  };

  @override
  final Iterable<Type> types = const <Type>[NumberConditionFieldEnum];
  @override
  final String wireName = 'NumberConditionFieldEnum';

  @override
  Object serialize(Serializers serializers, NumberConditionFieldEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  NumberConditionFieldEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      NumberConditionFieldEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$NumberConditionOpEnumSerializer
    implements PrimitiveSerializer<NumberConditionOpEnum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'lessThan': '<',
    'lessThanEqual': '<=',
    'greaterThan': '>',
    'greaterThanEqual': '>=',
    'equal': '=',
    'exclamationEqual': '!=',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    '<': 'lessThan',
    '<=': 'lessThanEqual',
    '>': 'greaterThan',
    '>=': 'greaterThanEqual',
    '=': 'equal',
    '!=': 'exclamationEqual',
  };

  @override
  final Iterable<Type> types = const <Type>[NumberConditionOpEnum];
  @override
  final String wireName = 'NumberConditionOpEnum';

  @override
  Object serialize(Serializers serializers, NumberConditionOpEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  NumberConditionOpEnum deserialize(Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      NumberConditionOpEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$NumberCondition extends NumberCondition {
  @override
  final NumberConditionFieldEnum field;
  @override
  final NumberConditionOpEnum op;
  @override
  final num value;

  factory _$NumberCondition([void Function(NumberConditionBuilder)? updates]) =>
      (NumberConditionBuilder()..update(updates))._build();

  _$NumberCondition._(
      {required this.field, required this.op, required this.value})
      : super._();
  @override
  NumberCondition rebuild(void Function(NumberConditionBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  NumberConditionBuilder toBuilder() => NumberConditionBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is NumberCondition &&
        field == other.field &&
        op == other.op &&
        value == other.value;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, field.hashCode);
    _$hash = $jc(_$hash, op.hashCode);
    _$hash = $jc(_$hash, value.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'NumberCondition')
          ..add('field', field)
          ..add('op', op)
          ..add('value', value))
        .toString();
  }
}

class NumberConditionBuilder
    implements Builder<NumberCondition, NumberConditionBuilder> {
  _$NumberCondition? _$v;

  NumberConditionFieldEnum? _field;
  NumberConditionFieldEnum? get field => _$this._field;
  set field(NumberConditionFieldEnum? field) => _$this._field = field;

  NumberConditionOpEnum? _op;
  NumberConditionOpEnum? get op => _$this._op;
  set op(NumberConditionOpEnum? op) => _$this._op = op;

  num? _value;
  num? get value => _$this._value;
  set value(num? value) => _$this._value = value;

  NumberConditionBuilder() {
    NumberCondition._defaults(this);
  }

  NumberConditionBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _field = $v.field;
      _op = $v.op;
      _value = $v.value;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(NumberCondition other) {
    _$v = other as _$NumberCondition;
  }

  @override
  void update(void Function(NumberConditionBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  NumberCondition build() => _build();

  _$NumberCondition _build() {
    final _$result = _$v ??
        _$NumberCondition._(
          field: BuiltValueNullFieldError.checkNotNull(
              field, r'NumberCondition', 'field'),
          op: BuiltValueNullFieldError.checkNotNull(
              op, r'NumberCondition', 'op'),
          value: BuiltValueNullFieldError.checkNotNull(
              value, r'NumberCondition', 'value'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
