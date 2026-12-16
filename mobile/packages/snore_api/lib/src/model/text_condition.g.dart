// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'text_condition.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const TextConditionFieldEnum _$textConditionFieldEnum_notes =
    const TextConditionFieldEnum._('notes');
const TextConditionFieldEnum _$textConditionFieldEnum_bookmarks =
    const TextConditionFieldEnum._('bookmarks');

TextConditionFieldEnum _$textConditionFieldEnumValueOf(String name) {
  switch (name) {
    case 'notes':
      return _$textConditionFieldEnum_notes;
    case 'bookmarks':
      return _$textConditionFieldEnum_bookmarks;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<TextConditionFieldEnum> _$textConditionFieldEnumValues =
    BuiltSet<TextConditionFieldEnum>(const <TextConditionFieldEnum>[
  _$textConditionFieldEnum_notes,
  _$textConditionFieldEnum_bookmarks,
]);

const TextConditionOpEnum _$textConditionOpEnum_exists =
    const TextConditionOpEnum._('exists');
const TextConditionOpEnum _$textConditionOpEnum_contains =
    const TextConditionOpEnum._('contains');

TextConditionOpEnum _$textConditionOpEnumValueOf(String name) {
  switch (name) {
    case 'exists':
      return _$textConditionOpEnum_exists;
    case 'contains':
      return _$textConditionOpEnum_contains;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<TextConditionOpEnum> _$textConditionOpEnumValues =
    BuiltSet<TextConditionOpEnum>(const <TextConditionOpEnum>[
  _$textConditionOpEnum_exists,
  _$textConditionOpEnum_contains,
]);

Serializer<TextConditionFieldEnum> _$textConditionFieldEnumSerializer =
    _$TextConditionFieldEnumSerializer();
Serializer<TextConditionOpEnum> _$textConditionOpEnumSerializer =
    _$TextConditionOpEnumSerializer();

class _$TextConditionFieldEnumSerializer
    implements PrimitiveSerializer<TextConditionFieldEnum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'notes': 'notes',
    'bookmarks': 'bookmarks',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'notes': 'notes',
    'bookmarks': 'bookmarks',
  };

  @override
  final Iterable<Type> types = const <Type>[TextConditionFieldEnum];
  @override
  final String wireName = 'TextConditionFieldEnum';

  @override
  Object serialize(Serializers serializers, TextConditionFieldEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  TextConditionFieldEnum deserialize(Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      TextConditionFieldEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$TextConditionOpEnumSerializer
    implements PrimitiveSerializer<TextConditionOpEnum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'exists': 'exists',
    'contains': 'contains',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'exists': 'exists',
    'contains': 'contains',
  };

  @override
  final Iterable<Type> types = const <Type>[TextConditionOpEnum];
  @override
  final String wireName = 'TextConditionOpEnum';

  @override
  Object serialize(Serializers serializers, TextConditionOpEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  TextConditionOpEnum deserialize(Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      TextConditionOpEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$TextCondition extends TextCondition {
  @override
  final TextConditionFieldEnum field;
  @override
  final TextConditionOpEnum op;
  @override
  final String? value;

  factory _$TextCondition([void Function(TextConditionBuilder)? updates]) =>
      (TextConditionBuilder()..update(updates))._build();

  _$TextCondition._({required this.field, required this.op, this.value})
      : super._();
  @override
  TextCondition rebuild(void Function(TextConditionBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  TextConditionBuilder toBuilder() => TextConditionBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is TextCondition &&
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
    return (newBuiltValueToStringHelper(r'TextCondition')
          ..add('field', field)
          ..add('op', op)
          ..add('value', value))
        .toString();
  }
}

class TextConditionBuilder
    implements Builder<TextCondition, TextConditionBuilder> {
  _$TextCondition? _$v;

  TextConditionFieldEnum? _field;
  TextConditionFieldEnum? get field => _$this._field;
  set field(TextConditionFieldEnum? field) => _$this._field = field;

  TextConditionOpEnum? _op;
  TextConditionOpEnum? get op => _$this._op;
  set op(TextConditionOpEnum? op) => _$this._op = op;

  String? _value;
  String? get value => _$this._value;
  set value(String? value) => _$this._value = value;

  TextConditionBuilder() {
    TextCondition._defaults(this);
  }

  TextConditionBuilder get _$this {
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
  void replace(TextCondition other) {
    _$v = other as _$TextCondition;
  }

  @override
  void update(void Function(TextConditionBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  TextCondition build() => _build();

  _$TextCondition _build() {
    final _$result = _$v ??
        _$TextCondition._(
          field: BuiltValueNullFieldError.checkNotNull(
              field, r'TextCondition', 'field'),
          op: BuiltValueNullFieldError.checkNotNull(op, r'TextCondition', 'op'),
          value: value,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
