// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'day_search_request_conditions_inner.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const DaySearchRequestConditionsInnerFieldEnum
    _$daySearchRequestConditionsInnerFieldEnum_notes =
    const DaySearchRequestConditionsInnerFieldEnum._('notes');
const DaySearchRequestConditionsInnerFieldEnum
    _$daySearchRequestConditionsInnerFieldEnum_bookmarks =
    const DaySearchRequestConditionsInnerFieldEnum._('bookmarks');

DaySearchRequestConditionsInnerFieldEnum
    _$daySearchRequestConditionsInnerFieldEnumValueOf(String name) {
  switch (name) {
    case 'notes':
      return _$daySearchRequestConditionsInnerFieldEnum_notes;
    case 'bookmarks':
      return _$daySearchRequestConditionsInnerFieldEnum_bookmarks;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<DaySearchRequestConditionsInnerFieldEnum>
    _$daySearchRequestConditionsInnerFieldEnumValues = BuiltSet<
        DaySearchRequestConditionsInnerFieldEnum>(const <DaySearchRequestConditionsInnerFieldEnum>[
  _$daySearchRequestConditionsInnerFieldEnum_notes,
  _$daySearchRequestConditionsInnerFieldEnum_bookmarks,
]);

const DaySearchRequestConditionsInnerOpEnum
    _$daySearchRequestConditionsInnerOpEnum_exists =
    const DaySearchRequestConditionsInnerOpEnum._('exists');
const DaySearchRequestConditionsInnerOpEnum
    _$daySearchRequestConditionsInnerOpEnum_contains =
    const DaySearchRequestConditionsInnerOpEnum._('contains');

DaySearchRequestConditionsInnerOpEnum
    _$daySearchRequestConditionsInnerOpEnumValueOf(String name) {
  switch (name) {
    case 'exists':
      return _$daySearchRequestConditionsInnerOpEnum_exists;
    case 'contains':
      return _$daySearchRequestConditionsInnerOpEnum_contains;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<DaySearchRequestConditionsInnerOpEnum>
    _$daySearchRequestConditionsInnerOpEnumValues = BuiltSet<
        DaySearchRequestConditionsInnerOpEnum>(const <DaySearchRequestConditionsInnerOpEnum>[
  _$daySearchRequestConditionsInnerOpEnum_exists,
  _$daySearchRequestConditionsInnerOpEnum_contains,
]);

Serializer<DaySearchRequestConditionsInnerFieldEnum>
    _$daySearchRequestConditionsInnerFieldEnumSerializer =
    _$DaySearchRequestConditionsInnerFieldEnumSerializer();
Serializer<DaySearchRequestConditionsInnerOpEnum>
    _$daySearchRequestConditionsInnerOpEnumSerializer =
    _$DaySearchRequestConditionsInnerOpEnumSerializer();

class _$DaySearchRequestConditionsInnerFieldEnumSerializer
    implements PrimitiveSerializer<DaySearchRequestConditionsInnerFieldEnum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'notes': 'notes',
    'bookmarks': 'bookmarks',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'notes': 'notes',
    'bookmarks': 'bookmarks',
  };

  @override
  final Iterable<Type> types = const <Type>[
    DaySearchRequestConditionsInnerFieldEnum
  ];
  @override
  final String wireName = 'DaySearchRequestConditionsInnerFieldEnum';

  @override
  Object serialize(Serializers serializers,
          DaySearchRequestConditionsInnerFieldEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  DaySearchRequestConditionsInnerFieldEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      DaySearchRequestConditionsInnerFieldEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$DaySearchRequestConditionsInnerOpEnumSerializer
    implements PrimitiveSerializer<DaySearchRequestConditionsInnerOpEnum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'exists': 'exists',
    'contains': 'contains',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'exists': 'exists',
    'contains': 'contains',
  };

  @override
  final Iterable<Type> types = const <Type>[
    DaySearchRequestConditionsInnerOpEnum
  ];
  @override
  final String wireName = 'DaySearchRequestConditionsInnerOpEnum';

  @override
  Object serialize(
          Serializers serializers, DaySearchRequestConditionsInnerOpEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  DaySearchRequestConditionsInnerOpEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      DaySearchRequestConditionsInnerOpEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$DaySearchRequestConditionsInner
    extends DaySearchRequestConditionsInner {
  @override
  final AnyOf anyOf;

  factory _$DaySearchRequestConditionsInner(
          [void Function(DaySearchRequestConditionsInnerBuilder)? updates]) =>
      (DaySearchRequestConditionsInnerBuilder()..update(updates))._build();

  _$DaySearchRequestConditionsInner._({required this.anyOf}) : super._();
  @override
  DaySearchRequestConditionsInner rebuild(
          void Function(DaySearchRequestConditionsInnerBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  DaySearchRequestConditionsInnerBuilder toBuilder() =>
      DaySearchRequestConditionsInnerBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is DaySearchRequestConditionsInner && anyOf == other.anyOf;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, anyOf.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'DaySearchRequestConditionsInner')
          ..add('anyOf', anyOf))
        .toString();
  }
}

class DaySearchRequestConditionsInnerBuilder
    implements
        Builder<DaySearchRequestConditionsInner,
            DaySearchRequestConditionsInnerBuilder> {
  _$DaySearchRequestConditionsInner? _$v;

  AnyOf? _anyOf;
  AnyOf? get anyOf => _$this._anyOf;
  set anyOf(AnyOf? anyOf) => _$this._anyOf = anyOf;

  DaySearchRequestConditionsInnerBuilder() {
    DaySearchRequestConditionsInner._defaults(this);
  }

  DaySearchRequestConditionsInnerBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _anyOf = $v.anyOf;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(DaySearchRequestConditionsInner other) {
    _$v = other as _$DaySearchRequestConditionsInner;
  }

  @override
  void update(void Function(DaySearchRequestConditionsInnerBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  DaySearchRequestConditionsInner build() => _build();

  _$DaySearchRequestConditionsInner _build() {
    final _$result = _$v ??
        _$DaySearchRequestConditionsInner._(
          anyOf: BuiltValueNullFieldError.checkNotNull(
              anyOf, r'DaySearchRequestConditionsInner', 'anyOf'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
