// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'index_source.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const IndexSource _$device = const IndexSource._('device');
const IndexSource _$derived = const IndexSource._('derived');

IndexSource _$valueOf(String name) {
  switch (name) {
    case 'device':
      return _$device;
    case 'derived':
      return _$derived;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<IndexSource> _$values =
    BuiltSet<IndexSource>(const <IndexSource>[
  _$device,
  _$derived,
]);

class _$IndexSourceMeta {
  const _$IndexSourceMeta();
  IndexSource get device => _$device;
  IndexSource get derived => _$derived;
  IndexSource valueOf(String name) => _$valueOf(name);
  BuiltSet<IndexSource> get values => _$values;
}

abstract class _$IndexSourceMixin {
  // ignore: non_constant_identifier_names
  _$IndexSourceMeta get IndexSource => const _$IndexSourceMeta();
}

Serializer<IndexSource> _$indexSourceSerializer = _$IndexSourceSerializer();

class _$IndexSourceSerializer implements PrimitiveSerializer<IndexSource> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'device': 'device',
    'derived': 'derived',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'device': 'device',
    'derived': 'derived',
  };

  @override
  final Iterable<Type> types = const <Type>[IndexSource];
  @override
  final String wireName = 'IndexSource';

  @override
  Object serialize(Serializers serializers, IndexSource object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  IndexSource deserialize(Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      IndexSource.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
