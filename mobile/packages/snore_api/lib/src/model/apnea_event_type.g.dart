// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'apnea_event_type.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const ApneaEventType _$OA = const ApneaEventType._('OA');
const ApneaEventType _$CA = const ApneaEventType._('CA');
const ApneaEventType _$MA = const ApneaEventType._('MA');
const ApneaEventType _$UA = const ApneaEventType._('UA');

ApneaEventType _$valueOf(String name) {
  switch (name) {
    case 'OA':
      return _$OA;
    case 'CA':
      return _$CA;
    case 'MA':
      return _$MA;
    case 'UA':
      return _$UA;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<ApneaEventType> _$values =
    BuiltSet<ApneaEventType>(const <ApneaEventType>[
  _$OA,
  _$CA,
  _$MA,
  _$UA,
]);

class _$ApneaEventTypeMeta {
  const _$ApneaEventTypeMeta();
  ApneaEventType get OA => _$OA;
  ApneaEventType get CA => _$CA;
  ApneaEventType get MA => _$MA;
  ApneaEventType get UA => _$UA;
  ApneaEventType valueOf(String name) => _$valueOf(name);
  BuiltSet<ApneaEventType> get values => _$values;
}

abstract class _$ApneaEventTypeMixin {
  // ignore: non_constant_identifier_names
  _$ApneaEventTypeMeta get ApneaEventType => const _$ApneaEventTypeMeta();
}

Serializer<ApneaEventType> _$apneaEventTypeSerializer =
    _$ApneaEventTypeSerializer();

class _$ApneaEventTypeSerializer
    implements PrimitiveSerializer<ApneaEventType> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'OA': 'OA',
    'CA': 'CA',
    'MA': 'MA',
    'UA': 'UA',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'OA': 'OA',
    'CA': 'CA',
    'MA': 'MA',
    'UA': 'UA',
  };

  @override
  final Iterable<Type> types = const <Type>[ApneaEventType];
  @override
  final String wireName = 'ApneaEventType';

  @override
  Object serialize(Serializers serializers, ApneaEventType object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  ApneaEventType deserialize(Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      ApneaEventType.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
