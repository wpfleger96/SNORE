// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'flow_severity.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const FlowSeverity _$normal = const FlowSeverity._('normal');
const FlowSeverity _$mild = const FlowSeverity._('mild');
const FlowSeverity _$mildModerate = const FlowSeverity._('mildModerate');
const FlowSeverity _$moderate = const FlowSeverity._('moderate');
const FlowSeverity _$moderateSevere = const FlowSeverity._('moderateSevere');
const FlowSeverity _$severe = const FlowSeverity._('severe');

FlowSeverity _$valueOf(String name) {
  switch (name) {
    case 'normal':
      return _$normal;
    case 'mild':
      return _$mild;
    case 'mildModerate':
      return _$mildModerate;
    case 'moderate':
      return _$moderate;
    case 'moderateSevere':
      return _$moderateSevere;
    case 'severe':
      return _$severe;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<FlowSeverity> _$values =
    BuiltSet<FlowSeverity>(const <FlowSeverity>[
  _$normal,
  _$mild,
  _$mildModerate,
  _$moderate,
  _$moderateSevere,
  _$severe,
]);

class _$FlowSeverityMeta {
  const _$FlowSeverityMeta();
  FlowSeverity get normal => _$normal;
  FlowSeverity get mild => _$mild;
  FlowSeverity get mildModerate => _$mildModerate;
  FlowSeverity get moderate => _$moderate;
  FlowSeverity get moderateSevere => _$moderateSevere;
  FlowSeverity get severe => _$severe;
  FlowSeverity valueOf(String name) => _$valueOf(name);
  BuiltSet<FlowSeverity> get values => _$values;
}

abstract class _$FlowSeverityMixin {
  // ignore: non_constant_identifier_names
  _$FlowSeverityMeta get FlowSeverity => const _$FlowSeverityMeta();
}

Serializer<FlowSeverity> _$flowSeveritySerializer = _$FlowSeveritySerializer();

class _$FlowSeveritySerializer implements PrimitiveSerializer<FlowSeverity> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'normal': 'normal',
    'mild': 'mild',
    'mildModerate': 'mild-moderate',
    'moderate': 'moderate',
    'moderateSevere': 'moderate-severe',
    'severe': 'severe',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'normal': 'normal',
    'mild': 'mild',
    'mild-moderate': 'mildModerate',
    'moderate': 'moderate',
    'moderate-severe': 'moderateSevere',
    'severe': 'severe',
  };

  @override
  final Iterable<Type> types = const <Type>[FlowSeverity];
  @override
  final String wireName = 'FlowSeverity';

  @override
  Object serialize(Serializers serializers, FlowSeverity object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  FlowSeverity deserialize(Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      FlowSeverity.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
