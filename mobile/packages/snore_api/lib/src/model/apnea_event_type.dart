//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'apnea_event_type.g.dart';

class ApneaEventType extends EnumClass {
  @BuiltValueEnumConst(wireName: r'OA')
  static const ApneaEventType OA = _$OA;
  @BuiltValueEnumConst(wireName: r'CA')
  static const ApneaEventType CA = _$CA;
  @BuiltValueEnumConst(wireName: r'MA')
  static const ApneaEventType MA = _$MA;
  @BuiltValueEnumConst(wireName: r'UA')
  static const ApneaEventType UA = _$UA;

  static Serializer<ApneaEventType> get serializer =>
      _$apneaEventTypeSerializer;

  const ApneaEventType._(String name) : super(name);

  static BuiltSet<ApneaEventType> get values => _$values;
  static ApneaEventType valueOf(String name) => _$valueOf(name);
}

/// Optionally, enum_class can generate a mixin to go with your enum for use
/// with Angular. It exposes your enum constants as getters. So, if you mix it
/// in to your Dart component class, the values become available to the
/// corresponding Angular template.
///
/// Trigger mixin generation by writing a line like this one next to your enum.
abstract class ApneaEventTypeMixin = Object with _$ApneaEventTypeMixin;
