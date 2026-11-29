//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'flow_severity.g.dart';

class FlowSeverity extends EnumClass {
  @BuiltValueEnumConst(wireName: r'normal')
  static const FlowSeverity normal = _$normal;
  @BuiltValueEnumConst(wireName: r'mild')
  static const FlowSeverity mild = _$mild;
  @BuiltValueEnumConst(wireName: r'mild-moderate')
  static const FlowSeverity mildModerate = _$mildModerate;
  @BuiltValueEnumConst(wireName: r'moderate')
  static const FlowSeverity moderate = _$moderate;
  @BuiltValueEnumConst(wireName: r'moderate-severe')
  static const FlowSeverity moderateSevere = _$moderateSevere;
  @BuiltValueEnumConst(wireName: r'severe')
  static const FlowSeverity severe = _$severe;

  static Serializer<FlowSeverity> get serializer => _$flowSeveritySerializer;

  const FlowSeverity._(String name) : super(name);

  static BuiltSet<FlowSeverity> get values => _$values;
  static FlowSeverity valueOf(String name) => _$valueOf(name);
}

/// Optionally, enum_class can generate a mixin to go with your enum for use
/// with Angular. It exposes your enum constants as getters. So, if you mix it
/// in to your Dart component class, the values become available to the
/// corresponding Angular template.
///
/// Trigger mixin generation by writing a line like this one next to your enum.
abstract class FlowSeverityMixin = Object with _$FlowSeverityMixin;
