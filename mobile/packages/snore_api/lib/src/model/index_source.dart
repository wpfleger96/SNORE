//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'index_source.g.dart';

class IndexSource extends EnumClass {
  /// ``device``: the device-reported value; ``derived``: SNORE's recount or computed fallback.
  @BuiltValueEnumConst(wireName: r'device')
  static const IndexSource device = _$device;

  /// ``device``: the device-reported value; ``derived``: SNORE's recount or computed fallback.
  @BuiltValueEnumConst(wireName: r'derived')
  static const IndexSource derived = _$derived;

  static Serializer<IndexSource> get serializer => _$indexSourceSerializer;

  const IndexSource._(String name) : super(name);

  static BuiltSet<IndexSource> get values => _$values;
  static IndexSource valueOf(String name) => _$valueOf(name);
}

/// Optionally, enum_class can generate a mixin to go with your enum for use
/// with Angular. It exposes your enum constants as getters. So, if you mix it
/// in to your Dart component class, the values become available to the
/// corresponding Angular template.
///
/// Trigger mixin generation by writing a line like this one next to your enum.
abstract class IndexSourceMixin = Object with _$IndexSourceMixin;
