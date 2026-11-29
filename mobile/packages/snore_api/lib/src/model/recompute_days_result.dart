//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'recompute_days_result.g.dart';

/// Result of re-deriving every Day row from stored session data.
///
/// Properties:
/// * [daysPruned] - Day rows deleted because no session references them
/// * [daysRecomputed] - Day rows re-aggregated and kept
@BuiltValue()
abstract class RecomputeDaysResult
    implements Built<RecomputeDaysResult, RecomputeDaysResultBuilder> {
  /// Day rows deleted because no session references them
  @BuiltValueField(wireName: r'days_pruned')
  int get daysPruned;

  /// Day rows re-aggregated and kept
  @BuiltValueField(wireName: r'days_recomputed')
  int get daysRecomputed;

  RecomputeDaysResult._();

  factory RecomputeDaysResult([void updates(RecomputeDaysResultBuilder b)]) =
      _$RecomputeDaysResult;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(RecomputeDaysResultBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<RecomputeDaysResult> get serializer =>
      _$RecomputeDaysResultSerializer();
}

class _$RecomputeDaysResultSerializer
    implements PrimitiveSerializer<RecomputeDaysResult> {
  @override
  final Iterable<Type> types = const [
    RecomputeDaysResult,
    _$RecomputeDaysResult
  ];

  @override
  final String wireName = r'RecomputeDaysResult';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    RecomputeDaysResult object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'days_pruned';
    yield serializers.serialize(
      object.daysPruned,
      specifiedType: const FullType(int),
    );
    yield r'days_recomputed';
    yield serializers.serialize(
      object.daysRecomputed,
      specifiedType: const FullType(int),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    RecomputeDaysResult object, {
    FullType specifiedType = FullType.unspecified,
  }) {
    return _serializeProperties(serializers, object,
            specifiedType: specifiedType)
        .toList();
  }

  void _deserializeProperties(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
    required List<Object?> serializedList,
    required RecomputeDaysResultBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'days_pruned':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.daysPruned = valueDes;
          break;
        case r'days_recomputed':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.daysRecomputed = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  RecomputeDaysResult deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = RecomputeDaysResultBuilder();
    final serializedList = (serialized as Iterable<Object?>).toList();
    final unhandled = <Object?>[];
    _deserializeProperties(
      serializers,
      serialized,
      specifiedType: specifiedType,
      serializedList: serializedList,
      unhandled: unhandled,
      result: result,
    );
    return result.build();
  }
}
