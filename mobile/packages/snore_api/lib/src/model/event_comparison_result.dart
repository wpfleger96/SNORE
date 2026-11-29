//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/event_comparison_detail.dart';
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'event_comparison_result.g.dart';

/// Result of comparing machine vs programmatic events for a session.
///
/// Properties:
/// * [falseNegatives] - [EXPERIMENTAL] Machine events missed by programmatic detection
/// * [falsePositivesApnea] - [EXPERIMENTAL] Programmatic apneas not in machine events
/// * [falsePositivesHypopnea] - [EXPERIMENTAL] Programmatic hypopneas not in machine events
/// * [falsePositivesRera] - [EXPERIMENTAL] Programmatic RERAs not in machine events; always empty when the device scored no RERAs
/// * [machineEventCount] - Machine-scored apneas and hypopneas, plus RERAs when the device scored any
/// * [matchedEvents] - [EXPERIMENTAL] Programmatic/machine event pairs matched one-to-one within tolerance (each event in at most one pair)
/// * [mode] - Detection mode used (e.g., 'aasm')
/// * [programmaticEventCount] - [EXPERIMENTAL] Programmatically-detected apneas and hypopneas, plus RERAs when the device scored any
/// * [sessionId] - Session database ID
@BuiltValue()
abstract class EventComparisonResult
    implements Built<EventComparisonResult, EventComparisonResultBuilder> {
  /// [EXPERIMENTAL] Machine events missed by programmatic detection
  @BuiltValueField(wireName: r'false_negatives')
  BuiltList<EventComparisonDetail>? get falseNegatives;

  /// [EXPERIMENTAL] Programmatic apneas not in machine events
  @BuiltValueField(wireName: r'false_positives_apnea')
  BuiltList<EventComparisonDetail>? get falsePositivesApnea;

  /// [EXPERIMENTAL] Programmatic hypopneas not in machine events
  @BuiltValueField(wireName: r'false_positives_hypopnea')
  BuiltList<EventComparisonDetail>? get falsePositivesHypopnea;

  /// [EXPERIMENTAL] Programmatic RERAs not in machine events; always empty when the device scored no RERAs
  @BuiltValueField(wireName: r'false_positives_rera')
  BuiltList<EventComparisonDetail>? get falsePositivesRera;

  /// Machine-scored apneas and hypopneas, plus RERAs when the device scored any
  @BuiltValueField(wireName: r'machine_event_count')
  int get machineEventCount;

  /// [EXPERIMENTAL] Programmatic/machine event pairs matched one-to-one within tolerance (each event in at most one pair)
  @BuiltValueField(wireName: r'matched_events')
  int get matchedEvents;

  /// Detection mode used (e.g., 'aasm')
  @BuiltValueField(wireName: r'mode')
  String get mode;

  /// [EXPERIMENTAL] Programmatically-detected apneas and hypopneas, plus RERAs when the device scored any
  @BuiltValueField(wireName: r'programmatic_event_count')
  int get programmaticEventCount;

  /// Session database ID
  @BuiltValueField(wireName: r'session_id')
  int get sessionId;

  EventComparisonResult._();

  factory EventComparisonResult(
      [void updates(EventComparisonResultBuilder b)]) = _$EventComparisonResult;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(EventComparisonResultBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<EventComparisonResult> get serializer =>
      _$EventComparisonResultSerializer();
}

class _$EventComparisonResultSerializer
    implements PrimitiveSerializer<EventComparisonResult> {
  @override
  final Iterable<Type> types = const [
    EventComparisonResult,
    _$EventComparisonResult
  ];

  @override
  final String wireName = r'EventComparisonResult';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    EventComparisonResult object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.falseNegatives != null) {
      yield r'false_negatives';
      yield serializers.serialize(
        object.falseNegatives,
        specifiedType:
            const FullType(BuiltList, [FullType(EventComparisonDetail)]),
      );
    }
    if (object.falsePositivesApnea != null) {
      yield r'false_positives_apnea';
      yield serializers.serialize(
        object.falsePositivesApnea,
        specifiedType:
            const FullType(BuiltList, [FullType(EventComparisonDetail)]),
      );
    }
    if (object.falsePositivesHypopnea != null) {
      yield r'false_positives_hypopnea';
      yield serializers.serialize(
        object.falsePositivesHypopnea,
        specifiedType:
            const FullType(BuiltList, [FullType(EventComparisonDetail)]),
      );
    }
    if (object.falsePositivesRera != null) {
      yield r'false_positives_rera';
      yield serializers.serialize(
        object.falsePositivesRera,
        specifiedType:
            const FullType(BuiltList, [FullType(EventComparisonDetail)]),
      );
    }
    yield r'machine_event_count';
    yield serializers.serialize(
      object.machineEventCount,
      specifiedType: const FullType(int),
    );
    yield r'matched_events';
    yield serializers.serialize(
      object.matchedEvents,
      specifiedType: const FullType(int),
    );
    yield r'mode';
    yield serializers.serialize(
      object.mode,
      specifiedType: const FullType(String),
    );
    yield r'programmatic_event_count';
    yield serializers.serialize(
      object.programmaticEventCount,
      specifiedType: const FullType(int),
    );
    yield r'session_id';
    yield serializers.serialize(
      object.sessionId,
      specifiedType: const FullType(int),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    EventComparisonResult object, {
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
    required EventComparisonResultBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'false_negatives':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType(BuiltList, [FullType(EventComparisonDetail)]),
          ) as BuiltList<EventComparisonDetail>;
          result.falseNegatives.replace(valueDes);
          break;
        case r'false_positives_apnea':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType(BuiltList, [FullType(EventComparisonDetail)]),
          ) as BuiltList<EventComparisonDetail>;
          result.falsePositivesApnea.replace(valueDes);
          break;
        case r'false_positives_hypopnea':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType(BuiltList, [FullType(EventComparisonDetail)]),
          ) as BuiltList<EventComparisonDetail>;
          result.falsePositivesHypopnea.replace(valueDes);
          break;
        case r'false_positives_rera':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType(BuiltList, [FullType(EventComparisonDetail)]),
          ) as BuiltList<EventComparisonDetail>;
          result.falsePositivesRera.replace(valueDes);
          break;
        case r'machine_event_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.machineEventCount = valueDes;
          break;
        case r'matched_events':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.matchedEvents = valueDes;
          break;
        case r'mode':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.mode = valueDes;
          break;
        case r'programmatic_event_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.programmaticEventCount = valueDes;
          break;
        case r'session_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionId = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  EventComparisonResult deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = EventComparisonResultBuilder();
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
