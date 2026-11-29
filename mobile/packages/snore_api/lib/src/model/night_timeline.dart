//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/lane_completeness.dart';
import 'package:snore_api/src/model/night_session.dart';
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/date.dart';
import 'package:snore_api/src/model/night_span.dart';
import 'package:snore_api/src/model/night_overlap.dart';
import 'package:snore_api/src/model/event_lane.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'night_timeline.g.dart';

/// One night's sessions and event lanes on a single axis.
///
/// Properties:
/// * [channels] - Channels at least one enabled session recorded, in chart order
/// * [completeness]
/// * [date]
/// * [deviceId]
/// * [durationSeconds] - night_start to the end of the last enabled session
/// * [excludedSessionCount] - Disabled sessions on the date
/// * [lanes] - Every lane the device has ever produced an event for, in OSCAR's Daily order, empty on a night without one
/// * [maskOnSpans]
/// * [nightStart]
/// * [otherDeviceIds] - Other devices with a night on this date, ascending
/// * [overlaps]
/// * [sessions]
@BuiltValue()
abstract class NightTimeline
    implements Built<NightTimeline, NightTimelineBuilder> {
  /// Channels at least one enabled session recorded, in chart order
  @BuiltValueField(wireName: r'channels')
  BuiltList<String> get channels;

  @BuiltValueField(wireName: r'completeness')
  LaneCompleteness get completeness;

  @BuiltValueField(wireName: r'date')
  Date get date;

  @BuiltValueField(wireName: r'device_id')
  int? get deviceId;

  /// night_start to the end of the last enabled session
  @BuiltValueField(wireName: r'duration_seconds')
  num get durationSeconds;

  /// Disabled sessions on the date
  @BuiltValueField(wireName: r'excluded_session_count')
  int get excludedSessionCount;

  /// Every lane the device has ever produced an event for, in OSCAR's Daily order, empty on a night without one
  @BuiltValueField(wireName: r'lanes')
  BuiltList<EventLane> get lanes;

  @BuiltValueField(wireName: r'mask_on_spans')
  BuiltList<NightSpan>? get maskOnSpans;

  @BuiltValueField(wireName: r'night_start')
  DateTime? get nightStart;

  /// Other devices with a night on this date, ascending
  @BuiltValueField(wireName: r'other_device_ids')
  BuiltList<int> get otherDeviceIds;

  @BuiltValueField(wireName: r'overlaps')
  BuiltList<NightOverlap> get overlaps;

  @BuiltValueField(wireName: r'sessions')
  BuiltList<NightSession> get sessions;

  NightTimeline._();

  factory NightTimeline([void updates(NightTimelineBuilder b)]) =
      _$NightTimeline;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(NightTimelineBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<NightTimeline> get serializer =>
      _$NightTimelineSerializer();
}

class _$NightTimelineSerializer implements PrimitiveSerializer<NightTimeline> {
  @override
  final Iterable<Type> types = const [NightTimeline, _$NightTimeline];

  @override
  final String wireName = r'NightTimeline';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    NightTimeline object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'channels';
    yield serializers.serialize(
      object.channels,
      specifiedType: const FullType(BuiltList, [FullType(String)]),
    );
    yield r'completeness';
    yield serializers.serialize(
      object.completeness,
      specifiedType: const FullType(LaneCompleteness),
    );
    yield r'date';
    yield serializers.serialize(
      object.date,
      specifiedType: const FullType(Date),
    );
    yield r'device_id';
    yield object.deviceId == null
        ? null
        : serializers.serialize(
            object.deviceId,
            specifiedType: const FullType.nullable(int),
          );
    yield r'duration_seconds';
    yield serializers.serialize(
      object.durationSeconds,
      specifiedType: const FullType(num),
    );
    yield r'excluded_session_count';
    yield serializers.serialize(
      object.excludedSessionCount,
      specifiedType: const FullType(int),
    );
    yield r'lanes';
    yield serializers.serialize(
      object.lanes,
      specifiedType: const FullType(BuiltList, [FullType(EventLane)]),
    );
    yield r'mask_on_spans';
    yield object.maskOnSpans == null
        ? null
        : serializers.serialize(
            object.maskOnSpans,
            specifiedType:
                const FullType.nullable(BuiltList, [FullType(NightSpan)]),
          );
    yield r'night_start';
    yield object.nightStart == null
        ? null
        : serializers.serialize(
            object.nightStart,
            specifiedType: const FullType.nullable(DateTime),
          );
    yield r'other_device_ids';
    yield serializers.serialize(
      object.otherDeviceIds,
      specifiedType: const FullType(BuiltList, [FullType(int)]),
    );
    yield r'overlaps';
    yield serializers.serialize(
      object.overlaps,
      specifiedType: const FullType(BuiltList, [FullType(NightOverlap)]),
    );
    yield r'sessions';
    yield serializers.serialize(
      object.sessions,
      specifiedType: const FullType(BuiltList, [FullType(NightSession)]),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    NightTimeline object, {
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
    required NightTimelineBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'channels':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(String)]),
          ) as BuiltList<String>;
          result.channels.replace(valueDes);
          break;
        case r'completeness':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(LaneCompleteness),
          ) as LaneCompleteness;
          result.completeness.replace(valueDes);
          break;
        case r'date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(Date),
          ) as Date;
          result.date = valueDes;
          break;
        case r'device_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.deviceId = valueDes;
          break;
        case r'duration_seconds':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.durationSeconds = valueDes;
          break;
        case r'excluded_session_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.excludedSessionCount = valueDes;
          break;
        case r'lanes':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(EventLane)]),
          ) as BuiltList<EventLane>;
          result.lanes.replace(valueDes);
          break;
        case r'mask_on_spans':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType.nullable(BuiltList, [FullType(NightSpan)]),
          ) as BuiltList<NightSpan>?;
          if (valueDes == null) continue;
          result.maskOnSpans.replace(valueDes);
          break;
        case r'night_start':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(DateTime),
          ) as DateTime?;
          if (valueDes == null) continue;
          result.nightStart = valueDes;
          break;
        case r'other_device_ids':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(int)]),
          ) as BuiltList<int>;
          result.otherDeviceIds.replace(valueDes);
          break;
        case r'overlaps':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(NightOverlap)]),
          ) as BuiltList<NightOverlap>;
          result.overlaps.replace(valueDes);
          break;
        case r'sessions':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(NightSession)]),
          ) as BuiltList<NightSession>;
          result.sessions.replace(valueDes);
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  NightTimeline deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = NightTimelineBuilder();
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
