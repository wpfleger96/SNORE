//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'database_stats_public.g.dart';

/// DatabaseStatsPublic
///
/// Properties:
/// * [analysisCount] - Number of analysis results
/// * [analysisCoveragePct] - Percentage of analyzable sessions (those with a flow waveform) that have been analyzed: sessions_with_analysis / analyzable_session_count * 100
/// * [analyzableSessionCount] - Sessions having a flow waveform (prerequisite for analysis)
/// * [dayCount] - Number of days
/// * [deviceCount] - Number of devices
/// * [eventCount] - Number of events
/// * [eventCoveragePct] - Percentage of sessions with events
/// * [firstSession]
/// * [lastSession]
/// * [patternCount] - Number of detected patterns
/// * [profileCount] - Number of profiles
/// * [sessionCount] - Number of sessions
/// * [sessionsWithAnalysis] - Distinct sessions having at least one analysis result
/// * [sessionsWithEvents] - Sessions that have event data
/// * [sessionsWithWaveforms] - Sessions that have waveform data
/// * [sizeMb] - Database file size in megabytes
/// * [waveformCount] - Number of waveform records
/// * [waveformCoveragePct] - Percentage of sessions with waveforms
@BuiltValue()
abstract class DatabaseStatsPublic
    implements Built<DatabaseStatsPublic, DatabaseStatsPublicBuilder> {
  /// Number of analysis results
  @BuiltValueField(wireName: r'analysis_count')
  int get analysisCount;

  /// Percentage of analyzable sessions (those with a flow waveform) that have been analyzed: sessions_with_analysis / analyzable_session_count * 100
  @BuiltValueField(wireName: r'analysis_coverage_pct')
  num get analysisCoveragePct;

  /// Sessions having a flow waveform (prerequisite for analysis)
  @BuiltValueField(wireName: r'analyzable_session_count')
  int get analyzableSessionCount;

  /// Number of days
  @BuiltValueField(wireName: r'day_count')
  int get dayCount;

  /// Number of devices
  @BuiltValueField(wireName: r'device_count')
  int get deviceCount;

  /// Number of events
  @BuiltValueField(wireName: r'event_count')
  int get eventCount;

  /// Percentage of sessions with events
  @BuiltValueField(wireName: r'event_coverage_pct')
  num get eventCoveragePct;

  @BuiltValueField(wireName: r'first_session')
  DateTime? get firstSession;

  @BuiltValueField(wireName: r'last_session')
  DateTime? get lastSession;

  /// Number of detected patterns
  @BuiltValueField(wireName: r'pattern_count')
  int get patternCount;

  /// Number of profiles
  @BuiltValueField(wireName: r'profile_count')
  int get profileCount;

  /// Number of sessions
  @BuiltValueField(wireName: r'session_count')
  int get sessionCount;

  /// Distinct sessions having at least one analysis result
  @BuiltValueField(wireName: r'sessions_with_analysis')
  int get sessionsWithAnalysis;

  /// Sessions that have event data
  @BuiltValueField(wireName: r'sessions_with_events')
  int get sessionsWithEvents;

  /// Sessions that have waveform data
  @BuiltValueField(wireName: r'sessions_with_waveforms')
  int get sessionsWithWaveforms;

  /// Database file size in megabytes
  @BuiltValueField(wireName: r'size_mb')
  num get sizeMb;

  /// Number of waveform records
  @BuiltValueField(wireName: r'waveform_count')
  int get waveformCount;

  /// Percentage of sessions with waveforms
  @BuiltValueField(wireName: r'waveform_coverage_pct')
  num get waveformCoveragePct;

  DatabaseStatsPublic._();

  factory DatabaseStatsPublic([void updates(DatabaseStatsPublicBuilder b)]) =
      _$DatabaseStatsPublic;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(DatabaseStatsPublicBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<DatabaseStatsPublic> get serializer =>
      _$DatabaseStatsPublicSerializer();
}

class _$DatabaseStatsPublicSerializer
    implements PrimitiveSerializer<DatabaseStatsPublic> {
  @override
  final Iterable<Type> types = const [
    DatabaseStatsPublic,
    _$DatabaseStatsPublic
  ];

  @override
  final String wireName = r'DatabaseStatsPublic';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    DatabaseStatsPublic object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'analysis_count';
    yield serializers.serialize(
      object.analysisCount,
      specifiedType: const FullType(int),
    );
    yield r'analysis_coverage_pct';
    yield serializers.serialize(
      object.analysisCoveragePct,
      specifiedType: const FullType(num),
    );
    yield r'analyzable_session_count';
    yield serializers.serialize(
      object.analyzableSessionCount,
      specifiedType: const FullType(int),
    );
    yield r'day_count';
    yield serializers.serialize(
      object.dayCount,
      specifiedType: const FullType(int),
    );
    yield r'device_count';
    yield serializers.serialize(
      object.deviceCount,
      specifiedType: const FullType(int),
    );
    yield r'event_count';
    yield serializers.serialize(
      object.eventCount,
      specifiedType: const FullType(int),
    );
    yield r'event_coverage_pct';
    yield serializers.serialize(
      object.eventCoveragePct,
      specifiedType: const FullType(num),
    );
    if (object.firstSession != null) {
      yield r'first_session';
      yield serializers.serialize(
        object.firstSession,
        specifiedType: const FullType.nullable(DateTime),
      );
    }
    if (object.lastSession != null) {
      yield r'last_session';
      yield serializers.serialize(
        object.lastSession,
        specifiedType: const FullType.nullable(DateTime),
      );
    }
    yield r'pattern_count';
    yield serializers.serialize(
      object.patternCount,
      specifiedType: const FullType(int),
    );
    yield r'profile_count';
    yield serializers.serialize(
      object.profileCount,
      specifiedType: const FullType(int),
    );
    yield r'session_count';
    yield serializers.serialize(
      object.sessionCount,
      specifiedType: const FullType(int),
    );
    yield r'sessions_with_analysis';
    yield serializers.serialize(
      object.sessionsWithAnalysis,
      specifiedType: const FullType(int),
    );
    yield r'sessions_with_events';
    yield serializers.serialize(
      object.sessionsWithEvents,
      specifiedType: const FullType(int),
    );
    yield r'sessions_with_waveforms';
    yield serializers.serialize(
      object.sessionsWithWaveforms,
      specifiedType: const FullType(int),
    );
    yield r'size_mb';
    yield serializers.serialize(
      object.sizeMb,
      specifiedType: const FullType(num),
    );
    yield r'waveform_count';
    yield serializers.serialize(
      object.waveformCount,
      specifiedType: const FullType(int),
    );
    yield r'waveform_coverage_pct';
    yield serializers.serialize(
      object.waveformCoveragePct,
      specifiedType: const FullType(num),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    DatabaseStatsPublic object, {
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
    required DatabaseStatsPublicBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'analysis_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.analysisCount = valueDes;
          break;
        case r'analysis_coverage_pct':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.analysisCoveragePct = valueDes;
          break;
        case r'analyzable_session_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.analyzableSessionCount = valueDes;
          break;
        case r'day_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.dayCount = valueDes;
          break;
        case r'device_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.deviceCount = valueDes;
          break;
        case r'event_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.eventCount = valueDes;
          break;
        case r'event_coverage_pct':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.eventCoveragePct = valueDes;
          break;
        case r'first_session':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(DateTime),
          ) as DateTime?;
          if (valueDes == null) continue;
          result.firstSession = valueDes;
          break;
        case r'last_session':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(DateTime),
          ) as DateTime?;
          if (valueDes == null) continue;
          result.lastSession = valueDes;
          break;
        case r'pattern_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.patternCount = valueDes;
          break;
        case r'profile_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.profileCount = valueDes;
          break;
        case r'session_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionCount = valueDes;
          break;
        case r'sessions_with_analysis':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionsWithAnalysis = valueDes;
          break;
        case r'sessions_with_events':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionsWithEvents = valueDes;
          break;
        case r'sessions_with_waveforms':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionsWithWaveforms = valueDes;
          break;
        case r'size_mb':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.sizeMb = valueDes;
          break;
        case r'waveform_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.waveformCount = valueDes;
          break;
        case r'waveform_coverage_pct':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.waveformCoveragePct = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  DatabaseStatsPublic deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = DatabaseStatsPublicBuilder();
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
