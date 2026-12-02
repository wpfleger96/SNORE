//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/device_channel_stats.dart';
import 'package:snore_api/src/model/running_ahi_segment.dart';
import 'package:snore_api/src/model/session_setting.dart';
import 'package:snore_api/src/model/mask_log_entry_response.dart';
import 'package:snore_api/src/model/time_at_pressure.dart';
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/date.dart';
import 'package:snore_api/src/model/leak_redline_stats.dart';
import 'package:snore_api/src/model/mask_on_span.dart';
import 'package:snore_api/src/model/session_statistics.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'session_detail.g.dart';

/// Detailed view of a single session with all metadata.
///
/// Properties:
/// * [activeMask]
/// * [channelStats]
/// * [dataQualityNotes]
/// * [deviceId] - The device that recorded the session
/// * [deviceManufacturer]
/// * [deviceModel]
/// * [deviceSerial]
/// * [deviceSessionId]
/// * [durationHours] - Session duration in hours
/// * [durationSeconds] - Session duration in seconds
/// * [enabled]
/// * [endTime]
/// * [epap995th]
/// * [eventCount]
/// * [hasEventData]
/// * [hasStatistics]
/// * [id]
/// * [importSource]
/// * [leak995th]
/// * [leakRedline]
/// * [maskOnSpans]
/// * [parserVersion]
/// * [pressure995th]
/// * [runningAhi]
/// * [settings]
/// * [startTime]
/// * [statistics]
/// * [therapyDay] - Therapy day (noon-cutoff date): sessions before 12:00 belong to the previous calendar day
/// * [therapyMode]
/// * [timeAtPressure]
/// * [timeInApneaSeconds] - OSCAR's total time in apnea: the summed durations of this session's device-scored obstructive, central, mixed and unclassified apneas and hypopneas, in seconds (RERAs and flow limitations excluded). Events with no recorded duration add nothing, which on ResMed is every hypopnea.
/// * [waveformCount]
/// * [waveformTypes]
@BuiltValue()
abstract class SessionDetail
    implements Built<SessionDetail, SessionDetailBuilder> {
  @BuiltValueField(wireName: r'active_mask')
  MaskLogEntryResponse? get activeMask;

  @BuiltValueField(wireName: r'channel_stats')
  DeviceChannelStats? get channelStats;

  @BuiltValueField(wireName: r'data_quality_notes')
  BuiltList<String>? get dataQualityNotes;

  /// The device that recorded the session
  @BuiltValueField(wireName: r'device_id')
  int get deviceId;

  @BuiltValueField(wireName: r'device_manufacturer')
  String? get deviceManufacturer;

  @BuiltValueField(wireName: r'device_model')
  String? get deviceModel;

  @BuiltValueField(wireName: r'device_serial')
  String? get deviceSerial;

  @BuiltValueField(wireName: r'device_session_id')
  String get deviceSessionId;

  /// Session duration in hours
  @BuiltValueField(wireName: r'duration_hours')
  num get durationHours;

  /// Session duration in seconds
  @BuiltValueField(wireName: r'duration_seconds')
  num get durationSeconds;

  @BuiltValueField(wireName: r'enabled')
  bool get enabled;

  @BuiltValueField(wireName: r'end_time')
  DateTime get endTime;

  @BuiltValueField(wireName: r'epap_99_5th')
  num? get epap995th;

  @BuiltValueField(wireName: r'event_count')
  int get eventCount;

  @BuiltValueField(wireName: r'has_event_data')
  bool get hasEventData;

  @BuiltValueField(wireName: r'has_statistics')
  bool get hasStatistics;

  @BuiltValueField(wireName: r'id')
  int get id;

  @BuiltValueField(wireName: r'import_source')
  String? get importSource;

  @BuiltValueField(wireName: r'leak_99_5th')
  num? get leak995th;

  @BuiltValueField(wireName: r'leak_redline')
  LeakRedlineStats? get leakRedline;

  @BuiltValueField(wireName: r'mask_on_spans')
  BuiltList<MaskOnSpan>? get maskOnSpans;

  @BuiltValueField(wireName: r'parser_version')
  String? get parserVersion;

  @BuiltValueField(wireName: r'pressure_99_5th')
  num? get pressure995th;

  @BuiltValueField(wireName: r'running_ahi')
  BuiltList<RunningAhiSegment>? get runningAhi;

  @BuiltValueField(wireName: r'settings')
  BuiltList<SessionSetting>? get settings;

  @BuiltValueField(wireName: r'start_time')
  DateTime get startTime;

  @BuiltValueField(wireName: r'statistics')
  SessionStatistics? get statistics;

  /// Therapy day (noon-cutoff date): sessions before 12:00 belong to the previous calendar day
  @BuiltValueField(wireName: r'therapy_day')
  Date get therapyDay;

  @BuiltValueField(wireName: r'therapy_mode')
  String? get therapyMode;

  @BuiltValueField(wireName: r'time_at_pressure')
  TimeAtPressure? get timeAtPressure;

  /// OSCAR's total time in apnea: the summed durations of this session's device-scored obstructive, central, mixed and unclassified apneas and hypopneas, in seconds (RERAs and flow limitations excluded). Events with no recorded duration add nothing, which on ResMed is every hypopnea.
  @BuiltValueField(wireName: r'time_in_apnea_seconds')
  num get timeInApneaSeconds;

  @BuiltValueField(wireName: r'waveform_count')
  int get waveformCount;

  @BuiltValueField(wireName: r'waveform_types')
  BuiltList<String> get waveformTypes;

  SessionDetail._();

  factory SessionDetail([void updates(SessionDetailBuilder b)]) =
      _$SessionDetail;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(SessionDetailBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<SessionDetail> get serializer =>
      _$SessionDetailSerializer();
}

class _$SessionDetailSerializer implements PrimitiveSerializer<SessionDetail> {
  @override
  final Iterable<Type> types = const [SessionDetail, _$SessionDetail];

  @override
  final String wireName = r'SessionDetail';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    SessionDetail object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.activeMask != null) {
      yield r'active_mask';
      yield serializers.serialize(
        object.activeMask,
        specifiedType: const FullType.nullable(MaskLogEntryResponse),
      );
    }
    if (object.channelStats != null) {
      yield r'channel_stats';
      yield serializers.serialize(
        object.channelStats,
        specifiedType: const FullType.nullable(DeviceChannelStats),
      );
    }
    if (object.dataQualityNotes != null) {
      yield r'data_quality_notes';
      yield serializers.serialize(
        object.dataQualityNotes,
        specifiedType: const FullType(BuiltList, [FullType(String)]),
      );
    }
    yield r'device_id';
    yield serializers.serialize(
      object.deviceId,
      specifiedType: const FullType(int),
    );
    yield r'device_manufacturer';
    yield object.deviceManufacturer == null
        ? null
        : serializers.serialize(
            object.deviceManufacturer,
            specifiedType: const FullType.nullable(String),
          );
    yield r'device_model';
    yield object.deviceModel == null
        ? null
        : serializers.serialize(
            object.deviceModel,
            specifiedType: const FullType.nullable(String),
          );
    yield r'device_serial';
    yield object.deviceSerial == null
        ? null
        : serializers.serialize(
            object.deviceSerial,
            specifiedType: const FullType.nullable(String),
          );
    yield r'device_session_id';
    yield serializers.serialize(
      object.deviceSessionId,
      specifiedType: const FullType(String),
    );
    yield r'duration_hours';
    yield serializers.serialize(
      object.durationHours,
      specifiedType: const FullType(num),
    );
    yield r'duration_seconds';
    yield serializers.serialize(
      object.durationSeconds,
      specifiedType: const FullType(num),
    );
    yield r'enabled';
    yield serializers.serialize(
      object.enabled,
      specifiedType: const FullType(bool),
    );
    yield r'end_time';
    yield serializers.serialize(
      object.endTime,
      specifiedType: const FullType(DateTime),
    );
    if (object.epap995th != null) {
      yield r'epap_99_5th';
      yield serializers.serialize(
        object.epap995th,
        specifiedType: const FullType.nullable(num),
      );
    }
    yield r'event_count';
    yield serializers.serialize(
      object.eventCount,
      specifiedType: const FullType(int),
    );
    yield r'has_event_data';
    yield serializers.serialize(
      object.hasEventData,
      specifiedType: const FullType(bool),
    );
    yield r'has_statistics';
    yield serializers.serialize(
      object.hasStatistics,
      specifiedType: const FullType(bool),
    );
    yield r'id';
    yield serializers.serialize(
      object.id,
      specifiedType: const FullType(int),
    );
    if (object.importSource != null) {
      yield r'import_source';
      yield serializers.serialize(
        object.importSource,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.leak995th != null) {
      yield r'leak_99_5th';
      yield serializers.serialize(
        object.leak995th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.leakRedline != null) {
      yield r'leak_redline';
      yield serializers.serialize(
        object.leakRedline,
        specifiedType: const FullType.nullable(LeakRedlineStats),
      );
    }
    if (object.maskOnSpans != null) {
      yield r'mask_on_spans';
      yield serializers.serialize(
        object.maskOnSpans,
        specifiedType:
            const FullType.nullable(BuiltList, [FullType(MaskOnSpan)]),
      );
    }
    if (object.parserVersion != null) {
      yield r'parser_version';
      yield serializers.serialize(
        object.parserVersion,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.pressure995th != null) {
      yield r'pressure_99_5th';
      yield serializers.serialize(
        object.pressure995th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.runningAhi != null) {
      yield r'running_ahi';
      yield serializers.serialize(
        object.runningAhi,
        specifiedType:
            const FullType.nullable(BuiltList, [FullType(RunningAhiSegment)]),
      );
    }
    if (object.settings != null) {
      yield r'settings';
      yield serializers.serialize(
        object.settings,
        specifiedType:
            const FullType.nullable(BuiltList, [FullType(SessionSetting)]),
      );
    }
    yield r'start_time';
    yield serializers.serialize(
      object.startTime,
      specifiedType: const FullType(DateTime),
    );
    if (object.statistics != null) {
      yield r'statistics';
      yield serializers.serialize(
        object.statistics,
        specifiedType: const FullType.nullable(SessionStatistics),
      );
    }
    yield r'therapy_day';
    yield serializers.serialize(
      object.therapyDay,
      specifiedType: const FullType(Date),
    );
    yield r'therapy_mode';
    yield object.therapyMode == null
        ? null
        : serializers.serialize(
            object.therapyMode,
            specifiedType: const FullType.nullable(String),
          );
    if (object.timeAtPressure != null) {
      yield r'time_at_pressure';
      yield serializers.serialize(
        object.timeAtPressure,
        specifiedType: const FullType.nullable(TimeAtPressure),
      );
    }
    yield r'time_in_apnea_seconds';
    yield serializers.serialize(
      object.timeInApneaSeconds,
      specifiedType: const FullType(num),
    );
    yield r'waveform_count';
    yield serializers.serialize(
      object.waveformCount,
      specifiedType: const FullType(int),
    );
    yield r'waveform_types';
    yield serializers.serialize(
      object.waveformTypes,
      specifiedType: const FullType(BuiltList, [FullType(String)]),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    SessionDetail object, {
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
    required SessionDetailBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'active_mask':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(MaskLogEntryResponse),
          ) as MaskLogEntryResponse?;
          if (valueDes == null) continue;
          result.activeMask.replace(valueDes);
          break;
        case r'channel_stats':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(DeviceChannelStats),
          ) as DeviceChannelStats?;
          if (valueDes == null) continue;
          result.channelStats.replace(valueDes);
          break;
        case r'data_quality_notes':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(String)]),
          ) as BuiltList<String>;
          result.dataQualityNotes.replace(valueDes);
          break;
        case r'device_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.deviceId = valueDes;
          break;
        case r'device_manufacturer':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.deviceManufacturer = valueDes;
          break;
        case r'device_model':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.deviceModel = valueDes;
          break;
        case r'device_serial':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.deviceSerial = valueDes;
          break;
        case r'device_session_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.deviceSessionId = valueDes;
          break;
        case r'duration_hours':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.durationHours = valueDes;
          break;
        case r'duration_seconds':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.durationSeconds = valueDes;
          break;
        case r'enabled':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.enabled = valueDes;
          break;
        case r'end_time':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(DateTime),
          ) as DateTime;
          result.endTime = valueDes;
          break;
        case r'epap_99_5th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.epap995th = valueDes;
          break;
        case r'event_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.eventCount = valueDes;
          break;
        case r'has_event_data':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.hasEventData = valueDes;
          break;
        case r'has_statistics':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.hasStatistics = valueDes;
          break;
        case r'id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.id = valueDes;
          break;
        case r'import_source':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.importSource = valueDes;
          break;
        case r'leak_99_5th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.leak995th = valueDes;
          break;
        case r'leak_redline':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(LeakRedlineStats),
          ) as LeakRedlineStats?;
          if (valueDes == null) continue;
          result.leakRedline.replace(valueDes);
          break;
        case r'mask_on_spans':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType.nullable(BuiltList, [FullType(MaskOnSpan)]),
          ) as BuiltList<MaskOnSpan>?;
          if (valueDes == null) continue;
          result.maskOnSpans.replace(valueDes);
          break;
        case r'parser_version':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.parserVersion = valueDes;
          break;
        case r'pressure_99_5th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.pressure995th = valueDes;
          break;
        case r'running_ahi':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(
                BuiltList, [FullType(RunningAhiSegment)]),
          ) as BuiltList<RunningAhiSegment>?;
          if (valueDes == null) continue;
          result.runningAhi.replace(valueDes);
          break;
        case r'settings':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType.nullable(BuiltList, [FullType(SessionSetting)]),
          ) as BuiltList<SessionSetting>?;
          if (valueDes == null) continue;
          result.settings.replace(valueDes);
          break;
        case r'start_time':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(DateTime),
          ) as DateTime;
          result.startTime = valueDes;
          break;
        case r'statistics':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(SessionStatistics),
          ) as SessionStatistics?;
          if (valueDes == null) continue;
          result.statistics.replace(valueDes);
          break;
        case r'therapy_day':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(Date),
          ) as Date;
          result.therapyDay = valueDes;
          break;
        case r'therapy_mode':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.therapyMode = valueDes;
          break;
        case r'time_at_pressure':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(TimeAtPressure),
          ) as TimeAtPressure?;
          if (valueDes == null) continue;
          result.timeAtPressure.replace(valueDes);
          break;
        case r'time_in_apnea_seconds':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(num),
          ) as num;
          result.timeInApneaSeconds = valueDes;
          break;
        case r'waveform_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.waveformCount = valueDes;
          break;
        case r'waveform_types':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(String)]),
          ) as BuiltList<String>;
          result.waveformTypes.replace(valueDes);
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  SessionDetail deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = SessionDetailBuilder();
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
