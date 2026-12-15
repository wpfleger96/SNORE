//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/device_channel_stats.dart';
import 'package:snore_api/src/model/health_night_summary_read.dart';
import 'package:snore_api/src/model/running_ahi_segment.dart';
import 'package:snore_api/src/model/time_at_pressure.dart';
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/date.dart';
import 'package:snore_api/src/model/night_journal_read.dart';
import 'package:snore_api/src/model/index_source.dart';
import 'package:snore_api/src/model/leak_redline_stats.dart';
import 'package:snore_api/src/model/mask_on_span.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'day_detail.g.dart';

/// Full detail of a therapy day including per-metric stats.
///
/// Properties:
/// * [ahi]
/// * [ahiComputed]
/// * [avgLeak]
/// * [avgPressure]
/// * [avgSpo2]
/// * [cai]
/// * [caiComputed]
/// * [centralApneas] - Device-scored central apnea count for the night, including clear airway events
/// * [channelStats]
/// * [date]
/// * [deviceId]
/// * [epap95th]
/// * [epap995th]
/// * [epapMax]
/// * [epapMean]
/// * [epapMedian]
/// * [epapMin]
/// * [feeling]
/// * [hasBookmarks] - The night has user bookmarks
/// * [hasNotes] - The night has user notes
/// * [healthSleep]
/// * [hi]
/// * [hiComputed]
/// * [hypopneas] - Device-scored hypopnea count for the night
/// * [indexSource]
/// * [journal] - The user's own notes, feeling, weight, BMI and bookmarks for the night
/// * [leak95th]
/// * [leak995th]
/// * [leakMax]
/// * [leakMean]
/// * [leakMin]
/// * [leakRedline]
/// * [maskOnSpans]
/// * [oai]
/// * [oaiComputed]
/// * [obstructiveApneas] - Device-scored obstructive apnea count for the night
/// * [pressure95th]
/// * [pressure995th]
/// * [pressureMax]
/// * [pressureMedian]
/// * [pressureMin]
/// * [reras]
/// * [runningAhi]
/// * [sessionCount]
/// * [sessionIds]
/// * [spo2Max]
/// * [spo2Min]
/// * [timeAtPressure]
/// * [timeInApneaSeconds]
/// * [totalTherapyHours]
/// * [unclassifiedApneas]
@BuiltValue()
abstract class DayDetail implements Built<DayDetail, DayDetailBuilder> {
  @BuiltValueField(wireName: r'ahi')
  num? get ahi;

  @BuiltValueField(wireName: r'ahi_computed')
  num? get ahiComputed;

  @BuiltValueField(wireName: r'avg_leak')
  num? get avgLeak;

  @BuiltValueField(wireName: r'avg_pressure')
  num? get avgPressure;

  @BuiltValueField(wireName: r'avg_spo2')
  num? get avgSpo2;

  @BuiltValueField(wireName: r'cai')
  num? get cai;

  @BuiltValueField(wireName: r'cai_computed')
  num? get caiComputed;

  /// Device-scored central apnea count for the night, including clear airway events
  @BuiltValueField(wireName: r'central_apneas')
  int? get centralApneas;

  @BuiltValueField(wireName: r'channel_stats')
  DeviceChannelStats? get channelStats;

  @BuiltValueField(wireName: r'date')
  Date get date;

  @BuiltValueField(wireName: r'device_id')
  int get deviceId;

  @BuiltValueField(wireName: r'epap_95th')
  num? get epap95th;

  @BuiltValueField(wireName: r'epap_99_5th')
  num? get epap995th;

  @BuiltValueField(wireName: r'epap_max')
  num? get epapMax;

  @BuiltValueField(wireName: r'epap_mean')
  num? get epapMean;

  @BuiltValueField(wireName: r'epap_median')
  num? get epapMedian;

  @BuiltValueField(wireName: r'epap_min')
  num? get epapMin;

  @BuiltValueField(wireName: r'feeling')
  int? get feeling;

  /// The night has user bookmarks
  @BuiltValueField(wireName: r'has_bookmarks')
  bool? get hasBookmarks;

  /// The night has user notes
  @BuiltValueField(wireName: r'has_notes')
  bool? get hasNotes;

  @BuiltValueField(wireName: r'health_sleep')
  HealthNightSummaryRead? get healthSleep;

  @BuiltValueField(wireName: r'hi')
  num? get hi;

  @BuiltValueField(wireName: r'hi_computed')
  num? get hiComputed;

  /// Device-scored hypopnea count for the night
  @BuiltValueField(wireName: r'hypopneas')
  int? get hypopneas;

  @BuiltValueField(wireName: r'index_source')
  IndexSource? get indexSource;
  // enum indexSourceEnum {  device,  derived,  };

  /// The user's own notes, feeling, weight, BMI and bookmarks for the night
  @BuiltValueField(wireName: r'journal')
  NightJournalRead? get journal;

  @BuiltValueField(wireName: r'leak_95th')
  num? get leak95th;

  @BuiltValueField(wireName: r'leak_99_5th')
  num? get leak995th;

  @BuiltValueField(wireName: r'leak_max')
  num? get leakMax;

  @BuiltValueField(wireName: r'leak_mean')
  num? get leakMean;

  @BuiltValueField(wireName: r'leak_min')
  num? get leakMin;

  @BuiltValueField(wireName: r'leak_redline')
  LeakRedlineStats? get leakRedline;

  @BuiltValueField(wireName: r'mask_on_spans')
  BuiltList<MaskOnSpan>? get maskOnSpans;

  @BuiltValueField(wireName: r'oai')
  num? get oai;

  @BuiltValueField(wireName: r'oai_computed')
  num? get oaiComputed;

  /// Device-scored obstructive apnea count for the night
  @BuiltValueField(wireName: r'obstructive_apneas')
  int? get obstructiveApneas;

  @BuiltValueField(wireName: r'pressure_95th')
  num? get pressure95th;

  @BuiltValueField(wireName: r'pressure_99_5th')
  num? get pressure995th;

  @BuiltValueField(wireName: r'pressure_max')
  num? get pressureMax;

  @BuiltValueField(wireName: r'pressure_median')
  num? get pressureMedian;

  @BuiltValueField(wireName: r'pressure_min')
  num? get pressureMin;

  @BuiltValueField(wireName: r'reras')
  int? get reras;

  @BuiltValueField(wireName: r'running_ahi')
  BuiltList<RunningAhiSegment>? get runningAhi;

  @BuiltValueField(wireName: r'session_count')
  int get sessionCount;

  @BuiltValueField(wireName: r'session_ids')
  BuiltList<int>? get sessionIds;

  @BuiltValueField(wireName: r'spo2_max')
  num? get spo2Max;

  @BuiltValueField(wireName: r'spo2_min')
  num? get spo2Min;

  @BuiltValueField(wireName: r'time_at_pressure')
  TimeAtPressure? get timeAtPressure;

  @BuiltValueField(wireName: r'time_in_apnea_seconds')
  num? get timeInApneaSeconds;

  @BuiltValueField(wireName: r'total_therapy_hours')
  num? get totalTherapyHours;

  @BuiltValueField(wireName: r'unclassified_apneas')
  int? get unclassifiedApneas;

  DayDetail._();

  factory DayDetail([void updates(DayDetailBuilder b)]) = _$DayDetail;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(DayDetailBuilder b) => b
    ..centralApneas = 0
    ..hasBookmarks = false
    ..hasNotes = false
    ..hypopneas = 0
    ..obstructiveApneas = 0;

  @BuiltValueSerializer(custom: true)
  static Serializer<DayDetail> get serializer => _$DayDetailSerializer();
}

class _$DayDetailSerializer implements PrimitiveSerializer<DayDetail> {
  @override
  final Iterable<Type> types = const [DayDetail, _$DayDetail];

  @override
  final String wireName = r'DayDetail';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    DayDetail object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.ahi != null) {
      yield r'ahi';
      yield serializers.serialize(
        object.ahi,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.ahiComputed != null) {
      yield r'ahi_computed';
      yield serializers.serialize(
        object.ahiComputed,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.avgLeak != null) {
      yield r'avg_leak';
      yield serializers.serialize(
        object.avgLeak,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.avgPressure != null) {
      yield r'avg_pressure';
      yield serializers.serialize(
        object.avgPressure,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.avgSpo2 != null) {
      yield r'avg_spo2';
      yield serializers.serialize(
        object.avgSpo2,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.cai != null) {
      yield r'cai';
      yield serializers.serialize(
        object.cai,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.caiComputed != null) {
      yield r'cai_computed';
      yield serializers.serialize(
        object.caiComputed,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.centralApneas != null) {
      yield r'central_apneas';
      yield serializers.serialize(
        object.centralApneas,
        specifiedType: const FullType(int),
      );
    }
    if (object.channelStats != null) {
      yield r'channel_stats';
      yield serializers.serialize(
        object.channelStats,
        specifiedType: const FullType.nullable(DeviceChannelStats),
      );
    }
    yield r'date';
    yield serializers.serialize(
      object.date,
      specifiedType: const FullType(Date),
    );
    yield r'device_id';
    yield serializers.serialize(
      object.deviceId,
      specifiedType: const FullType(int),
    );
    if (object.epap95th != null) {
      yield r'epap_95th';
      yield serializers.serialize(
        object.epap95th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.epap995th != null) {
      yield r'epap_99_5th';
      yield serializers.serialize(
        object.epap995th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.epapMax != null) {
      yield r'epap_max';
      yield serializers.serialize(
        object.epapMax,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.epapMean != null) {
      yield r'epap_mean';
      yield serializers.serialize(
        object.epapMean,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.epapMedian != null) {
      yield r'epap_median';
      yield serializers.serialize(
        object.epapMedian,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.epapMin != null) {
      yield r'epap_min';
      yield serializers.serialize(
        object.epapMin,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.feeling != null) {
      yield r'feeling';
      yield serializers.serialize(
        object.feeling,
        specifiedType: const FullType.nullable(int),
      );
    }
    if (object.hasBookmarks != null) {
      yield r'has_bookmarks';
      yield serializers.serialize(
        object.hasBookmarks,
        specifiedType: const FullType(bool),
      );
    }
    if (object.hasNotes != null) {
      yield r'has_notes';
      yield serializers.serialize(
        object.hasNotes,
        specifiedType: const FullType(bool),
      );
    }
    if (object.healthSleep != null) {
      yield r'health_sleep';
      yield serializers.serialize(
        object.healthSleep,
        specifiedType: const FullType.nullable(HealthNightSummaryRead),
      );
    }
    if (object.hi != null) {
      yield r'hi';
      yield serializers.serialize(
        object.hi,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.hiComputed != null) {
      yield r'hi_computed';
      yield serializers.serialize(
        object.hiComputed,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.hypopneas != null) {
      yield r'hypopneas';
      yield serializers.serialize(
        object.hypopneas,
        specifiedType: const FullType(int),
      );
    }
    if (object.indexSource != null) {
      yield r'index_source';
      yield serializers.serialize(
        object.indexSource,
        specifiedType: const FullType.nullable(IndexSource),
      );
    }
    if (object.journal != null) {
      yield r'journal';
      yield serializers.serialize(
        object.journal,
        specifiedType: const FullType(NightJournalRead),
      );
    }
    if (object.leak95th != null) {
      yield r'leak_95th';
      yield serializers.serialize(
        object.leak95th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.leak995th != null) {
      yield r'leak_99_5th';
      yield serializers.serialize(
        object.leak995th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.leakMax != null) {
      yield r'leak_max';
      yield serializers.serialize(
        object.leakMax,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.leakMean != null) {
      yield r'leak_mean';
      yield serializers.serialize(
        object.leakMean,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.leakMin != null) {
      yield r'leak_min';
      yield serializers.serialize(
        object.leakMin,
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
    if (object.oai != null) {
      yield r'oai';
      yield serializers.serialize(
        object.oai,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.oaiComputed != null) {
      yield r'oai_computed';
      yield serializers.serialize(
        object.oaiComputed,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.obstructiveApneas != null) {
      yield r'obstructive_apneas';
      yield serializers.serialize(
        object.obstructiveApneas,
        specifiedType: const FullType(int),
      );
    }
    if (object.pressure95th != null) {
      yield r'pressure_95th';
      yield serializers.serialize(
        object.pressure95th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.pressure995th != null) {
      yield r'pressure_99_5th';
      yield serializers.serialize(
        object.pressure995th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.pressureMax != null) {
      yield r'pressure_max';
      yield serializers.serialize(
        object.pressureMax,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.pressureMedian != null) {
      yield r'pressure_median';
      yield serializers.serialize(
        object.pressureMedian,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.pressureMin != null) {
      yield r'pressure_min';
      yield serializers.serialize(
        object.pressureMin,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.reras != null) {
      yield r'reras';
      yield serializers.serialize(
        object.reras,
        specifiedType: const FullType.nullable(int),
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
    yield r'session_count';
    yield serializers.serialize(
      object.sessionCount,
      specifiedType: const FullType(int),
    );
    if (object.sessionIds != null) {
      yield r'session_ids';
      yield serializers.serialize(
        object.sessionIds,
        specifiedType: const FullType(BuiltList, [FullType(int)]),
      );
    }
    if (object.spo2Max != null) {
      yield r'spo2_max';
      yield serializers.serialize(
        object.spo2Max,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.spo2Min != null) {
      yield r'spo2_min';
      yield serializers.serialize(
        object.spo2Min,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.timeAtPressure != null) {
      yield r'time_at_pressure';
      yield serializers.serialize(
        object.timeAtPressure,
        specifiedType: const FullType.nullable(TimeAtPressure),
      );
    }
    yield r'time_in_apnea_seconds';
    yield object.timeInApneaSeconds == null
        ? null
        : serializers.serialize(
            object.timeInApneaSeconds,
            specifiedType: const FullType.nullable(num),
          );
    if (object.totalTherapyHours != null) {
      yield r'total_therapy_hours';
      yield serializers.serialize(
        object.totalTherapyHours,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.unclassifiedApneas != null) {
      yield r'unclassified_apneas';
      yield serializers.serialize(
        object.unclassifiedApneas,
        specifiedType: const FullType.nullable(int),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    DayDetail object, {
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
    required DayDetailBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'ahi':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.ahi = valueDes;
          break;
        case r'ahi_computed':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.ahiComputed = valueDes;
          break;
        case r'avg_leak':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgLeak = valueDes;
          break;
        case r'avg_pressure':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgPressure = valueDes;
          break;
        case r'avg_spo2':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.avgSpo2 = valueDes;
          break;
        case r'cai':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.cai = valueDes;
          break;
        case r'cai_computed':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.caiComputed = valueDes;
          break;
        case r'central_apneas':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.centralApneas = valueDes;
          break;
        case r'channel_stats':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(DeviceChannelStats),
          ) as DeviceChannelStats?;
          if (valueDes == null) continue;
          result.channelStats.replace(valueDes);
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
            specifiedType: const FullType(int),
          ) as int;
          result.deviceId = valueDes;
          break;
        case r'epap_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.epap95th = valueDes;
          break;
        case r'epap_99_5th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.epap995th = valueDes;
          break;
        case r'epap_max':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.epapMax = valueDes;
          break;
        case r'epap_mean':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.epapMean = valueDes;
          break;
        case r'epap_median':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.epapMedian = valueDes;
          break;
        case r'epap_min':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.epapMin = valueDes;
          break;
        case r'feeling':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.feeling = valueDes;
          break;
        case r'has_bookmarks':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.hasBookmarks = valueDes;
          break;
        case r'has_notes':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.hasNotes = valueDes;
          break;
        case r'health_sleep':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(HealthNightSummaryRead),
          ) as HealthNightSummaryRead?;
          if (valueDes == null) continue;
          result.healthSleep.replace(valueDes);
          break;
        case r'hi':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.hi = valueDes;
          break;
        case r'hi_computed':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.hiComputed = valueDes;
          break;
        case r'hypopneas':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.hypopneas = valueDes;
          break;
        case r'index_source':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(IndexSource),
          ) as IndexSource?;
          if (valueDes == null) continue;
          result.indexSource = valueDes;
          break;
        case r'journal':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(NightJournalRead),
          ) as NightJournalRead;
          result.journal.replace(valueDes);
          break;
        case r'leak_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.leak95th = valueDes;
          break;
        case r'leak_99_5th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.leak995th = valueDes;
          break;
        case r'leak_max':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.leakMax = valueDes;
          break;
        case r'leak_mean':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.leakMean = valueDes;
          break;
        case r'leak_min':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.leakMin = valueDes;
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
        case r'oai':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.oai = valueDes;
          break;
        case r'oai_computed':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.oaiComputed = valueDes;
          break;
        case r'obstructive_apneas':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.obstructiveApneas = valueDes;
          break;
        case r'pressure_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.pressure95th = valueDes;
          break;
        case r'pressure_99_5th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.pressure995th = valueDes;
          break;
        case r'pressure_max':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.pressureMax = valueDes;
          break;
        case r'pressure_median':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.pressureMedian = valueDes;
          break;
        case r'pressure_min':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.pressureMin = valueDes;
          break;
        case r'reras':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.reras = valueDes;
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
        case r'session_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionCount = valueDes;
          break;
        case r'session_ids':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(int)]),
          ) as BuiltList<int>;
          result.sessionIds.replace(valueDes);
          break;
        case r'spo2_max':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.spo2Max = valueDes;
          break;
        case r'spo2_min':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.spo2Min = valueDes;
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
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.timeInApneaSeconds = valueDes;
          break;
        case r'total_therapy_hours':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.totalTherapyHours = valueDes;
          break;
        case r'unclassified_apneas':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.unclassifiedApneas = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  DayDetail deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = DayDetailBuilder();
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
