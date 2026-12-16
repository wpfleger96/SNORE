//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/date.dart';
import 'package:snore_api/src/model/index_source.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'night_search_result.g.dart';

/// A night that meets every search condition, on the device that matched.
///
/// Properties:
/// * [ahi]
/// * [ahiComputed]
/// * [bmi]
/// * [date]
/// * [deviceId]
/// * [feeling]
/// * [hasBookmarks] - The night has user bookmarks
/// * [hasNotes] - The night has user notes
/// * [indexSource]
/// * [leak95th]
/// * [leakMedian]
/// * [sessionCount]
/// * [totalTherapyHours]
/// * [weightKg]
@BuiltValue()
abstract class NightSearchResult
    implements Built<NightSearchResult, NightSearchResultBuilder> {
  @BuiltValueField(wireName: r'ahi')
  num? get ahi;

  @BuiltValueField(wireName: r'ahi_computed')
  num? get ahiComputed;

  @BuiltValueField(wireName: r'bmi')
  num? get bmi;

  @BuiltValueField(wireName: r'date')
  Date get date;

  @BuiltValueField(wireName: r'device_id')
  int get deviceId;

  @BuiltValueField(wireName: r'feeling')
  int? get feeling;

  /// The night has user bookmarks
  @BuiltValueField(wireName: r'has_bookmarks')
  bool? get hasBookmarks;

  /// The night has user notes
  @BuiltValueField(wireName: r'has_notes')
  bool? get hasNotes;

  @BuiltValueField(wireName: r'index_source')
  IndexSource? get indexSource;
  // enum indexSourceEnum {  device,  derived,  };

  @BuiltValueField(wireName: r'leak_95th')
  num? get leak95th;

  @BuiltValueField(wireName: r'leak_median')
  num? get leakMedian;

  @BuiltValueField(wireName: r'session_count')
  int get sessionCount;

  @BuiltValueField(wireName: r'total_therapy_hours')
  num? get totalTherapyHours;

  @BuiltValueField(wireName: r'weight_kg')
  num? get weightKg;

  NightSearchResult._();

  factory NightSearchResult([void updates(NightSearchResultBuilder b)]) =
      _$NightSearchResult;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(NightSearchResultBuilder b) => b
    ..hasBookmarks = false
    ..hasNotes = false;

  @BuiltValueSerializer(custom: true)
  static Serializer<NightSearchResult> get serializer =>
      _$NightSearchResultSerializer();
}

class _$NightSearchResultSerializer
    implements PrimitiveSerializer<NightSearchResult> {
  @override
  final Iterable<Type> types = const [NightSearchResult, _$NightSearchResult];

  @override
  final String wireName = r'NightSearchResult';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    NightSearchResult object, {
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
    if (object.bmi != null) {
      yield r'bmi';
      yield serializers.serialize(
        object.bmi,
        specifiedType: const FullType.nullable(num),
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
    if (object.indexSource != null) {
      yield r'index_source';
      yield serializers.serialize(
        object.indexSource,
        specifiedType: const FullType.nullable(IndexSource),
      );
    }
    if (object.leak95th != null) {
      yield r'leak_95th';
      yield serializers.serialize(
        object.leak95th,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.leakMedian != null) {
      yield r'leak_median';
      yield serializers.serialize(
        object.leakMedian,
        specifiedType: const FullType.nullable(num),
      );
    }
    yield r'session_count';
    yield serializers.serialize(
      object.sessionCount,
      specifiedType: const FullType(int),
    );
    if (object.totalTherapyHours != null) {
      yield r'total_therapy_hours';
      yield serializers.serialize(
        object.totalTherapyHours,
        specifiedType: const FullType.nullable(num),
      );
    }
    if (object.weightKg != null) {
      yield r'weight_kg';
      yield serializers.serialize(
        object.weightKg,
        specifiedType: const FullType.nullable(num),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    NightSearchResult object, {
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
    required NightSearchResultBuilder result,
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
        case r'bmi':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.bmi = valueDes;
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
        case r'index_source':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(IndexSource),
          ) as IndexSource?;
          if (valueDes == null) continue;
          result.indexSource = valueDes;
          break;
        case r'leak_95th':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.leak95th = valueDes;
          break;
        case r'leak_median':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.leakMedian = valueDes;
          break;
        case r'session_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.sessionCount = valueDes;
          break;
        case r'total_therapy_hours':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.totalTherapyHours = valueDes;
          break;
        case r'weight_kg':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.weightKg = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  NightSearchResult deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = NightSearchResultBuilder();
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
