//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/date.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'analysis_list_item.g.dart';

/// Session with analysis status for listing.
///
/// Properties:
/// * [analysisId]
/// * [durationHours]
/// * [hasAnalysis]
/// * [sessionDate]
/// * [sessionId]
@BuiltValue()
abstract class AnalysisListItem
    implements Built<AnalysisListItem, AnalysisListItemBuilder> {
  @BuiltValueField(wireName: r'analysis_id')
  int? get analysisId;

  @BuiltValueField(wireName: r'duration_hours')
  num? get durationHours;

  @BuiltValueField(wireName: r'has_analysis')
  bool get hasAnalysis;

  @BuiltValueField(wireName: r'session_date')
  Date get sessionDate;

  @BuiltValueField(wireName: r'session_id')
  int get sessionId;

  AnalysisListItem._();

  factory AnalysisListItem([void updates(AnalysisListItemBuilder b)]) =
      _$AnalysisListItem;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(AnalysisListItemBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<AnalysisListItem> get serializer =>
      _$AnalysisListItemSerializer();
}

class _$AnalysisListItemSerializer
    implements PrimitiveSerializer<AnalysisListItem> {
  @override
  final Iterable<Type> types = const [AnalysisListItem, _$AnalysisListItem];

  @override
  final String wireName = r'AnalysisListItem';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    AnalysisListItem object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.analysisId != null) {
      yield r'analysis_id';
      yield serializers.serialize(
        object.analysisId,
        specifiedType: const FullType.nullable(int),
      );
    }
    if (object.durationHours != null) {
      yield r'duration_hours';
      yield serializers.serialize(
        object.durationHours,
        specifiedType: const FullType.nullable(num),
      );
    }
    yield r'has_analysis';
    yield serializers.serialize(
      object.hasAnalysis,
      specifiedType: const FullType(bool),
    );
    yield r'session_date';
    yield serializers.serialize(
      object.sessionDate,
      specifiedType: const FullType(Date),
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
    AnalysisListItem object, {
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
    required AnalysisListItemBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'analysis_id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(int),
          ) as int?;
          if (valueDes == null) continue;
          result.analysisId = valueDes;
          break;
        case r'duration_hours':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(num),
          ) as num?;
          if (valueDes == null) continue;
          result.durationHours = valueDes;
          break;
        case r'has_analysis':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.hasAnalysis = valueDes;
          break;
        case r'session_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(Date),
          ) as Date;
          result.sessionDate = valueDes;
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
  AnalysisListItem deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = AnalysisListItemBuilder();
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
