//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/breath_trends_aggregate_metrics.dart';
import 'package:snore_api/src/model/breath_trends_session_validation.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'breath_trends_validation_report.g.dart';

/// Complete breath-trends validation report.
///
/// Properties:
/// * [aggregate] - Aggregate metrics
/// * [dateRangeEnd] - End date of the requested range
/// * [dateRangeStart] - Start date of the requested range
/// * [reportDate] - Report generation timestamp (YYYY-MM-DD HH:MM:SS)
/// * [sessions] - Per-session results
@BuiltValue()
abstract class BreathTrendsValidationReport
    implements
        Built<BreathTrendsValidationReport,
            BreathTrendsValidationReportBuilder> {
  /// Aggregate metrics
  @BuiltValueField(wireName: r'aggregate')
  BreathTrendsAggregateMetrics get aggregate;

  /// End date of the requested range
  @BuiltValueField(wireName: r'date_range_end')
  String get dateRangeEnd;

  /// Start date of the requested range
  @BuiltValueField(wireName: r'date_range_start')
  String get dateRangeStart;

  /// Report generation timestamp (YYYY-MM-DD HH:MM:SS)
  @BuiltValueField(wireName: r'report_date')
  String get reportDate;

  /// Per-session results
  @BuiltValueField(wireName: r'sessions')
  BuiltList<BreathTrendsSessionValidation> get sessions;

  BreathTrendsValidationReport._();

  factory BreathTrendsValidationReport(
          [void updates(BreathTrendsValidationReportBuilder b)]) =
      _$BreathTrendsValidationReport;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(BreathTrendsValidationReportBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<BreathTrendsValidationReport> get serializer =>
      _$BreathTrendsValidationReportSerializer();
}

class _$BreathTrendsValidationReportSerializer
    implements PrimitiveSerializer<BreathTrendsValidationReport> {
  @override
  final Iterable<Type> types = const [
    BreathTrendsValidationReport,
    _$BreathTrendsValidationReport
  ];

  @override
  final String wireName = r'BreathTrendsValidationReport';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    BreathTrendsValidationReport object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'aggregate';
    yield serializers.serialize(
      object.aggregate,
      specifiedType: const FullType(BreathTrendsAggregateMetrics),
    );
    yield r'date_range_end';
    yield serializers.serialize(
      object.dateRangeEnd,
      specifiedType: const FullType(String),
    );
    yield r'date_range_start';
    yield serializers.serialize(
      object.dateRangeStart,
      specifiedType: const FullType(String),
    );
    yield r'report_date';
    yield serializers.serialize(
      object.reportDate,
      specifiedType: const FullType(String),
    );
    yield r'sessions';
    yield serializers.serialize(
      object.sessions,
      specifiedType:
          const FullType(BuiltList, [FullType(BreathTrendsSessionValidation)]),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    BreathTrendsValidationReport object, {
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
    required BreathTrendsValidationReportBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'aggregate':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BreathTrendsAggregateMetrics),
          ) as BreathTrendsAggregateMetrics;
          result.aggregate.replace(valueDes);
          break;
        case r'date_range_end':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.dateRangeEnd = valueDes;
          break;
        case r'date_range_start':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.dateRangeStart = valueDes;
          break;
        case r'report_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.reportDate = valueDes;
          break;
        case r'sessions':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(
                BuiltList, [FullType(BreathTrendsSessionValidation)]),
          ) as BuiltList<BreathTrendsSessionValidation>;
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
  BreathTrendsValidationReport deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = BreathTrendsValidationReportBuilder();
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
