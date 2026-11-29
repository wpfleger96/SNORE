//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/rera_session_validation.dart';
import 'package:snore_api/src/model/rera_aggregate_metrics.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'rera_validation_report.g.dart';

/// Complete RERA validation report.
///
/// Properties:
/// * [aggregate] - Aggregate metrics
/// * [dateRangeEnd] - End date of the requested range
/// * [dateRangeStart] - Start date of the requested range
/// * [reportDate] - Report generation timestamp (YYYY-MM-DD HH:MM:SS)
/// * [sessions] - Per-session results
@BuiltValue()
abstract class ReraValidationReport
    implements Built<ReraValidationReport, ReraValidationReportBuilder> {
  /// Aggregate metrics
  @BuiltValueField(wireName: r'aggregate')
  ReraAggregateMetrics get aggregate;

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
  BuiltList<ReraSessionValidation> get sessions;

  ReraValidationReport._();

  factory ReraValidationReport([void updates(ReraValidationReportBuilder b)]) =
      _$ReraValidationReport;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(ReraValidationReportBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<ReraValidationReport> get serializer =>
      _$ReraValidationReportSerializer();
}

class _$ReraValidationReportSerializer
    implements PrimitiveSerializer<ReraValidationReport> {
  @override
  final Iterable<Type> types = const [
    ReraValidationReport,
    _$ReraValidationReport
  ];

  @override
  final String wireName = r'ReraValidationReport';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    ReraValidationReport object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'aggregate';
    yield serializers.serialize(
      object.aggregate,
      specifiedType: const FullType(ReraAggregateMetrics),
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
          const FullType(BuiltList, [FullType(ReraSessionValidation)]),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    ReraValidationReport object, {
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
    required ReraValidationReportBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'aggregate':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(ReraAggregateMetrics),
          ) as ReraAggregateMetrics;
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
            specifiedType:
                const FullType(BuiltList, [FullType(ReraSessionValidation)]),
          ) as BuiltList<ReraSessionValidation>;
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
  ReraValidationReport deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = ReraValidationReportBuilder();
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
