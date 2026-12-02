//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/fl_aggregate_metrics.dart';
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/fl_session_validation.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'fl_validation_report.g.dart';

/// Complete FL signal validation report.
///
/// Properties:
/// * [aggregate] - Aggregate metrics
/// * [dateRangeEnd] - End date of the requested range
/// * [dateRangeStart] - Start date of the requested range
/// * [reportDate] - Report generation timestamp (YYYY-MM-DD HH:MM:SS)
/// * [sessions] - Per-session results
@BuiltValue()
abstract class FlValidationReport
    implements Built<FlValidationReport, FlValidationReportBuilder> {
  /// Aggregate metrics
  @BuiltValueField(wireName: r'aggregate')
  FlAggregateMetrics get aggregate;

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
  BuiltList<FlSessionValidation> get sessions;

  FlValidationReport._();

  factory FlValidationReport([void updates(FlValidationReportBuilder b)]) =
      _$FlValidationReport;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(FlValidationReportBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<FlValidationReport> get serializer =>
      _$FlValidationReportSerializer();
}

class _$FlValidationReportSerializer
    implements PrimitiveSerializer<FlValidationReport> {
  @override
  final Iterable<Type> types = const [FlValidationReport, _$FlValidationReport];

  @override
  final String wireName = r'FlValidationReport';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    FlValidationReport object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'aggregate';
    yield serializers.serialize(
      object.aggregate,
      specifiedType: const FullType(FlAggregateMetrics),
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
      specifiedType: const FullType(BuiltList, [FullType(FlSessionValidation)]),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    FlValidationReport object, {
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
    required FlValidationReportBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'aggregate':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(FlAggregateMetrics),
          ) as FlAggregateMetrics;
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
                const FullType(BuiltList, [FullType(FlSessionValidation)]),
          ) as BuiltList<FlSessionValidation>;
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
  FlValidationReport deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = FlValidationReportBuilder();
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
