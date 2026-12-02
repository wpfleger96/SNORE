//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/aggregate_metrics.dart';
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/session_validation.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'validation_report.g.dart';

/// Complete validation report.
///
/// Properties:
/// * [aggregate] - Aggregate metrics
/// * [dateRangeEnd] - End date of analyzed sessions
/// * [dateRangeStart] - Start date of analyzed sessions
/// * [reportDate] - Report generation date
/// * [sessions] - Per-session results
@BuiltValue()
abstract class ValidationReport
    implements Built<ValidationReport, ValidationReportBuilder> {
  /// Aggregate metrics
  @BuiltValueField(wireName: r'aggregate')
  AggregateMetrics get aggregate;

  /// End date of analyzed sessions
  @BuiltValueField(wireName: r'date_range_end')
  String get dateRangeEnd;

  /// Start date of analyzed sessions
  @BuiltValueField(wireName: r'date_range_start')
  String get dateRangeStart;

  /// Report generation date
  @BuiltValueField(wireName: r'report_date')
  String get reportDate;

  /// Per-session results
  @BuiltValueField(wireName: r'sessions')
  BuiltList<SessionValidation> get sessions;

  ValidationReport._();

  factory ValidationReport([void updates(ValidationReportBuilder b)]) =
      _$ValidationReport;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(ValidationReportBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<ValidationReport> get serializer =>
      _$ValidationReportSerializer();
}

class _$ValidationReportSerializer
    implements PrimitiveSerializer<ValidationReport> {
  @override
  final Iterable<Type> types = const [ValidationReport, _$ValidationReport];

  @override
  final String wireName = r'ValidationReport';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    ValidationReport object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'aggregate';
    yield serializers.serialize(
      object.aggregate,
      specifiedType: const FullType(AggregateMetrics),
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
      specifiedType: const FullType(BuiltList, [FullType(SessionValidation)]),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    ValidationReport object, {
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
    required ValidationReportBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'aggregate':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(AggregateMetrics),
          ) as AggregateMetrics;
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
                const FullType(BuiltList, [FullType(SessionValidation)]),
          ) as BuiltList<SessionValidation>;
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
  ValidationReport deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = ValidationReportBuilder();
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
