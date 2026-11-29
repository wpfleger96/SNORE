//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/apple_cross_aggregate.dart';
import 'package:snore_api/src/model/apple_cross_night_record.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'apple_cross_validation_report.g.dart';

/// Complete Apple Health cross-source night-level validation report.
///
/// Properties:
/// * [aggregate] - Coverage + correlations
/// * [dateRangeEnd] - End date of the requested range
/// * [dateRangeStart] - Start date of the requested range
/// * [nights] - Per-night records
/// * [reportDate] - Report generation timestamp (YYYY-MM-DD HH:MM:SS)
@BuiltValue()
abstract class AppleCrossValidationReport
    implements
        Built<AppleCrossValidationReport, AppleCrossValidationReportBuilder> {
  /// Coverage + correlations
  @BuiltValueField(wireName: r'aggregate')
  AppleCrossAggregate get aggregate;

  /// End date of the requested range
  @BuiltValueField(wireName: r'date_range_end')
  String get dateRangeEnd;

  /// Start date of the requested range
  @BuiltValueField(wireName: r'date_range_start')
  String get dateRangeStart;

  /// Per-night records
  @BuiltValueField(wireName: r'nights')
  BuiltList<AppleCrossNightRecord> get nights;

  /// Report generation timestamp (YYYY-MM-DD HH:MM:SS)
  @BuiltValueField(wireName: r'report_date')
  String get reportDate;

  AppleCrossValidationReport._();

  factory AppleCrossValidationReport(
          [void updates(AppleCrossValidationReportBuilder b)]) =
      _$AppleCrossValidationReport;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(AppleCrossValidationReportBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<AppleCrossValidationReport> get serializer =>
      _$AppleCrossValidationReportSerializer();
}

class _$AppleCrossValidationReportSerializer
    implements PrimitiveSerializer<AppleCrossValidationReport> {
  @override
  final Iterable<Type> types = const [
    AppleCrossValidationReport,
    _$AppleCrossValidationReport
  ];

  @override
  final String wireName = r'AppleCrossValidationReport';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    AppleCrossValidationReport object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'aggregate';
    yield serializers.serialize(
      object.aggregate,
      specifiedType: const FullType(AppleCrossAggregate),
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
    yield r'nights';
    yield serializers.serialize(
      object.nights,
      specifiedType:
          const FullType(BuiltList, [FullType(AppleCrossNightRecord)]),
    );
    yield r'report_date';
    yield serializers.serialize(
      object.reportDate,
      specifiedType: const FullType(String),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    AppleCrossValidationReport object, {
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
    required AppleCrossValidationReportBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'aggregate':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(AppleCrossAggregate),
          ) as AppleCrossAggregate;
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
        case r'nights':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType(BuiltList, [FullType(AppleCrossNightRecord)]),
          ) as BuiltList<AppleCrossNightRecord>;
          result.nights.replace(valueDes);
          break;
        case r'report_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.reportDate = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  AppleCrossValidationReport deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = AppleCrossValidationReportBuilder();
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
