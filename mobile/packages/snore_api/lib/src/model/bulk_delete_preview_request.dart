//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/date.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'bulk_delete_preview_request.g.dart';

/// BulkDeletePreviewRequest
///
/// Properties:
/// * [deleteAll]
/// * [device]
/// * [fromDate]
/// * [sessionIds]
/// * [toDate]
@BuiltValue()
abstract class BulkDeletePreviewRequest
    implements
        Built<BulkDeletePreviewRequest, BulkDeletePreviewRequestBuilder> {
  @BuiltValueField(wireName: r'delete_all')
  bool? get deleteAll;

  @BuiltValueField(wireName: r'device')
  String? get device;

  @BuiltValueField(wireName: r'from_date')
  Date? get fromDate;

  @BuiltValueField(wireName: r'session_ids')
  BuiltList<int>? get sessionIds;

  @BuiltValueField(wireName: r'to_date')
  Date? get toDate;

  BulkDeletePreviewRequest._();

  factory BulkDeletePreviewRequest(
          [void updates(BulkDeletePreviewRequestBuilder b)]) =
      _$BulkDeletePreviewRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(BulkDeletePreviewRequestBuilder b) =>
      b..deleteAll = false;

  @BuiltValueSerializer(custom: true)
  static Serializer<BulkDeletePreviewRequest> get serializer =>
      _$BulkDeletePreviewRequestSerializer();
}

class _$BulkDeletePreviewRequestSerializer
    implements PrimitiveSerializer<BulkDeletePreviewRequest> {
  @override
  final Iterable<Type> types = const [
    BulkDeletePreviewRequest,
    _$BulkDeletePreviewRequest
  ];

  @override
  final String wireName = r'BulkDeletePreviewRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    BulkDeletePreviewRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.deleteAll != null) {
      yield r'delete_all';
      yield serializers.serialize(
        object.deleteAll,
        specifiedType: const FullType(bool),
      );
    }
    if (object.device != null) {
      yield r'device';
      yield serializers.serialize(
        object.device,
        specifiedType: const FullType.nullable(String),
      );
    }
    if (object.fromDate != null) {
      yield r'from_date';
      yield serializers.serialize(
        object.fromDate,
        specifiedType: const FullType.nullable(Date),
      );
    }
    if (object.sessionIds != null) {
      yield r'session_ids';
      yield serializers.serialize(
        object.sessionIds,
        specifiedType: const FullType.nullable(BuiltList, [FullType(int)]),
      );
    }
    if (object.toDate != null) {
      yield r'to_date';
      yield serializers.serialize(
        object.toDate,
        specifiedType: const FullType.nullable(Date),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    BulkDeletePreviewRequest object, {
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
    required BulkDeletePreviewRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'delete_all':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.deleteAll = valueDes;
          break;
        case r'device':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.device = valueDes;
          break;
        case r'from_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(Date),
          ) as Date?;
          if (valueDes == null) continue;
          result.fromDate = valueDes;
          break;
        case r'session_ids':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(BuiltList, [FullType(int)]),
          ) as BuiltList<int>?;
          if (valueDes == null) continue;
          result.sessionIds.replace(valueDes);
          break;
        case r'to_date':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(Date),
          ) as Date?;
          if (valueDes == null) continue;
          result.toDate = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  BulkDeletePreviewRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = BulkDeletePreviewRequestBuilder();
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
