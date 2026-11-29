//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'analysis_delete_request.g.dart';

/// AnalysisDeleteRequest
///
/// Properties:
/// * [allVersions]
/// * [sessionIds]
@BuiltValue()
abstract class AnalysisDeleteRequest
    implements Built<AnalysisDeleteRequest, AnalysisDeleteRequestBuilder> {
  @BuiltValueField(wireName: r'all_versions')
  bool? get allVersions;

  @BuiltValueField(wireName: r'session_ids')
  BuiltList<int>? get sessionIds;

  AnalysisDeleteRequest._();

  factory AnalysisDeleteRequest(
      [void updates(AnalysisDeleteRequestBuilder b)]) = _$AnalysisDeleteRequest;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(AnalysisDeleteRequestBuilder b) =>
      b..allVersions = false;

  @BuiltValueSerializer(custom: true)
  static Serializer<AnalysisDeleteRequest> get serializer =>
      _$AnalysisDeleteRequestSerializer();
}

class _$AnalysisDeleteRequestSerializer
    implements PrimitiveSerializer<AnalysisDeleteRequest> {
  @override
  final Iterable<Type> types = const [
    AnalysisDeleteRequest,
    _$AnalysisDeleteRequest
  ];

  @override
  final String wireName = r'AnalysisDeleteRequest';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    AnalysisDeleteRequest object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    if (object.allVersions != null) {
      yield r'all_versions';
      yield serializers.serialize(
        object.allVersions,
        specifiedType: const FullType(bool),
      );
    }
    if (object.sessionIds != null) {
      yield r'session_ids';
      yield serializers.serialize(
        object.sessionIds,
        specifiedType: const FullType(BuiltList, [FullType(int)]),
      );
    }
  }

  @override
  Object serialize(
    Serializers serializers,
    AnalysisDeleteRequest object, {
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
    required AnalysisDeleteRequestBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'all_versions':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(bool),
          ) as bool;
          result.allVersions = valueDes;
          break;
        case r'session_ids':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(BuiltList, [FullType(int)]),
          ) as BuiltList<int>;
          result.sessionIds.replace(valueDes);
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  AnalysisDeleteRequest deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = AnalysisDeleteRequestBuilder();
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
