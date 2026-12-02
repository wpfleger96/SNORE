//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/session_list_item.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'delete_preview.g.dart';

/// Preview of sessions and related data to be deleted.
///
/// Properties:
/// * [eventCount] - Total events to be deleted
/// * [sessions] - Sessions to be deleted
/// * [statsCount] - Total statistics records to be deleted
/// * [waveformCount] - Total waveform records to be deleted
@BuiltValue()
abstract class DeletePreview
    implements Built<DeletePreview, DeletePreviewBuilder> {
  /// Total events to be deleted
  @BuiltValueField(wireName: r'event_count')
  int get eventCount;

  /// Sessions to be deleted
  @BuiltValueField(wireName: r'sessions')
  BuiltList<SessionListItem> get sessions;

  /// Total statistics records to be deleted
  @BuiltValueField(wireName: r'stats_count')
  int get statsCount;

  /// Total waveform records to be deleted
  @BuiltValueField(wireName: r'waveform_count')
  int get waveformCount;

  DeletePreview._();

  factory DeletePreview([void updates(DeletePreviewBuilder b)]) =
      _$DeletePreview;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(DeletePreviewBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<DeletePreview> get serializer =>
      _$DeletePreviewSerializer();
}

class _$DeletePreviewSerializer implements PrimitiveSerializer<DeletePreview> {
  @override
  final Iterable<Type> types = const [DeletePreview, _$DeletePreview];

  @override
  final String wireName = r'DeletePreview';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    DeletePreview object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'event_count';
    yield serializers.serialize(
      object.eventCount,
      specifiedType: const FullType(int),
    );
    yield r'sessions';
    yield serializers.serialize(
      object.sessions,
      specifiedType: const FullType(BuiltList, [FullType(SessionListItem)]),
    );
    yield r'stats_count';
    yield serializers.serialize(
      object.statsCount,
      specifiedType: const FullType(int),
    );
    yield r'waveform_count';
    yield serializers.serialize(
      object.waveformCount,
      specifiedType: const FullType(int),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    DeletePreview object, {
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
    required DeletePreviewBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'event_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.eventCount = valueDes;
          break;
        case r'sessions':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType(BuiltList, [FullType(SessionListItem)]),
          ) as BuiltList<SessionListItem>;
          result.sessions.replace(valueDes);
          break;
        case r'stats_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.statsCount = valueDes;
          break;
        case r'waveform_count':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.waveformCount = valueDes;
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  DeletePreview deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = DeletePreviewBuilder();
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
