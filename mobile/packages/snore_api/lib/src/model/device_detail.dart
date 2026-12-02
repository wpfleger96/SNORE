//
// AUTO-GENERATED FILE, DO NOT MODIFY!
//

// ignore_for_file: unused_element
import 'package:snore_api/src/model/device_usage_summary.dart';
import 'package:built_collection/built_collection.dart';
import 'package:snore_api/src/model/settings_change.dart';
import 'package:built_value/built_value.dart';
import 'package:built_value/serializer.dart';

part 'device_detail.g.dart';

/// Full device detail including usage summary, current settings, and settings history.
///
/// Properties:
/// * [currentSettings]
/// * [firmwareVersion]
/// * [firstSeen]
/// * [hardwareVersion]
/// * [id]
/// * [lastImport]
/// * [manufacturer]
/// * [model]
/// * [productCode]
/// * [serialNumber]
/// * [settingsHistory]
/// * [usage]
@BuiltValue()
abstract class DeviceDetail
    implements Built<DeviceDetail, DeviceDetailBuilder> {
  @BuiltValueField(wireName: r'current_settings')
  BuiltMap<String, String>? get currentSettings;

  @BuiltValueField(wireName: r'firmware_version')
  String? get firmwareVersion;

  @BuiltValueField(wireName: r'first_seen')
  DateTime get firstSeen;

  @BuiltValueField(wireName: r'hardware_version')
  String? get hardwareVersion;

  @BuiltValueField(wireName: r'id')
  int get id;

  @BuiltValueField(wireName: r'last_import')
  DateTime? get lastImport;

  @BuiltValueField(wireName: r'manufacturer')
  String get manufacturer;

  @BuiltValueField(wireName: r'model')
  String get model;

  @BuiltValueField(wireName: r'product_code')
  String? get productCode;

  @BuiltValueField(wireName: r'serial_number')
  String get serialNumber;

  @BuiltValueField(wireName: r'settings_history')
  BuiltList<SettingsChange> get settingsHistory;

  @BuiltValueField(wireName: r'usage')
  DeviceUsageSummary get usage;

  DeviceDetail._();

  factory DeviceDetail([void updates(DeviceDetailBuilder b)]) = _$DeviceDetail;

  @BuiltValueHook(initializeBuilder: true)
  static void _defaults(DeviceDetailBuilder b) => b;

  @BuiltValueSerializer(custom: true)
  static Serializer<DeviceDetail> get serializer => _$DeviceDetailSerializer();
}

class _$DeviceDetailSerializer implements PrimitiveSerializer<DeviceDetail> {
  @override
  final Iterable<Type> types = const [DeviceDetail, _$DeviceDetail];

  @override
  final String wireName = r'DeviceDetail';

  Iterable<Object?> _serializeProperties(
    Serializers serializers,
    DeviceDetail object, {
    FullType specifiedType = FullType.unspecified,
  }) sync* {
    yield r'current_settings';
    yield object.currentSettings == null
        ? null
        : serializers.serialize(
            object.currentSettings,
            specifiedType: const FullType.nullable(
                BuiltMap, [FullType(String), FullType(String)]),
          );
    if (object.firmwareVersion != null) {
      yield r'firmware_version';
      yield serializers.serialize(
        object.firmwareVersion,
        specifiedType: const FullType.nullable(String),
      );
    }
    yield r'first_seen';
    yield serializers.serialize(
      object.firstSeen,
      specifiedType: const FullType(DateTime),
    );
    if (object.hardwareVersion != null) {
      yield r'hardware_version';
      yield serializers.serialize(
        object.hardwareVersion,
        specifiedType: const FullType.nullable(String),
      );
    }
    yield r'id';
    yield serializers.serialize(
      object.id,
      specifiedType: const FullType(int),
    );
    if (object.lastImport != null) {
      yield r'last_import';
      yield serializers.serialize(
        object.lastImport,
        specifiedType: const FullType.nullable(DateTime),
      );
    }
    yield r'manufacturer';
    yield serializers.serialize(
      object.manufacturer,
      specifiedType: const FullType(String),
    );
    yield r'model';
    yield serializers.serialize(
      object.model,
      specifiedType: const FullType(String),
    );
    if (object.productCode != null) {
      yield r'product_code';
      yield serializers.serialize(
        object.productCode,
        specifiedType: const FullType.nullable(String),
      );
    }
    yield r'serial_number';
    yield serializers.serialize(
      object.serialNumber,
      specifiedType: const FullType(String),
    );
    yield r'settings_history';
    yield serializers.serialize(
      object.settingsHistory,
      specifiedType: const FullType(BuiltList, [FullType(SettingsChange)]),
    );
    yield r'usage';
    yield serializers.serialize(
      object.usage,
      specifiedType: const FullType(DeviceUsageSummary),
    );
  }

  @override
  Object serialize(
    Serializers serializers,
    DeviceDetail object, {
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
    required DeviceDetailBuilder result,
    required List<Object?> unhandled,
  }) {
    for (var i = 0; i < serializedList.length; i += 2) {
      final key = serializedList[i] as String;
      final value = serializedList[i + 1];
      switch (key) {
        case r'current_settings':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(
                BuiltMap, [FullType(String), FullType(String)]),
          ) as BuiltMap<String, String>?;
          if (valueDes == null) continue;
          result.currentSettings.replace(valueDes);
          break;
        case r'firmware_version':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.firmwareVersion = valueDes;
          break;
        case r'first_seen':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(DateTime),
          ) as DateTime;
          result.firstSeen = valueDes;
          break;
        case r'hardware_version':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.hardwareVersion = valueDes;
          break;
        case r'id':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(int),
          ) as int;
          result.id = valueDes;
          break;
        case r'last_import':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(DateTime),
          ) as DateTime?;
          if (valueDes == null) continue;
          result.lastImport = valueDes;
          break;
        case r'manufacturer':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.manufacturer = valueDes;
          break;
        case r'model':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.model = valueDes;
          break;
        case r'product_code':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType.nullable(String),
          ) as String?;
          if (valueDes == null) continue;
          result.productCode = valueDes;
          break;
        case r'serial_number':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(String),
          ) as String;
          result.serialNumber = valueDes;
          break;
        case r'settings_history':
          final valueDes = serializers.deserialize(
            value,
            specifiedType:
                const FullType(BuiltList, [FullType(SettingsChange)]),
          ) as BuiltList<SettingsChange>;
          result.settingsHistory.replace(valueDes);
          break;
        case r'usage':
          final valueDes = serializers.deserialize(
            value,
            specifiedType: const FullType(DeviceUsageSummary),
          ) as DeviceUsageSummary;
          result.usage.replace(valueDes);
          break;
        default:
          unhandled.add(key);
          unhandled.add(value);
          break;
      }
    }
  }

  @override
  DeviceDetail deserialize(
    Serializers serializers,
    Object serialized, {
    FullType specifiedType = FullType.unspecified,
  }) {
    final result = DeviceDetailBuilder();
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
