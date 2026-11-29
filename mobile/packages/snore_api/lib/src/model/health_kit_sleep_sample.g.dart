// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'health_kit_sleep_sample.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const HealthKitSleepSampleRecordTypeEnum
    _$healthKitSleepSampleRecordTypeEnum_hKCategoryTypeIdentifierSleepAnalysis =
    const HealthKitSleepSampleRecordTypeEnum._(
        'hKCategoryTypeIdentifierSleepAnalysis');

HealthKitSleepSampleRecordTypeEnum _$healthKitSleepSampleRecordTypeEnumValueOf(
    String name) {
  switch (name) {
    case 'hKCategoryTypeIdentifierSleepAnalysis':
      return _$healthKitSleepSampleRecordTypeEnum_hKCategoryTypeIdentifierSleepAnalysis;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<HealthKitSleepSampleRecordTypeEnum>
    _$healthKitSleepSampleRecordTypeEnumValues = BuiltSet<
        HealthKitSleepSampleRecordTypeEnum>(const <HealthKitSleepSampleRecordTypeEnum>[
  _$healthKitSleepSampleRecordTypeEnum_hKCategoryTypeIdentifierSleepAnalysis,
]);

const HealthKitSleepSampleValueTextEnum
    _$healthKitSleepSampleValueTextEnum_inBed =
    const HealthKitSleepSampleValueTextEnum._('inBed');
const HealthKitSleepSampleValueTextEnum
    _$healthKitSleepSampleValueTextEnum_asleepUnspecified =
    const HealthKitSleepSampleValueTextEnum._('asleepUnspecified');
const HealthKitSleepSampleValueTextEnum
    _$healthKitSleepSampleValueTextEnum_awake =
    const HealthKitSleepSampleValueTextEnum._('awake');
const HealthKitSleepSampleValueTextEnum
    _$healthKitSleepSampleValueTextEnum_asleepCore =
    const HealthKitSleepSampleValueTextEnum._('asleepCore');
const HealthKitSleepSampleValueTextEnum
    _$healthKitSleepSampleValueTextEnum_asleepDeep =
    const HealthKitSleepSampleValueTextEnum._('asleepDeep');
const HealthKitSleepSampleValueTextEnum
    _$healthKitSleepSampleValueTextEnum_asleepREM =
    const HealthKitSleepSampleValueTextEnum._('asleepREM');

HealthKitSleepSampleValueTextEnum _$healthKitSleepSampleValueTextEnumValueOf(
    String name) {
  switch (name) {
    case 'inBed':
      return _$healthKitSleepSampleValueTextEnum_inBed;
    case 'asleepUnspecified':
      return _$healthKitSleepSampleValueTextEnum_asleepUnspecified;
    case 'awake':
      return _$healthKitSleepSampleValueTextEnum_awake;
    case 'asleepCore':
      return _$healthKitSleepSampleValueTextEnum_asleepCore;
    case 'asleepDeep':
      return _$healthKitSleepSampleValueTextEnum_asleepDeep;
    case 'asleepREM':
      return _$healthKitSleepSampleValueTextEnum_asleepREM;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<HealthKitSleepSampleValueTextEnum>
    _$healthKitSleepSampleValueTextEnumValues = BuiltSet<
        HealthKitSleepSampleValueTextEnum>(const <HealthKitSleepSampleValueTextEnum>[
  _$healthKitSleepSampleValueTextEnum_inBed,
  _$healthKitSleepSampleValueTextEnum_asleepUnspecified,
  _$healthKitSleepSampleValueTextEnum_awake,
  _$healthKitSleepSampleValueTextEnum_asleepCore,
  _$healthKitSleepSampleValueTextEnum_asleepDeep,
  _$healthKitSleepSampleValueTextEnum_asleepREM,
]);

Serializer<HealthKitSleepSampleRecordTypeEnum>
    _$healthKitSleepSampleRecordTypeEnumSerializer =
    _$HealthKitSleepSampleRecordTypeEnumSerializer();
Serializer<HealthKitSleepSampleValueTextEnum>
    _$healthKitSleepSampleValueTextEnumSerializer =
    _$HealthKitSleepSampleValueTextEnumSerializer();

class _$HealthKitSleepSampleRecordTypeEnumSerializer
    implements PrimitiveSerializer<HealthKitSleepSampleRecordTypeEnum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'hKCategoryTypeIdentifierSleepAnalysis':
        'HKCategoryTypeIdentifierSleepAnalysis',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'HKCategoryTypeIdentifierSleepAnalysis':
        'hKCategoryTypeIdentifierSleepAnalysis',
  };

  @override
  final Iterable<Type> types = const <Type>[HealthKitSleepSampleRecordTypeEnum];
  @override
  final String wireName = 'HealthKitSleepSampleRecordTypeEnum';

  @override
  Object serialize(
          Serializers serializers, HealthKitSleepSampleRecordTypeEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  HealthKitSleepSampleRecordTypeEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      HealthKitSleepSampleRecordTypeEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$HealthKitSleepSampleValueTextEnumSerializer
    implements PrimitiveSerializer<HealthKitSleepSampleValueTextEnum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'inBed': 'InBed',
    'asleepUnspecified': 'AsleepUnspecified',
    'awake': 'Awake',
    'asleepCore': 'AsleepCore',
    'asleepDeep': 'AsleepDeep',
    'asleepREM': 'AsleepREM',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'InBed': 'inBed',
    'AsleepUnspecified': 'asleepUnspecified',
    'Awake': 'awake',
    'AsleepCore': 'asleepCore',
    'AsleepDeep': 'asleepDeep',
    'AsleepREM': 'asleepREM',
  };

  @override
  final Iterable<Type> types = const <Type>[HealthKitSleepSampleValueTextEnum];
  @override
  final String wireName = 'HealthKitSleepSampleValueTextEnum';

  @override
  Object serialize(
          Serializers serializers, HealthKitSleepSampleValueTextEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  HealthKitSleepSampleValueTextEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      HealthKitSleepSampleValueTextEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$HealthKitSleepSample extends HealthKitSleepSample {
  @override
  final String? deviceInfo;
  @override
  final String endTime;
  @override
  final HealthKitSleepSampleRecordTypeEnum recordType;
  @override
  final String sourceName;
  @override
  final String? sourceVersion;
  @override
  final String startTime;
  @override
  final int utcOffsetSeconds;
  @override
  final String uuid;
  @override
  final HealthKitSleepSampleValueTextEnum valueText;

  factory _$HealthKitSleepSample(
          [void Function(HealthKitSleepSampleBuilder)? updates]) =>
      (HealthKitSleepSampleBuilder()..update(updates))._build();

  _$HealthKitSleepSample._(
      {this.deviceInfo,
      required this.endTime,
      required this.recordType,
      required this.sourceName,
      this.sourceVersion,
      required this.startTime,
      required this.utcOffsetSeconds,
      required this.uuid,
      required this.valueText})
      : super._();
  @override
  HealthKitSleepSample rebuild(
          void Function(HealthKitSleepSampleBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  HealthKitSleepSampleBuilder toBuilder() =>
      HealthKitSleepSampleBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is HealthKitSleepSample &&
        deviceInfo == other.deviceInfo &&
        endTime == other.endTime &&
        recordType == other.recordType &&
        sourceName == other.sourceName &&
        sourceVersion == other.sourceVersion &&
        startTime == other.startTime &&
        utcOffsetSeconds == other.utcOffsetSeconds &&
        uuid == other.uuid &&
        valueText == other.valueText;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, deviceInfo.hashCode);
    _$hash = $jc(_$hash, endTime.hashCode);
    _$hash = $jc(_$hash, recordType.hashCode);
    _$hash = $jc(_$hash, sourceName.hashCode);
    _$hash = $jc(_$hash, sourceVersion.hashCode);
    _$hash = $jc(_$hash, startTime.hashCode);
    _$hash = $jc(_$hash, utcOffsetSeconds.hashCode);
    _$hash = $jc(_$hash, uuid.hashCode);
    _$hash = $jc(_$hash, valueText.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'HealthKitSleepSample')
          ..add('deviceInfo', deviceInfo)
          ..add('endTime', endTime)
          ..add('recordType', recordType)
          ..add('sourceName', sourceName)
          ..add('sourceVersion', sourceVersion)
          ..add('startTime', startTime)
          ..add('utcOffsetSeconds', utcOffsetSeconds)
          ..add('uuid', uuid)
          ..add('valueText', valueText))
        .toString();
  }
}

class HealthKitSleepSampleBuilder
    implements Builder<HealthKitSleepSample, HealthKitSleepSampleBuilder> {
  _$HealthKitSleepSample? _$v;

  String? _deviceInfo;
  String? get deviceInfo => _$this._deviceInfo;
  set deviceInfo(String? deviceInfo) => _$this._deviceInfo = deviceInfo;

  String? _endTime;
  String? get endTime => _$this._endTime;
  set endTime(String? endTime) => _$this._endTime = endTime;

  HealthKitSleepSampleRecordTypeEnum? _recordType;
  HealthKitSleepSampleRecordTypeEnum? get recordType => _$this._recordType;
  set recordType(HealthKitSleepSampleRecordTypeEnum? recordType) =>
      _$this._recordType = recordType;

  String? _sourceName;
  String? get sourceName => _$this._sourceName;
  set sourceName(String? sourceName) => _$this._sourceName = sourceName;

  String? _sourceVersion;
  String? get sourceVersion => _$this._sourceVersion;
  set sourceVersion(String? sourceVersion) =>
      _$this._sourceVersion = sourceVersion;

  String? _startTime;
  String? get startTime => _$this._startTime;
  set startTime(String? startTime) => _$this._startTime = startTime;

  int? _utcOffsetSeconds;
  int? get utcOffsetSeconds => _$this._utcOffsetSeconds;
  set utcOffsetSeconds(int? utcOffsetSeconds) =>
      _$this._utcOffsetSeconds = utcOffsetSeconds;

  String? _uuid;
  String? get uuid => _$this._uuid;
  set uuid(String? uuid) => _$this._uuid = uuid;

  HealthKitSleepSampleValueTextEnum? _valueText;
  HealthKitSleepSampleValueTextEnum? get valueText => _$this._valueText;
  set valueText(HealthKitSleepSampleValueTextEnum? valueText) =>
      _$this._valueText = valueText;

  HealthKitSleepSampleBuilder() {
    HealthKitSleepSample._defaults(this);
  }

  HealthKitSleepSampleBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _deviceInfo = $v.deviceInfo;
      _endTime = $v.endTime;
      _recordType = $v.recordType;
      _sourceName = $v.sourceName;
      _sourceVersion = $v.sourceVersion;
      _startTime = $v.startTime;
      _utcOffsetSeconds = $v.utcOffsetSeconds;
      _uuid = $v.uuid;
      _valueText = $v.valueText;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(HealthKitSleepSample other) {
    _$v = other as _$HealthKitSleepSample;
  }

  @override
  void update(void Function(HealthKitSleepSampleBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  HealthKitSleepSample build() => _build();

  _$HealthKitSleepSample _build() {
    final _$result = _$v ??
        _$HealthKitSleepSample._(
          deviceInfo: deviceInfo,
          endTime: BuiltValueNullFieldError.checkNotNull(
              endTime, r'HealthKitSleepSample', 'endTime'),
          recordType: BuiltValueNullFieldError.checkNotNull(
              recordType, r'HealthKitSleepSample', 'recordType'),
          sourceName: BuiltValueNullFieldError.checkNotNull(
              sourceName, r'HealthKitSleepSample', 'sourceName'),
          sourceVersion: sourceVersion,
          startTime: BuiltValueNullFieldError.checkNotNull(
              startTime, r'HealthKitSleepSample', 'startTime'),
          utcOffsetSeconds: BuiltValueNullFieldError.checkNotNull(
              utcOffsetSeconds, r'HealthKitSleepSample', 'utcOffsetSeconds'),
          uuid: BuiltValueNullFieldError.checkNotNull(
              uuid, r'HealthKitSleepSample', 'uuid'),
          valueText: BuiltValueNullFieldError.checkNotNull(
              valueText, r'HealthKitSleepSample', 'valueText'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
