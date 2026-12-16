// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'health_kit_quantity_sample.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const HealthKitQuantitySampleRecordTypeEnum
    _$healthKitQuantitySampleRecordTypeEnum_hKQuantityTypeIdentifierBodyMass =
    const HealthKitQuantitySampleRecordTypeEnum._(
        'hKQuantityTypeIdentifierBodyMass');
const HealthKitQuantitySampleRecordTypeEnum
    _$healthKitQuantitySampleRecordTypeEnum_hKQuantityTypeIdentifierHeight =
    const HealthKitQuantitySampleRecordTypeEnum._(
        'hKQuantityTypeIdentifierHeight');
const HealthKitQuantitySampleRecordTypeEnum
    _$healthKitQuantitySampleRecordTypeEnum_hKQuantityTypeIdentifierOxygenSaturation =
    const HealthKitQuantitySampleRecordTypeEnum._(
        'hKQuantityTypeIdentifierOxygenSaturation');
const HealthKitQuantitySampleRecordTypeEnum
    _$healthKitQuantitySampleRecordTypeEnum_hKQuantityTypeIdentifierRespiratoryRate =
    const HealthKitQuantitySampleRecordTypeEnum._(
        'hKQuantityTypeIdentifierRespiratoryRate');
const HealthKitQuantitySampleRecordTypeEnum
    _$healthKitQuantitySampleRecordTypeEnum_hKQuantityTypeIdentifierAppleSleepingBreathingDisturbances =
    const HealthKitQuantitySampleRecordTypeEnum._(
        'hKQuantityTypeIdentifierAppleSleepingBreathingDisturbances');

HealthKitQuantitySampleRecordTypeEnum
    _$healthKitQuantitySampleRecordTypeEnumValueOf(String name) {
  switch (name) {
    case 'hKQuantityTypeIdentifierBodyMass':
      return _$healthKitQuantitySampleRecordTypeEnum_hKQuantityTypeIdentifierBodyMass;
    case 'hKQuantityTypeIdentifierHeight':
      return _$healthKitQuantitySampleRecordTypeEnum_hKQuantityTypeIdentifierHeight;
    case 'hKQuantityTypeIdentifierOxygenSaturation':
      return _$healthKitQuantitySampleRecordTypeEnum_hKQuantityTypeIdentifierOxygenSaturation;
    case 'hKQuantityTypeIdentifierRespiratoryRate':
      return _$healthKitQuantitySampleRecordTypeEnum_hKQuantityTypeIdentifierRespiratoryRate;
    case 'hKQuantityTypeIdentifierAppleSleepingBreathingDisturbances':
      return _$healthKitQuantitySampleRecordTypeEnum_hKQuantityTypeIdentifierAppleSleepingBreathingDisturbances;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<HealthKitQuantitySampleRecordTypeEnum>
    _$healthKitQuantitySampleRecordTypeEnumValues = BuiltSet<
        HealthKitQuantitySampleRecordTypeEnum>(const <HealthKitQuantitySampleRecordTypeEnum>[
  _$healthKitQuantitySampleRecordTypeEnum_hKQuantityTypeIdentifierBodyMass,
  _$healthKitQuantitySampleRecordTypeEnum_hKQuantityTypeIdentifierHeight,
  _$healthKitQuantitySampleRecordTypeEnum_hKQuantityTypeIdentifierOxygenSaturation,
  _$healthKitQuantitySampleRecordTypeEnum_hKQuantityTypeIdentifierRespiratoryRate,
  _$healthKitQuantitySampleRecordTypeEnum_hKQuantityTypeIdentifierAppleSleepingBreathingDisturbances,
]);

Serializer<HealthKitQuantitySampleRecordTypeEnum>
    _$healthKitQuantitySampleRecordTypeEnumSerializer =
    _$HealthKitQuantitySampleRecordTypeEnumSerializer();

class _$HealthKitQuantitySampleRecordTypeEnumSerializer
    implements PrimitiveSerializer<HealthKitQuantitySampleRecordTypeEnum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'hKQuantityTypeIdentifierBodyMass': 'HKQuantityTypeIdentifierBodyMass',
    'hKQuantityTypeIdentifierHeight': 'HKQuantityTypeIdentifierHeight',
    'hKQuantityTypeIdentifierOxygenSaturation':
        'HKQuantityTypeIdentifierOxygenSaturation',
    'hKQuantityTypeIdentifierRespiratoryRate':
        'HKQuantityTypeIdentifierRespiratoryRate',
    'hKQuantityTypeIdentifierAppleSleepingBreathingDisturbances':
        'HKQuantityTypeIdentifierAppleSleepingBreathingDisturbances',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'HKQuantityTypeIdentifierBodyMass': 'hKQuantityTypeIdentifierBodyMass',
    'HKQuantityTypeIdentifierHeight': 'hKQuantityTypeIdentifierHeight',
    'HKQuantityTypeIdentifierOxygenSaturation':
        'hKQuantityTypeIdentifierOxygenSaturation',
    'HKQuantityTypeIdentifierRespiratoryRate':
        'hKQuantityTypeIdentifierRespiratoryRate',
    'HKQuantityTypeIdentifierAppleSleepingBreathingDisturbances':
        'hKQuantityTypeIdentifierAppleSleepingBreathingDisturbances',
  };

  @override
  final Iterable<Type> types = const <Type>[
    HealthKitQuantitySampleRecordTypeEnum
  ];
  @override
  final String wireName = 'HealthKitQuantitySampleRecordTypeEnum';

  @override
  Object serialize(
          Serializers serializers, HealthKitQuantitySampleRecordTypeEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  HealthKitQuantitySampleRecordTypeEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      HealthKitQuantitySampleRecordTypeEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$HealthKitQuantitySample extends HealthKitQuantitySample {
  @override
  final String? deviceInfo;
  @override
  final String endTime;
  @override
  final HealthKitQuantitySampleRecordTypeEnum recordType;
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
  final num valueNum;

  factory _$HealthKitQuantitySample(
          [void Function(HealthKitQuantitySampleBuilder)? updates]) =>
      (HealthKitQuantitySampleBuilder()..update(updates))._build();

  _$HealthKitQuantitySample._(
      {this.deviceInfo,
      required this.endTime,
      required this.recordType,
      required this.sourceName,
      this.sourceVersion,
      required this.startTime,
      required this.utcOffsetSeconds,
      required this.uuid,
      required this.valueNum})
      : super._();
  @override
  HealthKitQuantitySample rebuild(
          void Function(HealthKitQuantitySampleBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  HealthKitQuantitySampleBuilder toBuilder() =>
      HealthKitQuantitySampleBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is HealthKitQuantitySample &&
        deviceInfo == other.deviceInfo &&
        endTime == other.endTime &&
        recordType == other.recordType &&
        sourceName == other.sourceName &&
        sourceVersion == other.sourceVersion &&
        startTime == other.startTime &&
        utcOffsetSeconds == other.utcOffsetSeconds &&
        uuid == other.uuid &&
        valueNum == other.valueNum;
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
    _$hash = $jc(_$hash, valueNum.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'HealthKitQuantitySample')
          ..add('deviceInfo', deviceInfo)
          ..add('endTime', endTime)
          ..add('recordType', recordType)
          ..add('sourceName', sourceName)
          ..add('sourceVersion', sourceVersion)
          ..add('startTime', startTime)
          ..add('utcOffsetSeconds', utcOffsetSeconds)
          ..add('uuid', uuid)
          ..add('valueNum', valueNum))
        .toString();
  }
}

class HealthKitQuantitySampleBuilder
    implements
        Builder<HealthKitQuantitySample, HealthKitQuantitySampleBuilder> {
  _$HealthKitQuantitySample? _$v;

  String? _deviceInfo;
  String? get deviceInfo => _$this._deviceInfo;
  set deviceInfo(String? deviceInfo) => _$this._deviceInfo = deviceInfo;

  String? _endTime;
  String? get endTime => _$this._endTime;
  set endTime(String? endTime) => _$this._endTime = endTime;

  HealthKitQuantitySampleRecordTypeEnum? _recordType;
  HealthKitQuantitySampleRecordTypeEnum? get recordType => _$this._recordType;
  set recordType(HealthKitQuantitySampleRecordTypeEnum? recordType) =>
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

  num? _valueNum;
  num? get valueNum => _$this._valueNum;
  set valueNum(num? valueNum) => _$this._valueNum = valueNum;

  HealthKitQuantitySampleBuilder() {
    HealthKitQuantitySample._defaults(this);
  }

  HealthKitQuantitySampleBuilder get _$this {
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
      _valueNum = $v.valueNum;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(HealthKitQuantitySample other) {
    _$v = other as _$HealthKitQuantitySample;
  }

  @override
  void update(void Function(HealthKitQuantitySampleBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  HealthKitQuantitySample build() => _build();

  _$HealthKitQuantitySample _build() {
    final _$result = _$v ??
        _$HealthKitQuantitySample._(
          deviceInfo: deviceInfo,
          endTime: BuiltValueNullFieldError.checkNotNull(
              endTime, r'HealthKitQuantitySample', 'endTime'),
          recordType: BuiltValueNullFieldError.checkNotNull(
              recordType, r'HealthKitQuantitySample', 'recordType'),
          sourceName: BuiltValueNullFieldError.checkNotNull(
              sourceName, r'HealthKitQuantitySample', 'sourceName'),
          sourceVersion: sourceVersion,
          startTime: BuiltValueNullFieldError.checkNotNull(
              startTime, r'HealthKitQuantitySample', 'startTime'),
          utcOffsetSeconds: BuiltValueNullFieldError.checkNotNull(
              utcOffsetSeconds, r'HealthKitQuantitySample', 'utcOffsetSeconds'),
          uuid: BuiltValueNullFieldError.checkNotNull(
              uuid, r'HealthKitQuantitySample', 'uuid'),
          valueNum: BuiltValueNullFieldError.checkNotNull(
              valueNum, r'HealthKitQuantitySample', 'valueNum'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
