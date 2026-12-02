// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'experimental_stats.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const ExperimentalStatsAhiTrendDirectionEnum
    _$experimentalStatsAhiTrendDirectionEnum_improving =
    const ExperimentalStatsAhiTrendDirectionEnum._('improving');
const ExperimentalStatsAhiTrendDirectionEnum
    _$experimentalStatsAhiTrendDirectionEnum_worsening =
    const ExperimentalStatsAhiTrendDirectionEnum._('worsening');
const ExperimentalStatsAhiTrendDirectionEnum
    _$experimentalStatsAhiTrendDirectionEnum_stable =
    const ExperimentalStatsAhiTrendDirectionEnum._('stable');

ExperimentalStatsAhiTrendDirectionEnum
    _$experimentalStatsAhiTrendDirectionEnumValueOf(String name) {
  switch (name) {
    case 'improving':
      return _$experimentalStatsAhiTrendDirectionEnum_improving;
    case 'worsening':
      return _$experimentalStatsAhiTrendDirectionEnum_worsening;
    case 'stable':
      return _$experimentalStatsAhiTrendDirectionEnum_stable;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<ExperimentalStatsAhiTrendDirectionEnum>
    _$experimentalStatsAhiTrendDirectionEnumValues = BuiltSet<
        ExperimentalStatsAhiTrendDirectionEnum>(const <ExperimentalStatsAhiTrendDirectionEnum>[
  _$experimentalStatsAhiTrendDirectionEnum_improving,
  _$experimentalStatsAhiTrendDirectionEnum_worsening,
  _$experimentalStatsAhiTrendDirectionEnum_stable,
]);

const ExperimentalStatsEffectivenessEnum
    _$experimentalStatsEffectivenessEnum_excellent =
    const ExperimentalStatsEffectivenessEnum._('excellent');
const ExperimentalStatsEffectivenessEnum
    _$experimentalStatsEffectivenessEnum_good =
    const ExperimentalStatsEffectivenessEnum._('good');
const ExperimentalStatsEffectivenessEnum
    _$experimentalStatsEffectivenessEnum_fair =
    const ExperimentalStatsEffectivenessEnum._('fair');
const ExperimentalStatsEffectivenessEnum
    _$experimentalStatsEffectivenessEnum_poor =
    const ExperimentalStatsEffectivenessEnum._('poor');
const ExperimentalStatsEffectivenessEnum
    _$experimentalStatsEffectivenessEnum_unknown =
    const ExperimentalStatsEffectivenessEnum._('unknown');

ExperimentalStatsEffectivenessEnum _$experimentalStatsEffectivenessEnumValueOf(
    String name) {
  switch (name) {
    case 'excellent':
      return _$experimentalStatsEffectivenessEnum_excellent;
    case 'good':
      return _$experimentalStatsEffectivenessEnum_good;
    case 'fair':
      return _$experimentalStatsEffectivenessEnum_fair;
    case 'poor':
      return _$experimentalStatsEffectivenessEnum_poor;
    case 'unknown':
      return _$experimentalStatsEffectivenessEnum_unknown;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<ExperimentalStatsEffectivenessEnum>
    _$experimentalStatsEffectivenessEnumValues = BuiltSet<
        ExperimentalStatsEffectivenessEnum>(const <ExperimentalStatsEffectivenessEnum>[
  _$experimentalStatsEffectivenessEnum_excellent,
  _$experimentalStatsEffectivenessEnum_good,
  _$experimentalStatsEffectivenessEnum_fair,
  _$experimentalStatsEffectivenessEnum_poor,
  _$experimentalStatsEffectivenessEnum_unknown,
]);

Serializer<ExperimentalStatsAhiTrendDirectionEnum>
    _$experimentalStatsAhiTrendDirectionEnumSerializer =
    _$ExperimentalStatsAhiTrendDirectionEnumSerializer();
Serializer<ExperimentalStatsEffectivenessEnum>
    _$experimentalStatsEffectivenessEnumSerializer =
    _$ExperimentalStatsEffectivenessEnumSerializer();

class _$ExperimentalStatsAhiTrendDirectionEnumSerializer
    implements PrimitiveSerializer<ExperimentalStatsAhiTrendDirectionEnum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'improving': 'improving',
    'worsening': 'worsening',
    'stable': 'stable',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'improving': 'improving',
    'worsening': 'worsening',
    'stable': 'stable',
  };

  @override
  final Iterable<Type> types = const <Type>[
    ExperimentalStatsAhiTrendDirectionEnum
  ];
  @override
  final String wireName = 'ExperimentalStatsAhiTrendDirectionEnum';

  @override
  Object serialize(Serializers serializers,
          ExperimentalStatsAhiTrendDirectionEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  ExperimentalStatsAhiTrendDirectionEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      ExperimentalStatsAhiTrendDirectionEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$ExperimentalStatsEffectivenessEnumSerializer
    implements PrimitiveSerializer<ExperimentalStatsEffectivenessEnum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'excellent': 'excellent',
    'good': 'good',
    'fair': 'fair',
    'poor': 'poor',
    'unknown': 'unknown',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'excellent': 'excellent',
    'good': 'good',
    'fair': 'fair',
    'poor': 'poor',
    'unknown': 'unknown',
  };

  @override
  final Iterable<Type> types = const <Type>[ExperimentalStatsEffectivenessEnum];
  @override
  final String wireName = 'ExperimentalStatsEffectivenessEnum';

  @override
  Object serialize(
          Serializers serializers, ExperimentalStatsEffectivenessEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  ExperimentalStatsEffectivenessEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      ExperimentalStatsEffectivenessEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$ExperimentalStats extends ExperimentalStats {
  @override
  final ExperimentalStatsAhiTrendDirectionEnum? ahiTrendDirection;
  @override
  final ExperimentalStatsEffectivenessEnum effectiveness;

  factory _$ExperimentalStats(
          [void Function(ExperimentalStatsBuilder)? updates]) =>
      (ExperimentalStatsBuilder()..update(updates))._build();

  _$ExperimentalStats._({this.ahiTrendDirection, required this.effectiveness})
      : super._();
  @override
  ExperimentalStats rebuild(void Function(ExperimentalStatsBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  ExperimentalStatsBuilder toBuilder() =>
      ExperimentalStatsBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is ExperimentalStats &&
        ahiTrendDirection == other.ahiTrendDirection &&
        effectiveness == other.effectiveness;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, ahiTrendDirection.hashCode);
    _$hash = $jc(_$hash, effectiveness.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'ExperimentalStats')
          ..add('ahiTrendDirection', ahiTrendDirection)
          ..add('effectiveness', effectiveness))
        .toString();
  }
}

class ExperimentalStatsBuilder
    implements Builder<ExperimentalStats, ExperimentalStatsBuilder> {
  _$ExperimentalStats? _$v;

  ExperimentalStatsAhiTrendDirectionEnum? _ahiTrendDirection;
  ExperimentalStatsAhiTrendDirectionEnum? get ahiTrendDirection =>
      _$this._ahiTrendDirection;
  set ahiTrendDirection(
          ExperimentalStatsAhiTrendDirectionEnum? ahiTrendDirection) =>
      _$this._ahiTrendDirection = ahiTrendDirection;

  ExperimentalStatsEffectivenessEnum? _effectiveness;
  ExperimentalStatsEffectivenessEnum? get effectiveness =>
      _$this._effectiveness;
  set effectiveness(ExperimentalStatsEffectivenessEnum? effectiveness) =>
      _$this._effectiveness = effectiveness;

  ExperimentalStatsBuilder() {
    ExperimentalStats._defaults(this);
  }

  ExperimentalStatsBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _ahiTrendDirection = $v.ahiTrendDirection;
      _effectiveness = $v.effectiveness;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(ExperimentalStats other) {
    _$v = other as _$ExperimentalStats;
  }

  @override
  void update(void Function(ExperimentalStatsBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  ExperimentalStats build() => _build();

  _$ExperimentalStats _build() {
    final _$result = _$v ??
        _$ExperimentalStats._(
          ahiTrendDirection: ahiTrendDirection,
          effectiveness: BuiltValueNullFieldError.checkNotNull(
              effectiveness, r'ExperimentalStats', 'effectiveness'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
