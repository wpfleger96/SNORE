// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'journal_weight.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const JournalWeightSource_Enum _$journalWeightSourceEnum_manual =
    const JournalWeightSource_Enum._('manual');
const JournalWeightSource_Enum _$journalWeightSourceEnum_appleHealth =
    const JournalWeightSource_Enum._('appleHealth');

JournalWeightSource_Enum _$journalWeightSourceEnumValueOf(String name) {
  switch (name) {
    case 'manual':
      return _$journalWeightSourceEnum_manual;
    case 'appleHealth':
      return _$journalWeightSourceEnum_appleHealth;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<JournalWeightSource_Enum> _$journalWeightSourceEnumValues =
    BuiltSet<JournalWeightSource_Enum>(const <JournalWeightSource_Enum>[
  _$journalWeightSourceEnum_manual,
  _$journalWeightSourceEnum_appleHealth,
]);

Serializer<JournalWeightSource_Enum> _$journalWeightSourceEnumSerializer =
    _$JournalWeightSource_EnumSerializer();

class _$JournalWeightSource_EnumSerializer
    implements PrimitiveSerializer<JournalWeightSource_Enum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'manual': 'manual',
    'appleHealth': 'apple_health',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'manual': 'manual',
    'apple_health': 'appleHealth',
  };

  @override
  final Iterable<Type> types = const <Type>[JournalWeightSource_Enum];
  @override
  final String wireName = 'JournalWeightSource_Enum';

  @override
  Object serialize(Serializers serializers, JournalWeightSource_Enum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  JournalWeightSource_Enum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      JournalWeightSource_Enum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$JournalWeight extends JournalWeight {
  @override
  final num kg;
  @override
  final Date nightDate;
  @override
  final JournalWeightSource_Enum source_;

  factory _$JournalWeight([void Function(JournalWeightBuilder)? updates]) =>
      (JournalWeightBuilder()..update(updates))._build();

  _$JournalWeight._(
      {required this.kg, required this.nightDate, required this.source_})
      : super._();
  @override
  JournalWeight rebuild(void Function(JournalWeightBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  JournalWeightBuilder toBuilder() => JournalWeightBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is JournalWeight &&
        kg == other.kg &&
        nightDate == other.nightDate &&
        source_ == other.source_;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, kg.hashCode);
    _$hash = $jc(_$hash, nightDate.hashCode);
    _$hash = $jc(_$hash, source_.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'JournalWeight')
          ..add('kg', kg)
          ..add('nightDate', nightDate)
          ..add('source_', source_))
        .toString();
  }
}

class JournalWeightBuilder
    implements Builder<JournalWeight, JournalWeightBuilder> {
  _$JournalWeight? _$v;

  num? _kg;
  num? get kg => _$this._kg;
  set kg(num? kg) => _$this._kg = kg;

  Date? _nightDate;
  Date? get nightDate => _$this._nightDate;
  set nightDate(Date? nightDate) => _$this._nightDate = nightDate;

  JournalWeightSource_Enum? _source_;
  JournalWeightSource_Enum? get source_ => _$this._source_;
  set source_(JournalWeightSource_Enum? source_) => _$this._source_ = source_;

  JournalWeightBuilder() {
    JournalWeight._defaults(this);
  }

  JournalWeightBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _kg = $v.kg;
      _nightDate = $v.nightDate;
      _source_ = $v.source_;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(JournalWeight other) {
    _$v = other as _$JournalWeight;
  }

  @override
  void update(void Function(JournalWeightBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  JournalWeight build() => _build();

  _$JournalWeight _build() {
    final _$result = _$v ??
        _$JournalWeight._(
          kg: BuiltValueNullFieldError.checkNotNull(kg, r'JournalWeight', 'kg'),
          nightDate: BuiltValueNullFieldError.checkNotNull(
              nightDate, r'JournalWeight', 'nightDate'),
          source_: BuiltValueNullFieldError.checkNotNull(
              source_, r'JournalWeight', 'source_'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
