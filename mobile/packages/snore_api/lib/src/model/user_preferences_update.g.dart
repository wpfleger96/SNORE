// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'user_preferences_update.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const UserPreferencesUpdateDateFormatEnum
    _$userPreferencesUpdateDateFormatEnum_iso =
    const UserPreferencesUpdateDateFormatEnum._('iso');
const UserPreferencesUpdateDateFormatEnum
    _$userPreferencesUpdateDateFormatEnum_locale =
    const UserPreferencesUpdateDateFormatEnum._('locale');
const UserPreferencesUpdateDateFormatEnum
    _$userPreferencesUpdateDateFormatEnum_short =
    const UserPreferencesUpdateDateFormatEnum._('short');

UserPreferencesUpdateDateFormatEnum
    _$userPreferencesUpdateDateFormatEnumValueOf(String name) {
  switch (name) {
    case 'iso':
      return _$userPreferencesUpdateDateFormatEnum_iso;
    case 'locale':
      return _$userPreferencesUpdateDateFormatEnum_locale;
    case 'short':
      return _$userPreferencesUpdateDateFormatEnum_short;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<UserPreferencesUpdateDateFormatEnum>
    _$userPreferencesUpdateDateFormatEnumValues = BuiltSet<
        UserPreferencesUpdateDateFormatEnum>(const <UserPreferencesUpdateDateFormatEnum>[
  _$userPreferencesUpdateDateFormatEnum_iso,
  _$userPreferencesUpdateDateFormatEnum_locale,
  _$userPreferencesUpdateDateFormatEnum_short,
]);

const UserPreferencesUpdateHeightUnitEnum
    _$userPreferencesUpdateHeightUnitEnum_cm =
    const UserPreferencesUpdateHeightUnitEnum._('cm');
const UserPreferencesUpdateHeightUnitEnum
    _$userPreferencesUpdateHeightUnitEnum_in_ =
    const UserPreferencesUpdateHeightUnitEnum._('in_');

UserPreferencesUpdateHeightUnitEnum
    _$userPreferencesUpdateHeightUnitEnumValueOf(String name) {
  switch (name) {
    case 'cm':
      return _$userPreferencesUpdateHeightUnitEnum_cm;
    case 'in_':
      return _$userPreferencesUpdateHeightUnitEnum_in_;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<UserPreferencesUpdateHeightUnitEnum>
    _$userPreferencesUpdateHeightUnitEnumValues = BuiltSet<
        UserPreferencesUpdateHeightUnitEnum>(const <UserPreferencesUpdateHeightUnitEnum>[
  _$userPreferencesUpdateHeightUnitEnum_cm,
  _$userPreferencesUpdateHeightUnitEnum_in_,
]);

const UserPreferencesUpdateLandingPageEnum
    _$userPreferencesUpdateLandingPageEnum_dashboard =
    const UserPreferencesUpdateLandingPageEnum._('dashboard');
const UserPreferencesUpdateLandingPageEnum
    _$userPreferencesUpdateLandingPageEnum_sessions =
    const UserPreferencesUpdateLandingPageEnum._('sessions');
const UserPreferencesUpdateLandingPageEnum
    _$userPreferencesUpdateLandingPageEnum_stats =
    const UserPreferencesUpdateLandingPageEnum._('stats');

UserPreferencesUpdateLandingPageEnum
    _$userPreferencesUpdateLandingPageEnumValueOf(String name) {
  switch (name) {
    case 'dashboard':
      return _$userPreferencesUpdateLandingPageEnum_dashboard;
    case 'sessions':
      return _$userPreferencesUpdateLandingPageEnum_sessions;
    case 'stats':
      return _$userPreferencesUpdateLandingPageEnum_stats;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<UserPreferencesUpdateLandingPageEnum>
    _$userPreferencesUpdateLandingPageEnumValues = BuiltSet<
        UserPreferencesUpdateLandingPageEnum>(const <UserPreferencesUpdateLandingPageEnum>[
  _$userPreferencesUpdateLandingPageEnum_dashboard,
  _$userPreferencesUpdateLandingPageEnum_sessions,
  _$userPreferencesUpdateLandingPageEnum_stats,
]);

const UserPreferencesUpdateWeightUnitEnum
    _$userPreferencesUpdateWeightUnitEnum_kg =
    const UserPreferencesUpdateWeightUnitEnum._('kg');
const UserPreferencesUpdateWeightUnitEnum
    _$userPreferencesUpdateWeightUnitEnum_lb =
    const UserPreferencesUpdateWeightUnitEnum._('lb');

UserPreferencesUpdateWeightUnitEnum
    _$userPreferencesUpdateWeightUnitEnumValueOf(String name) {
  switch (name) {
    case 'kg':
      return _$userPreferencesUpdateWeightUnitEnum_kg;
    case 'lb':
      return _$userPreferencesUpdateWeightUnitEnum_lb;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<UserPreferencesUpdateWeightUnitEnum>
    _$userPreferencesUpdateWeightUnitEnumValues = BuiltSet<
        UserPreferencesUpdateWeightUnitEnum>(const <UserPreferencesUpdateWeightUnitEnum>[
  _$userPreferencesUpdateWeightUnitEnum_kg,
  _$userPreferencesUpdateWeightUnitEnum_lb,
]);

Serializer<UserPreferencesUpdateDateFormatEnum>
    _$userPreferencesUpdateDateFormatEnumSerializer =
    _$UserPreferencesUpdateDateFormatEnumSerializer();
Serializer<UserPreferencesUpdateHeightUnitEnum>
    _$userPreferencesUpdateHeightUnitEnumSerializer =
    _$UserPreferencesUpdateHeightUnitEnumSerializer();
Serializer<UserPreferencesUpdateLandingPageEnum>
    _$userPreferencesUpdateLandingPageEnumSerializer =
    _$UserPreferencesUpdateLandingPageEnumSerializer();
Serializer<UserPreferencesUpdateWeightUnitEnum>
    _$userPreferencesUpdateWeightUnitEnumSerializer =
    _$UserPreferencesUpdateWeightUnitEnumSerializer();

class _$UserPreferencesUpdateDateFormatEnumSerializer
    implements PrimitiveSerializer<UserPreferencesUpdateDateFormatEnum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'iso': 'iso',
    'locale': 'locale',
    'short': 'short',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'iso': 'iso',
    'locale': 'locale',
    'short': 'short',
  };

  @override
  final Iterable<Type> types = const <Type>[
    UserPreferencesUpdateDateFormatEnum
  ];
  @override
  final String wireName = 'UserPreferencesUpdateDateFormatEnum';

  @override
  Object serialize(
          Serializers serializers, UserPreferencesUpdateDateFormatEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  UserPreferencesUpdateDateFormatEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      UserPreferencesUpdateDateFormatEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$UserPreferencesUpdateHeightUnitEnumSerializer
    implements PrimitiveSerializer<UserPreferencesUpdateHeightUnitEnum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'cm': 'cm',
    'in_': 'in',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'cm': 'cm',
    'in': 'in_',
  };

  @override
  final Iterable<Type> types = const <Type>[
    UserPreferencesUpdateHeightUnitEnum
  ];
  @override
  final String wireName = 'UserPreferencesUpdateHeightUnitEnum';

  @override
  Object serialize(
          Serializers serializers, UserPreferencesUpdateHeightUnitEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  UserPreferencesUpdateHeightUnitEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      UserPreferencesUpdateHeightUnitEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$UserPreferencesUpdateLandingPageEnumSerializer
    implements PrimitiveSerializer<UserPreferencesUpdateLandingPageEnum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'dashboard': 'dashboard',
    'sessions': 'sessions',
    'stats': 'stats',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'dashboard': 'dashboard',
    'sessions': 'sessions',
    'stats': 'stats',
  };

  @override
  final Iterable<Type> types = const <Type>[
    UserPreferencesUpdateLandingPageEnum
  ];
  @override
  final String wireName = 'UserPreferencesUpdateLandingPageEnum';

  @override
  Object serialize(
          Serializers serializers, UserPreferencesUpdateLandingPageEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  UserPreferencesUpdateLandingPageEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      UserPreferencesUpdateLandingPageEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$UserPreferencesUpdateWeightUnitEnumSerializer
    implements PrimitiveSerializer<UserPreferencesUpdateWeightUnitEnum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'kg': 'kg',
    'lb': 'lb',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'kg': 'kg',
    'lb': 'lb',
  };

  @override
  final Iterable<Type> types = const <Type>[
    UserPreferencesUpdateWeightUnitEnum
  ];
  @override
  final String wireName = 'UserPreferencesUpdateWeightUnitEnum';

  @override
  Object serialize(
          Serializers serializers, UserPreferencesUpdateWeightUnitEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  UserPreferencesUpdateWeightUnitEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      UserPreferencesUpdateWeightUnitEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$UserPreferencesUpdate extends UserPreferencesUpdate {
  @override
  final UserPreferencesUpdateDateFormatEnum? dateFormat;
  @override
  final UserPreferencesUpdateHeightUnitEnum? heightUnit;
  @override
  final UserPreferencesUpdateLandingPageEnum? landingPage;
  @override
  final UserPreferencesUpdateWeightUnitEnum? weightUnit;

  factory _$UserPreferencesUpdate(
          [void Function(UserPreferencesUpdateBuilder)? updates]) =>
      (UserPreferencesUpdateBuilder()..update(updates))._build();

  _$UserPreferencesUpdate._(
      {this.dateFormat, this.heightUnit, this.landingPage, this.weightUnit})
      : super._();
  @override
  UserPreferencesUpdate rebuild(
          void Function(UserPreferencesUpdateBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  UserPreferencesUpdateBuilder toBuilder() =>
      UserPreferencesUpdateBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is UserPreferencesUpdate &&
        dateFormat == other.dateFormat &&
        heightUnit == other.heightUnit &&
        landingPage == other.landingPage &&
        weightUnit == other.weightUnit;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, dateFormat.hashCode);
    _$hash = $jc(_$hash, heightUnit.hashCode);
    _$hash = $jc(_$hash, landingPage.hashCode);
    _$hash = $jc(_$hash, weightUnit.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'UserPreferencesUpdate')
          ..add('dateFormat', dateFormat)
          ..add('heightUnit', heightUnit)
          ..add('landingPage', landingPage)
          ..add('weightUnit', weightUnit))
        .toString();
  }
}

class UserPreferencesUpdateBuilder
    implements Builder<UserPreferencesUpdate, UserPreferencesUpdateBuilder> {
  _$UserPreferencesUpdate? _$v;

  UserPreferencesUpdateDateFormatEnum? _dateFormat;
  UserPreferencesUpdateDateFormatEnum? get dateFormat => _$this._dateFormat;
  set dateFormat(UserPreferencesUpdateDateFormatEnum? dateFormat) =>
      _$this._dateFormat = dateFormat;

  UserPreferencesUpdateHeightUnitEnum? _heightUnit;
  UserPreferencesUpdateHeightUnitEnum? get heightUnit => _$this._heightUnit;
  set heightUnit(UserPreferencesUpdateHeightUnitEnum? heightUnit) =>
      _$this._heightUnit = heightUnit;

  UserPreferencesUpdateLandingPageEnum? _landingPage;
  UserPreferencesUpdateLandingPageEnum? get landingPage => _$this._landingPage;
  set landingPage(UserPreferencesUpdateLandingPageEnum? landingPage) =>
      _$this._landingPage = landingPage;

  UserPreferencesUpdateWeightUnitEnum? _weightUnit;
  UserPreferencesUpdateWeightUnitEnum? get weightUnit => _$this._weightUnit;
  set weightUnit(UserPreferencesUpdateWeightUnitEnum? weightUnit) =>
      _$this._weightUnit = weightUnit;

  UserPreferencesUpdateBuilder() {
    UserPreferencesUpdate._defaults(this);
  }

  UserPreferencesUpdateBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _dateFormat = $v.dateFormat;
      _heightUnit = $v.heightUnit;
      _landingPage = $v.landingPage;
      _weightUnit = $v.weightUnit;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(UserPreferencesUpdate other) {
    _$v = other as _$UserPreferencesUpdate;
  }

  @override
  void update(void Function(UserPreferencesUpdateBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  UserPreferencesUpdate build() => _build();

  _$UserPreferencesUpdate _build() {
    final _$result = _$v ??
        _$UserPreferencesUpdate._(
          dateFormat: dateFormat,
          heightUnit: heightUnit,
          landingPage: landingPage,
          weightUnit: weightUnit,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
