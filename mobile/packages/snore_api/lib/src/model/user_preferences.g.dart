// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'user_preferences.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const UserPreferencesDateFormatEnum _$userPreferencesDateFormatEnum_iso =
    const UserPreferencesDateFormatEnum._('iso');
const UserPreferencesDateFormatEnum _$userPreferencesDateFormatEnum_locale =
    const UserPreferencesDateFormatEnum._('locale');
const UserPreferencesDateFormatEnum _$userPreferencesDateFormatEnum_short =
    const UserPreferencesDateFormatEnum._('short');

UserPreferencesDateFormatEnum _$userPreferencesDateFormatEnumValueOf(
    String name) {
  switch (name) {
    case 'iso':
      return _$userPreferencesDateFormatEnum_iso;
    case 'locale':
      return _$userPreferencesDateFormatEnum_locale;
    case 'short':
      return _$userPreferencesDateFormatEnum_short;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<UserPreferencesDateFormatEnum>
    _$userPreferencesDateFormatEnumValues = BuiltSet<
        UserPreferencesDateFormatEnum>(const <UserPreferencesDateFormatEnum>[
  _$userPreferencesDateFormatEnum_iso,
  _$userPreferencesDateFormatEnum_locale,
  _$userPreferencesDateFormatEnum_short,
]);

const UserPreferencesLandingPageEnum
    _$userPreferencesLandingPageEnum_dashboard =
    const UserPreferencesLandingPageEnum._('dashboard');
const UserPreferencesLandingPageEnum _$userPreferencesLandingPageEnum_sessions =
    const UserPreferencesLandingPageEnum._('sessions');
const UserPreferencesLandingPageEnum _$userPreferencesLandingPageEnum_stats =
    const UserPreferencesLandingPageEnum._('stats');

UserPreferencesLandingPageEnum _$userPreferencesLandingPageEnumValueOf(
    String name) {
  switch (name) {
    case 'dashboard':
      return _$userPreferencesLandingPageEnum_dashboard;
    case 'sessions':
      return _$userPreferencesLandingPageEnum_sessions;
    case 'stats':
      return _$userPreferencesLandingPageEnum_stats;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<UserPreferencesLandingPageEnum>
    _$userPreferencesLandingPageEnumValues = BuiltSet<
        UserPreferencesLandingPageEnum>(const <UserPreferencesLandingPageEnum>[
  _$userPreferencesLandingPageEnum_dashboard,
  _$userPreferencesLandingPageEnum_sessions,
  _$userPreferencesLandingPageEnum_stats,
]);

Serializer<UserPreferencesDateFormatEnum>
    _$userPreferencesDateFormatEnumSerializer =
    _$UserPreferencesDateFormatEnumSerializer();
Serializer<UserPreferencesLandingPageEnum>
    _$userPreferencesLandingPageEnumSerializer =
    _$UserPreferencesLandingPageEnumSerializer();

class _$UserPreferencesDateFormatEnumSerializer
    implements PrimitiveSerializer<UserPreferencesDateFormatEnum> {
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
  final Iterable<Type> types = const <Type>[UserPreferencesDateFormatEnum];
  @override
  final String wireName = 'UserPreferencesDateFormatEnum';

  @override
  Object serialize(
          Serializers serializers, UserPreferencesDateFormatEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  UserPreferencesDateFormatEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      UserPreferencesDateFormatEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$UserPreferencesLandingPageEnumSerializer
    implements PrimitiveSerializer<UserPreferencesLandingPageEnum> {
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
  final Iterable<Type> types = const <Type>[UserPreferencesLandingPageEnum];
  @override
  final String wireName = 'UserPreferencesLandingPageEnum';

  @override
  Object serialize(
          Serializers serializers, UserPreferencesLandingPageEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  UserPreferencesLandingPageEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      UserPreferencesLandingPageEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$UserPreferences extends UserPreferences {
  @override
  final UserPreferencesDateFormatEnum? dateFormat;
  @override
  final UserPreferencesLandingPageEnum? landingPage;

  factory _$UserPreferences([void Function(UserPreferencesBuilder)? updates]) =>
      (UserPreferencesBuilder()..update(updates))._build();

  _$UserPreferences._({this.dateFormat, this.landingPage}) : super._();
  @override
  UserPreferences rebuild(void Function(UserPreferencesBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  UserPreferencesBuilder toBuilder() => UserPreferencesBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is UserPreferences &&
        dateFormat == other.dateFormat &&
        landingPage == other.landingPage;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, dateFormat.hashCode);
    _$hash = $jc(_$hash, landingPage.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'UserPreferences')
          ..add('dateFormat', dateFormat)
          ..add('landingPage', landingPage))
        .toString();
  }
}

class UserPreferencesBuilder
    implements Builder<UserPreferences, UserPreferencesBuilder> {
  _$UserPreferences? _$v;

  UserPreferencesDateFormatEnum? _dateFormat;
  UserPreferencesDateFormatEnum? get dateFormat => _$this._dateFormat;
  set dateFormat(UserPreferencesDateFormatEnum? dateFormat) =>
      _$this._dateFormat = dateFormat;

  UserPreferencesLandingPageEnum? _landingPage;
  UserPreferencesLandingPageEnum? get landingPage => _$this._landingPage;
  set landingPage(UserPreferencesLandingPageEnum? landingPage) =>
      _$this._landingPage = landingPage;

  UserPreferencesBuilder() {
    UserPreferences._defaults(this);
  }

  UserPreferencesBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _dateFormat = $v.dateFormat;
      _landingPage = $v.landingPage;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(UserPreferences other) {
    _$v = other as _$UserPreferences;
  }

  @override
  void update(void Function(UserPreferencesBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  UserPreferences build() => _build();

  _$UserPreferences _build() {
    final _$result = _$v ??
        _$UserPreferences._(
          dateFormat: dateFormat,
          landingPage: landingPage,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
