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

Serializer<UserPreferencesUpdateDateFormatEnum>
    _$userPreferencesUpdateDateFormatEnumSerializer =
    _$UserPreferencesUpdateDateFormatEnumSerializer();
Serializer<UserPreferencesUpdateLandingPageEnum>
    _$userPreferencesUpdateLandingPageEnumSerializer =
    _$UserPreferencesUpdateLandingPageEnumSerializer();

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

class _$UserPreferencesUpdate extends UserPreferencesUpdate {
  @override
  final UserPreferencesUpdateDateFormatEnum? dateFormat;
  @override
  final UserPreferencesUpdateLandingPageEnum? landingPage;

  factory _$UserPreferencesUpdate(
          [void Function(UserPreferencesUpdateBuilder)? updates]) =>
      (UserPreferencesUpdateBuilder()..update(updates))._build();

  _$UserPreferencesUpdate._({this.dateFormat, this.landingPage}) : super._();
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
    return (newBuiltValueToStringHelper(r'UserPreferencesUpdate')
          ..add('dateFormat', dateFormat)
          ..add('landingPage', landingPage))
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

  UserPreferencesUpdateLandingPageEnum? _landingPage;
  UserPreferencesUpdateLandingPageEnum? get landingPage => _$this._landingPage;
  set landingPage(UserPreferencesUpdateLandingPageEnum? landingPage) =>
      _$this._landingPage = landingPage;

  UserPreferencesUpdateBuilder() {
    UserPreferencesUpdate._defaults(this);
  }

  UserPreferencesUpdateBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _dateFormat = $v.dateFormat;
      _landingPage = $v.landingPage;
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
          landingPage: landingPage,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
