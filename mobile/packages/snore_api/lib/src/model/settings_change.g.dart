// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'settings_change.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$SettingsChange extends SettingsChange {
  @override
  final BuiltList<SettingChangeEntry> changes;
  @override
  final Date date;
  @override
  final int sessionId;

  factory _$SettingsChange([void Function(SettingsChangeBuilder)? updates]) =>
      (SettingsChangeBuilder()..update(updates))._build();

  _$SettingsChange._(
      {required this.changes, required this.date, required this.sessionId})
      : super._();
  @override
  SettingsChange rebuild(void Function(SettingsChangeBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  SettingsChangeBuilder toBuilder() => SettingsChangeBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is SettingsChange &&
        changes == other.changes &&
        date == other.date &&
        sessionId == other.sessionId;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, changes.hashCode);
    _$hash = $jc(_$hash, date.hashCode);
    _$hash = $jc(_$hash, sessionId.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'SettingsChange')
          ..add('changes', changes)
          ..add('date', date)
          ..add('sessionId', sessionId))
        .toString();
  }
}

class SettingsChangeBuilder
    implements Builder<SettingsChange, SettingsChangeBuilder> {
  _$SettingsChange? _$v;

  ListBuilder<SettingChangeEntry>? _changes;
  ListBuilder<SettingChangeEntry> get changes =>
      _$this._changes ??= ListBuilder<SettingChangeEntry>();
  set changes(ListBuilder<SettingChangeEntry>? changes) =>
      _$this._changes = changes;

  Date? _date;
  Date? get date => _$this._date;
  set date(Date? date) => _$this._date = date;

  int? _sessionId;
  int? get sessionId => _$this._sessionId;
  set sessionId(int? sessionId) => _$this._sessionId = sessionId;

  SettingsChangeBuilder() {
    SettingsChange._defaults(this);
  }

  SettingsChangeBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _changes = $v.changes.toBuilder();
      _date = $v.date;
      _sessionId = $v.sessionId;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(SettingsChange other) {
    _$v = other as _$SettingsChange;
  }

  @override
  void update(void Function(SettingsChangeBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  SettingsChange build() => _build();

  _$SettingsChange _build() {
    _$SettingsChange _$result;
    try {
      _$result = _$v ??
          _$SettingsChange._(
            changes: changes.build(),
            date: BuiltValueNullFieldError.checkNotNull(
                date, r'SettingsChange', 'date'),
            sessionId: BuiltValueNullFieldError.checkNotNull(
                sessionId, r'SettingsChange', 'sessionId'),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'changes';
        changes.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'SettingsChange', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
