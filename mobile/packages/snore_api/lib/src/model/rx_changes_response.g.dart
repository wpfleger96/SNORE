// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'rx_changes_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$RxChangesResponse extends RxChangesResponse {
  @override
  final BuiltList<RxSettingChange> changes;

  factory _$RxChangesResponse(
          [void Function(RxChangesResponseBuilder)? updates]) =>
      (RxChangesResponseBuilder()..update(updates))._build();

  _$RxChangesResponse._({required this.changes}) : super._();
  @override
  RxChangesResponse rebuild(void Function(RxChangesResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  RxChangesResponseBuilder toBuilder() =>
      RxChangesResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is RxChangesResponse && changes == other.changes;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, changes.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'RxChangesResponse')
          ..add('changes', changes))
        .toString();
  }
}

class RxChangesResponseBuilder
    implements Builder<RxChangesResponse, RxChangesResponseBuilder> {
  _$RxChangesResponse? _$v;

  ListBuilder<RxSettingChange>? _changes;
  ListBuilder<RxSettingChange> get changes =>
      _$this._changes ??= ListBuilder<RxSettingChange>();
  set changes(ListBuilder<RxSettingChange>? changes) =>
      _$this._changes = changes;

  RxChangesResponseBuilder() {
    RxChangesResponse._defaults(this);
  }

  RxChangesResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _changes = $v.changes.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(RxChangesResponse other) {
    _$v = other as _$RxChangesResponse;
  }

  @override
  void update(void Function(RxChangesResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  RxChangesResponse build() => _build();

  _$RxChangesResponse _build() {
    _$RxChangesResponse _$result;
    try {
      _$result = _$v ??
          _$RxChangesResponse._(
            changes: changes.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'changes';
        changes.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'RxChangesResponse', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
