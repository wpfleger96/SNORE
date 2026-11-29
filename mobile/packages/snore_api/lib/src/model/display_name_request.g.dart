// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'display_name_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$DisplayNameRequest extends DisplayNameRequest {
  @override
  final String? displayName;

  factory _$DisplayNameRequest(
          [void Function(DisplayNameRequestBuilder)? updates]) =>
      (DisplayNameRequestBuilder()..update(updates))._build();

  _$DisplayNameRequest._({this.displayName}) : super._();
  @override
  DisplayNameRequest rebuild(
          void Function(DisplayNameRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  DisplayNameRequestBuilder toBuilder() =>
      DisplayNameRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is DisplayNameRequest && displayName == other.displayName;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, displayName.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'DisplayNameRequest')
          ..add('displayName', displayName))
        .toString();
  }
}

class DisplayNameRequestBuilder
    implements Builder<DisplayNameRequest, DisplayNameRequestBuilder> {
  _$DisplayNameRequest? _$v;

  String? _displayName;
  String? get displayName => _$this._displayName;
  set displayName(String? displayName) => _$this._displayName = displayName;

  DisplayNameRequestBuilder() {
    DisplayNameRequest._defaults(this);
  }

  DisplayNameRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _displayName = $v.displayName;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(DisplayNameRequest other) {
    _$v = other as _$DisplayNameRequest;
  }

  @override
  void update(void Function(DisplayNameRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  DisplayNameRequest build() => _build();

  _$DisplayNameRequest _build() {
    final _$result = _$v ??
        _$DisplayNameRequest._(
          displayName: displayName,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
