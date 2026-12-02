// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'session_delete_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$SessionDeleteRequest extends SessionDeleteRequest {
  @override
  final BuiltList<int> sessionIds;

  factory _$SessionDeleteRequest(
          [void Function(SessionDeleteRequestBuilder)? updates]) =>
      (SessionDeleteRequestBuilder()..update(updates))._build();

  _$SessionDeleteRequest._({required this.sessionIds}) : super._();
  @override
  SessionDeleteRequest rebuild(
          void Function(SessionDeleteRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  SessionDeleteRequestBuilder toBuilder() =>
      SessionDeleteRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is SessionDeleteRequest && sessionIds == other.sessionIds;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, sessionIds.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'SessionDeleteRequest')
          ..add('sessionIds', sessionIds))
        .toString();
  }
}

class SessionDeleteRequestBuilder
    implements Builder<SessionDeleteRequest, SessionDeleteRequestBuilder> {
  _$SessionDeleteRequest? _$v;

  ListBuilder<int>? _sessionIds;
  ListBuilder<int> get sessionIds => _$this._sessionIds ??= ListBuilder<int>();
  set sessionIds(ListBuilder<int>? sessionIds) =>
      _$this._sessionIds = sessionIds;

  SessionDeleteRequestBuilder() {
    SessionDeleteRequest._defaults(this);
  }

  SessionDeleteRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _sessionIds = $v.sessionIds.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(SessionDeleteRequest other) {
    _$v = other as _$SessionDeleteRequest;
  }

  @override
  void update(void Function(SessionDeleteRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  SessionDeleteRequest build() => _build();

  _$SessionDeleteRequest _build() {
    _$SessionDeleteRequest _$result;
    try {
      _$result = _$v ??
          _$SessionDeleteRequest._(
            sessionIds: sessionIds.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'sessionIds';
        sessionIds.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'SessionDeleteRequest', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
