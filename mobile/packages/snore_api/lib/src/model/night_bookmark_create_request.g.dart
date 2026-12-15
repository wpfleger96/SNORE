// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'night_bookmark_create_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$NightBookmarkCreateRequest extends NightBookmarkCreateRequest {
  @override
  final DateTime endTime;
  @override
  final String? note;
  @override
  final DateTime startTime;

  factory _$NightBookmarkCreateRequest(
          [void Function(NightBookmarkCreateRequestBuilder)? updates]) =>
      (NightBookmarkCreateRequestBuilder()..update(updates))._build();

  _$NightBookmarkCreateRequest._(
      {required this.endTime, this.note, required this.startTime})
      : super._();
  @override
  NightBookmarkCreateRequest rebuild(
          void Function(NightBookmarkCreateRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  NightBookmarkCreateRequestBuilder toBuilder() =>
      NightBookmarkCreateRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is NightBookmarkCreateRequest &&
        endTime == other.endTime &&
        note == other.note &&
        startTime == other.startTime;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, endTime.hashCode);
    _$hash = $jc(_$hash, note.hashCode);
    _$hash = $jc(_$hash, startTime.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'NightBookmarkCreateRequest')
          ..add('endTime', endTime)
          ..add('note', note)
          ..add('startTime', startTime))
        .toString();
  }
}

class NightBookmarkCreateRequestBuilder
    implements
        Builder<NightBookmarkCreateRequest, NightBookmarkCreateRequestBuilder> {
  _$NightBookmarkCreateRequest? _$v;

  DateTime? _endTime;
  DateTime? get endTime => _$this._endTime;
  set endTime(DateTime? endTime) => _$this._endTime = endTime;

  String? _note;
  String? get note => _$this._note;
  set note(String? note) => _$this._note = note;

  DateTime? _startTime;
  DateTime? get startTime => _$this._startTime;
  set startTime(DateTime? startTime) => _$this._startTime = startTime;

  NightBookmarkCreateRequestBuilder() {
    NightBookmarkCreateRequest._defaults(this);
  }

  NightBookmarkCreateRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _endTime = $v.endTime;
      _note = $v.note;
      _startTime = $v.startTime;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(NightBookmarkCreateRequest other) {
    _$v = other as _$NightBookmarkCreateRequest;
  }

  @override
  void update(void Function(NightBookmarkCreateRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  NightBookmarkCreateRequest build() => _build();

  _$NightBookmarkCreateRequest _build() {
    final _$result = _$v ??
        _$NightBookmarkCreateRequest._(
          endTime: BuiltValueNullFieldError.checkNotNull(
              endTime, r'NightBookmarkCreateRequest', 'endTime'),
          note: note,
          startTime: BuiltValueNullFieldError.checkNotNull(
              startTime, r'NightBookmarkCreateRequest', 'startTime'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
