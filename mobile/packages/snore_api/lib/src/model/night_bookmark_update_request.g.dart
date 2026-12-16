// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'night_bookmark_update_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$NightBookmarkUpdateRequest extends NightBookmarkUpdateRequest {
  @override
  final DateTime? endTime;
  @override
  final String? note;
  @override
  final DateTime? startTime;

  factory _$NightBookmarkUpdateRequest(
          [void Function(NightBookmarkUpdateRequestBuilder)? updates]) =>
      (NightBookmarkUpdateRequestBuilder()..update(updates))._build();

  _$NightBookmarkUpdateRequest._({this.endTime, this.note, this.startTime})
      : super._();
  @override
  NightBookmarkUpdateRequest rebuild(
          void Function(NightBookmarkUpdateRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  NightBookmarkUpdateRequestBuilder toBuilder() =>
      NightBookmarkUpdateRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is NightBookmarkUpdateRequest &&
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
    return (newBuiltValueToStringHelper(r'NightBookmarkUpdateRequest')
          ..add('endTime', endTime)
          ..add('note', note)
          ..add('startTime', startTime))
        .toString();
  }
}

class NightBookmarkUpdateRequestBuilder
    implements
        Builder<NightBookmarkUpdateRequest, NightBookmarkUpdateRequestBuilder> {
  _$NightBookmarkUpdateRequest? _$v;

  DateTime? _endTime;
  DateTime? get endTime => _$this._endTime;
  set endTime(DateTime? endTime) => _$this._endTime = endTime;

  String? _note;
  String? get note => _$this._note;
  set note(String? note) => _$this._note = note;

  DateTime? _startTime;
  DateTime? get startTime => _$this._startTime;
  set startTime(DateTime? startTime) => _$this._startTime = startTime;

  NightBookmarkUpdateRequestBuilder() {
    NightBookmarkUpdateRequest._defaults(this);
  }

  NightBookmarkUpdateRequestBuilder get _$this {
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
  void replace(NightBookmarkUpdateRequest other) {
    _$v = other as _$NightBookmarkUpdateRequest;
  }

  @override
  void update(void Function(NightBookmarkUpdateRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  NightBookmarkUpdateRequest build() => _build();

  _$NightBookmarkUpdateRequest _build() {
    final _$result = _$v ??
        _$NightBookmarkUpdateRequest._(
          endTime: endTime,
          note: note,
          startTime: startTime,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
