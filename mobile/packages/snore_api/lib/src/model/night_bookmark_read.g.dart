// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'night_bookmark_read.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$NightBookmarkRead extends NightBookmarkRead {
  @override
  final DateTime endTime;
  @override
  final int id;
  @override
  final Date nightDate;
  @override
  final String? note;
  @override
  final DateTime startTime;

  factory _$NightBookmarkRead(
          [void Function(NightBookmarkReadBuilder)? updates]) =>
      (NightBookmarkReadBuilder()..update(updates))._build();

  _$NightBookmarkRead._(
      {required this.endTime,
      required this.id,
      required this.nightDate,
      this.note,
      required this.startTime})
      : super._();
  @override
  NightBookmarkRead rebuild(void Function(NightBookmarkReadBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  NightBookmarkReadBuilder toBuilder() =>
      NightBookmarkReadBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is NightBookmarkRead &&
        endTime == other.endTime &&
        id == other.id &&
        nightDate == other.nightDate &&
        note == other.note &&
        startTime == other.startTime;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, endTime.hashCode);
    _$hash = $jc(_$hash, id.hashCode);
    _$hash = $jc(_$hash, nightDate.hashCode);
    _$hash = $jc(_$hash, note.hashCode);
    _$hash = $jc(_$hash, startTime.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'NightBookmarkRead')
          ..add('endTime', endTime)
          ..add('id', id)
          ..add('nightDate', nightDate)
          ..add('note', note)
          ..add('startTime', startTime))
        .toString();
  }
}

class NightBookmarkReadBuilder
    implements Builder<NightBookmarkRead, NightBookmarkReadBuilder> {
  _$NightBookmarkRead? _$v;

  DateTime? _endTime;
  DateTime? get endTime => _$this._endTime;
  set endTime(DateTime? endTime) => _$this._endTime = endTime;

  int? _id;
  int? get id => _$this._id;
  set id(int? id) => _$this._id = id;

  Date? _nightDate;
  Date? get nightDate => _$this._nightDate;
  set nightDate(Date? nightDate) => _$this._nightDate = nightDate;

  String? _note;
  String? get note => _$this._note;
  set note(String? note) => _$this._note = note;

  DateTime? _startTime;
  DateTime? get startTime => _$this._startTime;
  set startTime(DateTime? startTime) => _$this._startTime = startTime;

  NightBookmarkReadBuilder() {
    NightBookmarkRead._defaults(this);
  }

  NightBookmarkReadBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _endTime = $v.endTime;
      _id = $v.id;
      _nightDate = $v.nightDate;
      _note = $v.note;
      _startTime = $v.startTime;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(NightBookmarkRead other) {
    _$v = other as _$NightBookmarkRead;
  }

  @override
  void update(void Function(NightBookmarkReadBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  NightBookmarkRead build() => _build();

  _$NightBookmarkRead _build() {
    final _$result = _$v ??
        _$NightBookmarkRead._(
          endTime: BuiltValueNullFieldError.checkNotNull(
              endTime, r'NightBookmarkRead', 'endTime'),
          id: BuiltValueNullFieldError.checkNotNull(
              id, r'NightBookmarkRead', 'id'),
          nightDate: BuiltValueNullFieldError.checkNotNull(
              nightDate, r'NightBookmarkRead', 'nightDate'),
          note: note,
          startTime: BuiltValueNullFieldError.checkNotNull(
              startTime, r'NightBookmarkRead', 'startTime'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
