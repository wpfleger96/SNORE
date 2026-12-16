// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'night_journal_read.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$NightJournalRead extends NightJournalRead {
  @override
  final num? bmi;
  @override
  final BuiltList<NightBookmarkRead>? bookmarks;
  @override
  final int? feeling;
  @override
  final String? notes;
  @override
  final JournalWeight? weight;

  factory _$NightJournalRead(
          [void Function(NightJournalReadBuilder)? updates]) =>
      (NightJournalReadBuilder()..update(updates))._build();

  _$NightJournalRead._(
      {this.bmi, this.bookmarks, this.feeling, this.notes, this.weight})
      : super._();
  @override
  NightJournalRead rebuild(void Function(NightJournalReadBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  NightJournalReadBuilder toBuilder() =>
      NightJournalReadBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is NightJournalRead &&
        bmi == other.bmi &&
        bookmarks == other.bookmarks &&
        feeling == other.feeling &&
        notes == other.notes &&
        weight == other.weight;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, bmi.hashCode);
    _$hash = $jc(_$hash, bookmarks.hashCode);
    _$hash = $jc(_$hash, feeling.hashCode);
    _$hash = $jc(_$hash, notes.hashCode);
    _$hash = $jc(_$hash, weight.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'NightJournalRead')
          ..add('bmi', bmi)
          ..add('bookmarks', bookmarks)
          ..add('feeling', feeling)
          ..add('notes', notes)
          ..add('weight', weight))
        .toString();
  }
}

class NightJournalReadBuilder
    implements Builder<NightJournalRead, NightJournalReadBuilder> {
  _$NightJournalRead? _$v;

  num? _bmi;
  num? get bmi => _$this._bmi;
  set bmi(num? bmi) => _$this._bmi = bmi;

  ListBuilder<NightBookmarkRead>? _bookmarks;
  ListBuilder<NightBookmarkRead> get bookmarks =>
      _$this._bookmarks ??= ListBuilder<NightBookmarkRead>();
  set bookmarks(ListBuilder<NightBookmarkRead>? bookmarks) =>
      _$this._bookmarks = bookmarks;

  int? _feeling;
  int? get feeling => _$this._feeling;
  set feeling(int? feeling) => _$this._feeling = feeling;

  String? _notes;
  String? get notes => _$this._notes;
  set notes(String? notes) => _$this._notes = notes;

  JournalWeightBuilder? _weight;
  JournalWeightBuilder get weight => _$this._weight ??= JournalWeightBuilder();
  set weight(JournalWeightBuilder? weight) => _$this._weight = weight;

  NightJournalReadBuilder() {
    NightJournalRead._defaults(this);
  }

  NightJournalReadBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _bmi = $v.bmi;
      _bookmarks = $v.bookmarks?.toBuilder();
      _feeling = $v.feeling;
      _notes = $v.notes;
      _weight = $v.weight?.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(NightJournalRead other) {
    _$v = other as _$NightJournalRead;
  }

  @override
  void update(void Function(NightJournalReadBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  NightJournalRead build() => _build();

  _$NightJournalRead _build() {
    _$NightJournalRead _$result;
    try {
      _$result = _$v ??
          _$NightJournalRead._(
            bmi: bmi,
            bookmarks: _bookmarks?.build(),
            feeling: feeling,
            notes: notes,
            weight: _weight?.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'bookmarks';
        _bookmarks?.build();

        _$failedField = 'weight';
        _weight?.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'NightJournalRead', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
