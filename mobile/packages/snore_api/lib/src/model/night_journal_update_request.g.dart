// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'night_journal_update_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$NightJournalUpdateRequest extends NightJournalUpdateRequest {
  @override
  final int? feeling;
  @override
  final String? notes;
  @override
  final num? weightKg;

  factory _$NightJournalUpdateRequest(
          [void Function(NightJournalUpdateRequestBuilder)? updates]) =>
      (NightJournalUpdateRequestBuilder()..update(updates))._build();

  _$NightJournalUpdateRequest._({this.feeling, this.notes, this.weightKg})
      : super._();
  @override
  NightJournalUpdateRequest rebuild(
          void Function(NightJournalUpdateRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  NightJournalUpdateRequestBuilder toBuilder() =>
      NightJournalUpdateRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is NightJournalUpdateRequest &&
        feeling == other.feeling &&
        notes == other.notes &&
        weightKg == other.weightKg;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, feeling.hashCode);
    _$hash = $jc(_$hash, notes.hashCode);
    _$hash = $jc(_$hash, weightKg.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'NightJournalUpdateRequest')
          ..add('feeling', feeling)
          ..add('notes', notes)
          ..add('weightKg', weightKg))
        .toString();
  }
}

class NightJournalUpdateRequestBuilder
    implements
        Builder<NightJournalUpdateRequest, NightJournalUpdateRequestBuilder> {
  _$NightJournalUpdateRequest? _$v;

  int? _feeling;
  int? get feeling => _$this._feeling;
  set feeling(int? feeling) => _$this._feeling = feeling;

  String? _notes;
  String? get notes => _$this._notes;
  set notes(String? notes) => _$this._notes = notes;

  num? _weightKg;
  num? get weightKg => _$this._weightKg;
  set weightKg(num? weightKg) => _$this._weightKg = weightKg;

  NightJournalUpdateRequestBuilder() {
    NightJournalUpdateRequest._defaults(this);
  }

  NightJournalUpdateRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _feeling = $v.feeling;
      _notes = $v.notes;
      _weightKg = $v.weightKg;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(NightJournalUpdateRequest other) {
    _$v = other as _$NightJournalUpdateRequest;
  }

  @override
  void update(void Function(NightJournalUpdateRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  NightJournalUpdateRequest build() => _build();

  _$NightJournalUpdateRequest _build() {
    final _$result = _$v ??
        _$NightJournalUpdateRequest._(
          feeling: feeling,
          notes: notes,
          weightKg: weightKg,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
