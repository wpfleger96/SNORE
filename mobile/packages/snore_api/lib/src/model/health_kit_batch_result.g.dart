// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'health_kit_batch_result.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$HealthKitBatchResult extends HealthKitBatchResult {
  @override
  final int adopted;
  @override
  final BuiltList<Date> affectedNights;
  @override
  final int deleted;
  @override
  final int inserted;
  @override
  final int skippedDuplicates;

  factory _$HealthKitBatchResult(
          [void Function(HealthKitBatchResultBuilder)? updates]) =>
      (HealthKitBatchResultBuilder()..update(updates))._build();

  _$HealthKitBatchResult._(
      {required this.adopted,
      required this.affectedNights,
      required this.deleted,
      required this.inserted,
      required this.skippedDuplicates})
      : super._();
  @override
  HealthKitBatchResult rebuild(
          void Function(HealthKitBatchResultBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  HealthKitBatchResultBuilder toBuilder() =>
      HealthKitBatchResultBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is HealthKitBatchResult &&
        adopted == other.adopted &&
        affectedNights == other.affectedNights &&
        deleted == other.deleted &&
        inserted == other.inserted &&
        skippedDuplicates == other.skippedDuplicates;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, adopted.hashCode);
    _$hash = $jc(_$hash, affectedNights.hashCode);
    _$hash = $jc(_$hash, deleted.hashCode);
    _$hash = $jc(_$hash, inserted.hashCode);
    _$hash = $jc(_$hash, skippedDuplicates.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'HealthKitBatchResult')
          ..add('adopted', adopted)
          ..add('affectedNights', affectedNights)
          ..add('deleted', deleted)
          ..add('inserted', inserted)
          ..add('skippedDuplicates', skippedDuplicates))
        .toString();
  }
}

class HealthKitBatchResultBuilder
    implements Builder<HealthKitBatchResult, HealthKitBatchResultBuilder> {
  _$HealthKitBatchResult? _$v;

  int? _adopted;
  int? get adopted => _$this._adopted;
  set adopted(int? adopted) => _$this._adopted = adopted;

  ListBuilder<Date>? _affectedNights;
  ListBuilder<Date> get affectedNights =>
      _$this._affectedNights ??= ListBuilder<Date>();
  set affectedNights(ListBuilder<Date>? affectedNights) =>
      _$this._affectedNights = affectedNights;

  int? _deleted;
  int? get deleted => _$this._deleted;
  set deleted(int? deleted) => _$this._deleted = deleted;

  int? _inserted;
  int? get inserted => _$this._inserted;
  set inserted(int? inserted) => _$this._inserted = inserted;

  int? _skippedDuplicates;
  int? get skippedDuplicates => _$this._skippedDuplicates;
  set skippedDuplicates(int? skippedDuplicates) =>
      _$this._skippedDuplicates = skippedDuplicates;

  HealthKitBatchResultBuilder() {
    HealthKitBatchResult._defaults(this);
  }

  HealthKitBatchResultBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _adopted = $v.adopted;
      _affectedNights = $v.affectedNights.toBuilder();
      _deleted = $v.deleted;
      _inserted = $v.inserted;
      _skippedDuplicates = $v.skippedDuplicates;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(HealthKitBatchResult other) {
    _$v = other as _$HealthKitBatchResult;
  }

  @override
  void update(void Function(HealthKitBatchResultBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  HealthKitBatchResult build() => _build();

  _$HealthKitBatchResult _build() {
    _$HealthKitBatchResult _$result;
    try {
      _$result = _$v ??
          _$HealthKitBatchResult._(
            adopted: BuiltValueNullFieldError.checkNotNull(
                adopted, r'HealthKitBatchResult', 'adopted'),
            affectedNights: affectedNights.build(),
            deleted: BuiltValueNullFieldError.checkNotNull(
                deleted, r'HealthKitBatchResult', 'deleted'),
            inserted: BuiltValueNullFieldError.checkNotNull(
                inserted, r'HealthKitBatchResult', 'inserted'),
            skippedDuplicates: BuiltValueNullFieldError.checkNotNull(
                skippedDuplicates,
                r'HealthKitBatchResult',
                'skippedDuplicates'),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'affectedNights';
        affectedNights.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'HealthKitBatchResult', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
