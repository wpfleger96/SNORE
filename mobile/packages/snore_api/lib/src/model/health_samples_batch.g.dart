// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'health_samples_batch.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$HealthSamplesBatch extends HealthSamplesBatch {
  @override
  final BuiltList<String>? deletedUuids;
  @override
  final int profileId;
  @override
  final BuiltList<HealthSamplesBatchSamplesInner>? samples;

  factory _$HealthSamplesBatch(
          [void Function(HealthSamplesBatchBuilder)? updates]) =>
      (HealthSamplesBatchBuilder()..update(updates))._build();

  _$HealthSamplesBatch._(
      {this.deletedUuids, required this.profileId, this.samples})
      : super._();
  @override
  HealthSamplesBatch rebuild(
          void Function(HealthSamplesBatchBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  HealthSamplesBatchBuilder toBuilder() =>
      HealthSamplesBatchBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is HealthSamplesBatch &&
        deletedUuids == other.deletedUuids &&
        profileId == other.profileId &&
        samples == other.samples;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, deletedUuids.hashCode);
    _$hash = $jc(_$hash, profileId.hashCode);
    _$hash = $jc(_$hash, samples.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'HealthSamplesBatch')
          ..add('deletedUuids', deletedUuids)
          ..add('profileId', profileId)
          ..add('samples', samples))
        .toString();
  }
}

class HealthSamplesBatchBuilder
    implements Builder<HealthSamplesBatch, HealthSamplesBatchBuilder> {
  _$HealthSamplesBatch? _$v;

  ListBuilder<String>? _deletedUuids;
  ListBuilder<String> get deletedUuids =>
      _$this._deletedUuids ??= ListBuilder<String>();
  set deletedUuids(ListBuilder<String>? deletedUuids) =>
      _$this._deletedUuids = deletedUuids;

  int? _profileId;
  int? get profileId => _$this._profileId;
  set profileId(int? profileId) => _$this._profileId = profileId;

  ListBuilder<HealthSamplesBatchSamplesInner>? _samples;
  ListBuilder<HealthSamplesBatchSamplesInner> get samples =>
      _$this._samples ??= ListBuilder<HealthSamplesBatchSamplesInner>();
  set samples(ListBuilder<HealthSamplesBatchSamplesInner>? samples) =>
      _$this._samples = samples;

  HealthSamplesBatchBuilder() {
    HealthSamplesBatch._defaults(this);
  }

  HealthSamplesBatchBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _deletedUuids = $v.deletedUuids?.toBuilder();
      _profileId = $v.profileId;
      _samples = $v.samples?.toBuilder();
      _$v = null;
    }
    return this;
  }

  @override
  void replace(HealthSamplesBatch other) {
    _$v = other as _$HealthSamplesBatch;
  }

  @override
  void update(void Function(HealthSamplesBatchBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  HealthSamplesBatch build() => _build();

  _$HealthSamplesBatch _build() {
    _$HealthSamplesBatch _$result;
    try {
      _$result = _$v ??
          _$HealthSamplesBatch._(
            deletedUuids: _deletedUuids?.build(),
            profileId: BuiltValueNullFieldError.checkNotNull(
                profileId, r'HealthSamplesBatch', 'profileId'),
            samples: _samples?.build(),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'deletedUuids';
        _deletedUuids?.build();

        _$failedField = 'samples';
        _samples?.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'HealthSamplesBatch', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
