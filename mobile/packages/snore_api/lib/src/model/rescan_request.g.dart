// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'rescan_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$RescanRequest extends RescanRequest {
  @override
  final bool? analyze;
  @override
  final bool? force;
  @override
  final Date? fromDate;
  @override
  final int? profileId;
  @override
  final Date? toDate;

  factory _$RescanRequest([void Function(RescanRequestBuilder)? updates]) =>
      (RescanRequestBuilder()..update(updates))._build();

  _$RescanRequest._(
      {this.analyze, this.force, this.fromDate, this.profileId, this.toDate})
      : super._();
  @override
  RescanRequest rebuild(void Function(RescanRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  RescanRequestBuilder toBuilder() => RescanRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is RescanRequest &&
        analyze == other.analyze &&
        force == other.force &&
        fromDate == other.fromDate &&
        profileId == other.profileId &&
        toDate == other.toDate;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, analyze.hashCode);
    _$hash = $jc(_$hash, force.hashCode);
    _$hash = $jc(_$hash, fromDate.hashCode);
    _$hash = $jc(_$hash, profileId.hashCode);
    _$hash = $jc(_$hash, toDate.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'RescanRequest')
          ..add('analyze', analyze)
          ..add('force', force)
          ..add('fromDate', fromDate)
          ..add('profileId', profileId)
          ..add('toDate', toDate))
        .toString();
  }
}

class RescanRequestBuilder
    implements Builder<RescanRequest, RescanRequestBuilder> {
  _$RescanRequest? _$v;

  bool? _analyze;
  bool? get analyze => _$this._analyze;
  set analyze(bool? analyze) => _$this._analyze = analyze;

  bool? _force;
  bool? get force => _$this._force;
  set force(bool? force) => _$this._force = force;

  Date? _fromDate;
  Date? get fromDate => _$this._fromDate;
  set fromDate(Date? fromDate) => _$this._fromDate = fromDate;

  int? _profileId;
  int? get profileId => _$this._profileId;
  set profileId(int? profileId) => _$this._profileId = profileId;

  Date? _toDate;
  Date? get toDate => _$this._toDate;
  set toDate(Date? toDate) => _$this._toDate = toDate;

  RescanRequestBuilder() {
    RescanRequest._defaults(this);
  }

  RescanRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _analyze = $v.analyze;
      _force = $v.force;
      _fromDate = $v.fromDate;
      _profileId = $v.profileId;
      _toDate = $v.toDate;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(RescanRequest other) {
    _$v = other as _$RescanRequest;
  }

  @override
  void update(void Function(RescanRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  RescanRequest build() => _build();

  _$RescanRequest _build() {
    final _$result = _$v ??
        _$RescanRequest._(
          analyze: analyze,
          force: force,
          fromDate: fromDate,
          profileId: profileId,
          toDate: toDate,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
