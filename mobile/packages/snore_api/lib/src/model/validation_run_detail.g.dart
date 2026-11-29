// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'validation_run_detail.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$ValidationRunDetail extends ValidationRunDetail {
  @override
  final DateTime createdAt;
  @override
  final String dateFrom;
  @override
  final String dateTo;
  @override
  final JsonObject engineIdentity;
  @override
  final String? errorMessage;
  @override
  final DateTime? finishedAt;
  @override
  final String? jobId;
  @override
  final int? ownerUserId;
  @override
  final JsonObject? reportJson;
  @override
  final bool? reused;
  @override
  final int runId;
  @override
  final DateTime? startedAt;
  @override
  final String state;
  @override
  final JsonObject validatorParams;
  @override
  final String validatorType;

  factory _$ValidationRunDetail(
          [void Function(ValidationRunDetailBuilder)? updates]) =>
      (ValidationRunDetailBuilder()..update(updates))._build();

  _$ValidationRunDetail._(
      {required this.createdAt,
      required this.dateFrom,
      required this.dateTo,
      required this.engineIdentity,
      this.errorMessage,
      this.finishedAt,
      this.jobId,
      this.ownerUserId,
      this.reportJson,
      this.reused,
      required this.runId,
      this.startedAt,
      required this.state,
      required this.validatorParams,
      required this.validatorType})
      : super._();
  @override
  ValidationRunDetail rebuild(
          void Function(ValidationRunDetailBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  ValidationRunDetailBuilder toBuilder() =>
      ValidationRunDetailBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is ValidationRunDetail &&
        createdAt == other.createdAt &&
        dateFrom == other.dateFrom &&
        dateTo == other.dateTo &&
        engineIdentity == other.engineIdentity &&
        errorMessage == other.errorMessage &&
        finishedAt == other.finishedAt &&
        jobId == other.jobId &&
        ownerUserId == other.ownerUserId &&
        reportJson == other.reportJson &&
        reused == other.reused &&
        runId == other.runId &&
        startedAt == other.startedAt &&
        state == other.state &&
        validatorParams == other.validatorParams &&
        validatorType == other.validatorType;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, createdAt.hashCode);
    _$hash = $jc(_$hash, dateFrom.hashCode);
    _$hash = $jc(_$hash, dateTo.hashCode);
    _$hash = $jc(_$hash, engineIdentity.hashCode);
    _$hash = $jc(_$hash, errorMessage.hashCode);
    _$hash = $jc(_$hash, finishedAt.hashCode);
    _$hash = $jc(_$hash, jobId.hashCode);
    _$hash = $jc(_$hash, ownerUserId.hashCode);
    _$hash = $jc(_$hash, reportJson.hashCode);
    _$hash = $jc(_$hash, reused.hashCode);
    _$hash = $jc(_$hash, runId.hashCode);
    _$hash = $jc(_$hash, startedAt.hashCode);
    _$hash = $jc(_$hash, state.hashCode);
    _$hash = $jc(_$hash, validatorParams.hashCode);
    _$hash = $jc(_$hash, validatorType.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'ValidationRunDetail')
          ..add('createdAt', createdAt)
          ..add('dateFrom', dateFrom)
          ..add('dateTo', dateTo)
          ..add('engineIdentity', engineIdentity)
          ..add('errorMessage', errorMessage)
          ..add('finishedAt', finishedAt)
          ..add('jobId', jobId)
          ..add('ownerUserId', ownerUserId)
          ..add('reportJson', reportJson)
          ..add('reused', reused)
          ..add('runId', runId)
          ..add('startedAt', startedAt)
          ..add('state', state)
          ..add('validatorParams', validatorParams)
          ..add('validatorType', validatorType))
        .toString();
  }
}

class ValidationRunDetailBuilder
    implements Builder<ValidationRunDetail, ValidationRunDetailBuilder> {
  _$ValidationRunDetail? _$v;

  DateTime? _createdAt;
  DateTime? get createdAt => _$this._createdAt;
  set createdAt(DateTime? createdAt) => _$this._createdAt = createdAt;

  String? _dateFrom;
  String? get dateFrom => _$this._dateFrom;
  set dateFrom(String? dateFrom) => _$this._dateFrom = dateFrom;

  String? _dateTo;
  String? get dateTo => _$this._dateTo;
  set dateTo(String? dateTo) => _$this._dateTo = dateTo;

  JsonObject? _engineIdentity;
  JsonObject? get engineIdentity => _$this._engineIdentity;
  set engineIdentity(JsonObject? engineIdentity) =>
      _$this._engineIdentity = engineIdentity;

  String? _errorMessage;
  String? get errorMessage => _$this._errorMessage;
  set errorMessage(String? errorMessage) => _$this._errorMessage = errorMessage;

  DateTime? _finishedAt;
  DateTime? get finishedAt => _$this._finishedAt;
  set finishedAt(DateTime? finishedAt) => _$this._finishedAt = finishedAt;

  String? _jobId;
  String? get jobId => _$this._jobId;
  set jobId(String? jobId) => _$this._jobId = jobId;

  int? _ownerUserId;
  int? get ownerUserId => _$this._ownerUserId;
  set ownerUserId(int? ownerUserId) => _$this._ownerUserId = ownerUserId;

  JsonObject? _reportJson;
  JsonObject? get reportJson => _$this._reportJson;
  set reportJson(JsonObject? reportJson) => _$this._reportJson = reportJson;

  bool? _reused;
  bool? get reused => _$this._reused;
  set reused(bool? reused) => _$this._reused = reused;

  int? _runId;
  int? get runId => _$this._runId;
  set runId(int? runId) => _$this._runId = runId;

  DateTime? _startedAt;
  DateTime? get startedAt => _$this._startedAt;
  set startedAt(DateTime? startedAt) => _$this._startedAt = startedAt;

  String? _state;
  String? get state => _$this._state;
  set state(String? state) => _$this._state = state;

  JsonObject? _validatorParams;
  JsonObject? get validatorParams => _$this._validatorParams;
  set validatorParams(JsonObject? validatorParams) =>
      _$this._validatorParams = validatorParams;

  String? _validatorType;
  String? get validatorType => _$this._validatorType;
  set validatorType(String? validatorType) =>
      _$this._validatorType = validatorType;

  ValidationRunDetailBuilder() {
    ValidationRunDetail._defaults(this);
  }

  ValidationRunDetailBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _createdAt = $v.createdAt;
      _dateFrom = $v.dateFrom;
      _dateTo = $v.dateTo;
      _engineIdentity = $v.engineIdentity;
      _errorMessage = $v.errorMessage;
      _finishedAt = $v.finishedAt;
      _jobId = $v.jobId;
      _ownerUserId = $v.ownerUserId;
      _reportJson = $v.reportJson;
      _reused = $v.reused;
      _runId = $v.runId;
      _startedAt = $v.startedAt;
      _state = $v.state;
      _validatorParams = $v.validatorParams;
      _validatorType = $v.validatorType;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(ValidationRunDetail other) {
    _$v = other as _$ValidationRunDetail;
  }

  @override
  void update(void Function(ValidationRunDetailBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  ValidationRunDetail build() => _build();

  _$ValidationRunDetail _build() {
    final _$result = _$v ??
        _$ValidationRunDetail._(
          createdAt: BuiltValueNullFieldError.checkNotNull(
              createdAt, r'ValidationRunDetail', 'createdAt'),
          dateFrom: BuiltValueNullFieldError.checkNotNull(
              dateFrom, r'ValidationRunDetail', 'dateFrom'),
          dateTo: BuiltValueNullFieldError.checkNotNull(
              dateTo, r'ValidationRunDetail', 'dateTo'),
          engineIdentity: BuiltValueNullFieldError.checkNotNull(
              engineIdentity, r'ValidationRunDetail', 'engineIdentity'),
          errorMessage: errorMessage,
          finishedAt: finishedAt,
          jobId: jobId,
          ownerUserId: ownerUserId,
          reportJson: reportJson,
          reused: reused,
          runId: BuiltValueNullFieldError.checkNotNull(
              runId, r'ValidationRunDetail', 'runId'),
          startedAt: startedAt,
          state: BuiltValueNullFieldError.checkNotNull(
              state, r'ValidationRunDetail', 'state'),
          validatorParams: BuiltValueNullFieldError.checkNotNull(
              validatorParams, r'ValidationRunDetail', 'validatorParams'),
          validatorType: BuiltValueNullFieldError.checkNotNull(
              validatorType, r'ValidationRunDetail', 'validatorType'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
