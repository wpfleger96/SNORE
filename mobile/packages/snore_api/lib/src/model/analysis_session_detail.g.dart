// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'analysis_session_detail.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$AnalysisSessionDetail extends AnalysisSessionDetail {
  @override
  final int id;
  @override
  final String? manufacturer;
  @override
  final String? model;
  @override
  final DateTime startTime;
  @override
  final int versionCount;

  factory _$AnalysisSessionDetail(
          [void Function(AnalysisSessionDetailBuilder)? updates]) =>
      (AnalysisSessionDetailBuilder()..update(updates))._build();

  _$AnalysisSessionDetail._(
      {required this.id,
      this.manufacturer,
      this.model,
      required this.startTime,
      required this.versionCount})
      : super._();
  @override
  AnalysisSessionDetail rebuild(
          void Function(AnalysisSessionDetailBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  AnalysisSessionDetailBuilder toBuilder() =>
      AnalysisSessionDetailBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is AnalysisSessionDetail &&
        id == other.id &&
        manufacturer == other.manufacturer &&
        model == other.model &&
        startTime == other.startTime &&
        versionCount == other.versionCount;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, id.hashCode);
    _$hash = $jc(_$hash, manufacturer.hashCode);
    _$hash = $jc(_$hash, model.hashCode);
    _$hash = $jc(_$hash, startTime.hashCode);
    _$hash = $jc(_$hash, versionCount.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'AnalysisSessionDetail')
          ..add('id', id)
          ..add('manufacturer', manufacturer)
          ..add('model', model)
          ..add('startTime', startTime)
          ..add('versionCount', versionCount))
        .toString();
  }
}

class AnalysisSessionDetailBuilder
    implements Builder<AnalysisSessionDetail, AnalysisSessionDetailBuilder> {
  _$AnalysisSessionDetail? _$v;

  int? _id;
  int? get id => _$this._id;
  set id(int? id) => _$this._id = id;

  String? _manufacturer;
  String? get manufacturer => _$this._manufacturer;
  set manufacturer(String? manufacturer) => _$this._manufacturer = manufacturer;

  String? _model;
  String? get model => _$this._model;
  set model(String? model) => _$this._model = model;

  DateTime? _startTime;
  DateTime? get startTime => _$this._startTime;
  set startTime(DateTime? startTime) => _$this._startTime = startTime;

  int? _versionCount;
  int? get versionCount => _$this._versionCount;
  set versionCount(int? versionCount) => _$this._versionCount = versionCount;

  AnalysisSessionDetailBuilder() {
    AnalysisSessionDetail._defaults(this);
  }

  AnalysisSessionDetailBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _id = $v.id;
      _manufacturer = $v.manufacturer;
      _model = $v.model;
      _startTime = $v.startTime;
      _versionCount = $v.versionCount;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(AnalysisSessionDetail other) {
    _$v = other as _$AnalysisSessionDetail;
  }

  @override
  void update(void Function(AnalysisSessionDetailBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  AnalysisSessionDetail build() => _build();

  _$AnalysisSessionDetail _build() {
    final _$result = _$v ??
        _$AnalysisSessionDetail._(
          id: BuiltValueNullFieldError.checkNotNull(
              id, r'AnalysisSessionDetail', 'id'),
          manufacturer: manufacturer,
          model: model,
          startTime: BuiltValueNullFieldError.checkNotNull(
              startTime, r'AnalysisSessionDetail', 'startTime'),
          versionCount: BuiltValueNullFieldError.checkNotNull(
              versionCount, r'AnalysisSessionDetail', 'versionCount'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
