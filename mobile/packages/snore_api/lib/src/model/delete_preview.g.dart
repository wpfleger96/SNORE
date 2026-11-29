// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'delete_preview.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$DeletePreview extends DeletePreview {
  @override
  final int eventCount;
  @override
  final BuiltList<SessionListItem> sessions;
  @override
  final int statsCount;
  @override
  final int waveformCount;

  factory _$DeletePreview([void Function(DeletePreviewBuilder)? updates]) =>
      (DeletePreviewBuilder()..update(updates))._build();

  _$DeletePreview._(
      {required this.eventCount,
      required this.sessions,
      required this.statsCount,
      required this.waveformCount})
      : super._();
  @override
  DeletePreview rebuild(void Function(DeletePreviewBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  DeletePreviewBuilder toBuilder() => DeletePreviewBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is DeletePreview &&
        eventCount == other.eventCount &&
        sessions == other.sessions &&
        statsCount == other.statsCount &&
        waveformCount == other.waveformCount;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, eventCount.hashCode);
    _$hash = $jc(_$hash, sessions.hashCode);
    _$hash = $jc(_$hash, statsCount.hashCode);
    _$hash = $jc(_$hash, waveformCount.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'DeletePreview')
          ..add('eventCount', eventCount)
          ..add('sessions', sessions)
          ..add('statsCount', statsCount)
          ..add('waveformCount', waveformCount))
        .toString();
  }
}

class DeletePreviewBuilder
    implements Builder<DeletePreview, DeletePreviewBuilder> {
  _$DeletePreview? _$v;

  int? _eventCount;
  int? get eventCount => _$this._eventCount;
  set eventCount(int? eventCount) => _$this._eventCount = eventCount;

  ListBuilder<SessionListItem>? _sessions;
  ListBuilder<SessionListItem> get sessions =>
      _$this._sessions ??= ListBuilder<SessionListItem>();
  set sessions(ListBuilder<SessionListItem>? sessions) =>
      _$this._sessions = sessions;

  int? _statsCount;
  int? get statsCount => _$this._statsCount;
  set statsCount(int? statsCount) => _$this._statsCount = statsCount;

  int? _waveformCount;
  int? get waveformCount => _$this._waveformCount;
  set waveformCount(int? waveformCount) =>
      _$this._waveformCount = waveformCount;

  DeletePreviewBuilder() {
    DeletePreview._defaults(this);
  }

  DeletePreviewBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _eventCount = $v.eventCount;
      _sessions = $v.sessions.toBuilder();
      _statsCount = $v.statsCount;
      _waveformCount = $v.waveformCount;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(DeletePreview other) {
    _$v = other as _$DeletePreview;
  }

  @override
  void update(void Function(DeletePreviewBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  DeletePreview build() => _build();

  _$DeletePreview _build() {
    _$DeletePreview _$result;
    try {
      _$result = _$v ??
          _$DeletePreview._(
            eventCount: BuiltValueNullFieldError.checkNotNull(
                eventCount, r'DeletePreview', 'eventCount'),
            sessions: sessions.build(),
            statsCount: BuiltValueNullFieldError.checkNotNull(
                statsCount, r'DeletePreview', 'statsCount'),
            waveformCount: BuiltValueNullFieldError.checkNotNull(
                waveformCount, r'DeletePreview', 'waveformCount'),
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'sessions';
        sessions.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'DeletePreview', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
