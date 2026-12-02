// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'breath_trends_session_validation.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$BreathTrendsSessionValidation extends BreathTrendsSessionValidation {
  @override
  final BuiltMap<String, ChannelComparison>? channels;
  @override
  final String date;
  @override
  final num durationHours;
  @override
  final int? nBreaths;
  @override
  final String parserVersion;
  @override
  final int sessionId;
  @override
  final String? skippedReason;

  factory _$BreathTrendsSessionValidation(
          [void Function(BreathTrendsSessionValidationBuilder)? updates]) =>
      (BreathTrendsSessionValidationBuilder()..update(updates))._build();

  _$BreathTrendsSessionValidation._(
      {this.channels,
      required this.date,
      required this.durationHours,
      this.nBreaths,
      required this.parserVersion,
      required this.sessionId,
      this.skippedReason})
      : super._();
  @override
  BreathTrendsSessionValidation rebuild(
          void Function(BreathTrendsSessionValidationBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  BreathTrendsSessionValidationBuilder toBuilder() =>
      BreathTrendsSessionValidationBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is BreathTrendsSessionValidation &&
        channels == other.channels &&
        date == other.date &&
        durationHours == other.durationHours &&
        nBreaths == other.nBreaths &&
        parserVersion == other.parserVersion &&
        sessionId == other.sessionId &&
        skippedReason == other.skippedReason;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, channels.hashCode);
    _$hash = $jc(_$hash, date.hashCode);
    _$hash = $jc(_$hash, durationHours.hashCode);
    _$hash = $jc(_$hash, nBreaths.hashCode);
    _$hash = $jc(_$hash, parserVersion.hashCode);
    _$hash = $jc(_$hash, sessionId.hashCode);
    _$hash = $jc(_$hash, skippedReason.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'BreathTrendsSessionValidation')
          ..add('channels', channels)
          ..add('date', date)
          ..add('durationHours', durationHours)
          ..add('nBreaths', nBreaths)
          ..add('parserVersion', parserVersion)
          ..add('sessionId', sessionId)
          ..add('skippedReason', skippedReason))
        .toString();
  }
}

class BreathTrendsSessionValidationBuilder
    implements
        Builder<BreathTrendsSessionValidation,
            BreathTrendsSessionValidationBuilder> {
  _$BreathTrendsSessionValidation? _$v;

  MapBuilder<String, ChannelComparison>? _channels;
  MapBuilder<String, ChannelComparison> get channels =>
      _$this._channels ??= MapBuilder<String, ChannelComparison>();
  set channels(MapBuilder<String, ChannelComparison>? channels) =>
      _$this._channels = channels;

  String? _date;
  String? get date => _$this._date;
  set date(String? date) => _$this._date = date;

  num? _durationHours;
  num? get durationHours => _$this._durationHours;
  set durationHours(num? durationHours) =>
      _$this._durationHours = durationHours;

  int? _nBreaths;
  int? get nBreaths => _$this._nBreaths;
  set nBreaths(int? nBreaths) => _$this._nBreaths = nBreaths;

  String? _parserVersion;
  String? get parserVersion => _$this._parserVersion;
  set parserVersion(String? parserVersion) =>
      _$this._parserVersion = parserVersion;

  int? _sessionId;
  int? get sessionId => _$this._sessionId;
  set sessionId(int? sessionId) => _$this._sessionId = sessionId;

  String? _skippedReason;
  String? get skippedReason => _$this._skippedReason;
  set skippedReason(String? skippedReason) =>
      _$this._skippedReason = skippedReason;

  BreathTrendsSessionValidationBuilder() {
    BreathTrendsSessionValidation._defaults(this);
  }

  BreathTrendsSessionValidationBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _channels = $v.channels?.toBuilder();
      _date = $v.date;
      _durationHours = $v.durationHours;
      _nBreaths = $v.nBreaths;
      _parserVersion = $v.parserVersion;
      _sessionId = $v.sessionId;
      _skippedReason = $v.skippedReason;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(BreathTrendsSessionValidation other) {
    _$v = other as _$BreathTrendsSessionValidation;
  }

  @override
  void update(void Function(BreathTrendsSessionValidationBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  BreathTrendsSessionValidation build() => _build();

  _$BreathTrendsSessionValidation _build() {
    _$BreathTrendsSessionValidation _$result;
    try {
      _$result = _$v ??
          _$BreathTrendsSessionValidation._(
            channels: _channels?.build(),
            date: BuiltValueNullFieldError.checkNotNull(
                date, r'BreathTrendsSessionValidation', 'date'),
            durationHours: BuiltValueNullFieldError.checkNotNull(durationHours,
                r'BreathTrendsSessionValidation', 'durationHours'),
            nBreaths: nBreaths,
            parserVersion: BuiltValueNullFieldError.checkNotNull(parserVersion,
                r'BreathTrendsSessionValidation', 'parserVersion'),
            sessionId: BuiltValueNullFieldError.checkNotNull(
                sessionId, r'BreathTrendsSessionValidation', 'sessionId'),
            skippedReason: skippedReason,
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'channels';
        _channels?.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'BreathTrendsSessionValidation', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
