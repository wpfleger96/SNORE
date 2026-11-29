// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'rx_all_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$RxAllResponse extends RxAllResponse {
  @override
  final int? bestIndex;
  @override
  final RxChangesResponse changes;
  @override
  final RxPeriodResponse? current;
  @override
  final BuiltList<RxPeriodResponse> history;
  @override
  final int? worstIndex;

  factory _$RxAllResponse([void Function(RxAllResponseBuilder)? updates]) =>
      (RxAllResponseBuilder()..update(updates))._build();

  _$RxAllResponse._(
      {this.bestIndex,
      required this.changes,
      this.current,
      required this.history,
      this.worstIndex})
      : super._();
  @override
  RxAllResponse rebuild(void Function(RxAllResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  RxAllResponseBuilder toBuilder() => RxAllResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is RxAllResponse &&
        bestIndex == other.bestIndex &&
        changes == other.changes &&
        current == other.current &&
        history == other.history &&
        worstIndex == other.worstIndex;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, bestIndex.hashCode);
    _$hash = $jc(_$hash, changes.hashCode);
    _$hash = $jc(_$hash, current.hashCode);
    _$hash = $jc(_$hash, history.hashCode);
    _$hash = $jc(_$hash, worstIndex.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'RxAllResponse')
          ..add('bestIndex', bestIndex)
          ..add('changes', changes)
          ..add('current', current)
          ..add('history', history)
          ..add('worstIndex', worstIndex))
        .toString();
  }
}

class RxAllResponseBuilder
    implements Builder<RxAllResponse, RxAllResponseBuilder> {
  _$RxAllResponse? _$v;

  int? _bestIndex;
  int? get bestIndex => _$this._bestIndex;
  set bestIndex(int? bestIndex) => _$this._bestIndex = bestIndex;

  RxChangesResponseBuilder? _changes;
  RxChangesResponseBuilder get changes =>
      _$this._changes ??= RxChangesResponseBuilder();
  set changes(RxChangesResponseBuilder? changes) => _$this._changes = changes;

  RxPeriodResponseBuilder? _current;
  RxPeriodResponseBuilder get current =>
      _$this._current ??= RxPeriodResponseBuilder();
  set current(RxPeriodResponseBuilder? current) => _$this._current = current;

  ListBuilder<RxPeriodResponse>? _history;
  ListBuilder<RxPeriodResponse> get history =>
      _$this._history ??= ListBuilder<RxPeriodResponse>();
  set history(ListBuilder<RxPeriodResponse>? history) =>
      _$this._history = history;

  int? _worstIndex;
  int? get worstIndex => _$this._worstIndex;
  set worstIndex(int? worstIndex) => _$this._worstIndex = worstIndex;

  RxAllResponseBuilder() {
    RxAllResponse._defaults(this);
  }

  RxAllResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _bestIndex = $v.bestIndex;
      _changes = $v.changes.toBuilder();
      _current = $v.current?.toBuilder();
      _history = $v.history.toBuilder();
      _worstIndex = $v.worstIndex;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(RxAllResponse other) {
    _$v = other as _$RxAllResponse;
  }

  @override
  void update(void Function(RxAllResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  RxAllResponse build() => _build();

  _$RxAllResponse _build() {
    _$RxAllResponse _$result;
    try {
      _$result = _$v ??
          _$RxAllResponse._(
            bestIndex: bestIndex,
            changes: changes.build(),
            current: _current?.build(),
            history: history.build(),
            worstIndex: worstIndex,
          );
    } catch (_) {
      late String _$failedField;
      try {
        _$failedField = 'changes';
        changes.build();
        _$failedField = 'current';
        _current?.build();
        _$failedField = 'history';
        history.build();
      } catch (e) {
        throw BuiltValueNestedFieldError(
            r'RxAllResponse', _$failedField, e.toString());
      }
      rethrow;
    }
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
