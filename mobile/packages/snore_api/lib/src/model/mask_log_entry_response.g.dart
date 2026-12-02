// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'mask_log_entry_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$MaskLogEntryResponse extends MaskLogEntryResponse {
  @override
  final String? brand;
  @override
  final int id;
  @override
  final String? model;
  @override
  final String? notes;
  @override
  final String? size;
  @override
  final Date? startDate;
  @override
  final String? style;

  factory _$MaskLogEntryResponse(
          [void Function(MaskLogEntryResponseBuilder)? updates]) =>
      (MaskLogEntryResponseBuilder()..update(updates))._build();

  _$MaskLogEntryResponse._(
      {this.brand,
      required this.id,
      this.model,
      this.notes,
      this.size,
      this.startDate,
      this.style})
      : super._();
  @override
  MaskLogEntryResponse rebuild(
          void Function(MaskLogEntryResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  MaskLogEntryResponseBuilder toBuilder() =>
      MaskLogEntryResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is MaskLogEntryResponse &&
        brand == other.brand &&
        id == other.id &&
        model == other.model &&
        notes == other.notes &&
        size == other.size &&
        startDate == other.startDate &&
        style == other.style;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, brand.hashCode);
    _$hash = $jc(_$hash, id.hashCode);
    _$hash = $jc(_$hash, model.hashCode);
    _$hash = $jc(_$hash, notes.hashCode);
    _$hash = $jc(_$hash, size.hashCode);
    _$hash = $jc(_$hash, startDate.hashCode);
    _$hash = $jc(_$hash, style.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'MaskLogEntryResponse')
          ..add('brand', brand)
          ..add('id', id)
          ..add('model', model)
          ..add('notes', notes)
          ..add('size', size)
          ..add('startDate', startDate)
          ..add('style', style))
        .toString();
  }
}

class MaskLogEntryResponseBuilder
    implements Builder<MaskLogEntryResponse, MaskLogEntryResponseBuilder> {
  _$MaskLogEntryResponse? _$v;

  String? _brand;
  String? get brand => _$this._brand;
  set brand(String? brand) => _$this._brand = brand;

  int? _id;
  int? get id => _$this._id;
  set id(int? id) => _$this._id = id;

  String? _model;
  String? get model => _$this._model;
  set model(String? model) => _$this._model = model;

  String? _notes;
  String? get notes => _$this._notes;
  set notes(String? notes) => _$this._notes = notes;

  String? _size;
  String? get size => _$this._size;
  set size(String? size) => _$this._size = size;

  Date? _startDate;
  Date? get startDate => _$this._startDate;
  set startDate(Date? startDate) => _$this._startDate = startDate;

  String? _style;
  String? get style => _$this._style;
  set style(String? style) => _$this._style = style;

  MaskLogEntryResponseBuilder() {
    MaskLogEntryResponse._defaults(this);
  }

  MaskLogEntryResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _brand = $v.brand;
      _id = $v.id;
      _model = $v.model;
      _notes = $v.notes;
      _size = $v.size;
      _startDate = $v.startDate;
      _style = $v.style;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(MaskLogEntryResponse other) {
    _$v = other as _$MaskLogEntryResponse;
  }

  @override
  void update(void Function(MaskLogEntryResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  MaskLogEntryResponse build() => _build();

  _$MaskLogEntryResponse _build() {
    final _$result = _$v ??
        _$MaskLogEntryResponse._(
          brand: brand,
          id: BuiltValueNullFieldError.checkNotNull(
              id, r'MaskLogEntryResponse', 'id'),
          model: model,
          notes: notes,
          size: size,
          startDate: startDate,
          style: style,
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
