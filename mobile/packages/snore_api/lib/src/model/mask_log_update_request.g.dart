// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'mask_log_update_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const MaskLogUpdateRequestStyleEnum _$maskLogUpdateRequestStyleEnum_pillows =
    const MaskLogUpdateRequestStyleEnum._('pillows');
const MaskLogUpdateRequestStyleEnum _$maskLogUpdateRequestStyleEnum_nasal =
    const MaskLogUpdateRequestStyleEnum._('nasal');
const MaskLogUpdateRequestStyleEnum _$maskLogUpdateRequestStyleEnum_fullFace =
    const MaskLogUpdateRequestStyleEnum._('fullFace');

MaskLogUpdateRequestStyleEnum _$maskLogUpdateRequestStyleEnumValueOf(
    String name) {
  switch (name) {
    case 'pillows':
      return _$maskLogUpdateRequestStyleEnum_pillows;
    case 'nasal':
      return _$maskLogUpdateRequestStyleEnum_nasal;
    case 'fullFace':
      return _$maskLogUpdateRequestStyleEnum_fullFace;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<MaskLogUpdateRequestStyleEnum>
    _$maskLogUpdateRequestStyleEnumValues = BuiltSet<
        MaskLogUpdateRequestStyleEnum>(const <MaskLogUpdateRequestStyleEnum>[
  _$maskLogUpdateRequestStyleEnum_pillows,
  _$maskLogUpdateRequestStyleEnum_nasal,
  _$maskLogUpdateRequestStyleEnum_fullFace,
]);

Serializer<MaskLogUpdateRequestStyleEnum>
    _$maskLogUpdateRequestStyleEnumSerializer =
    _$MaskLogUpdateRequestStyleEnumSerializer();

class _$MaskLogUpdateRequestStyleEnumSerializer
    implements PrimitiveSerializer<MaskLogUpdateRequestStyleEnum> {
  static const Map<String, Object> _toWire = const <String, Object>{
    'pillows': 'pillows',
    'nasal': 'nasal',
    'fullFace': 'full_face',
  };
  static const Map<Object, String> _fromWire = const <Object, String>{
    'pillows': 'pillows',
    'nasal': 'nasal',
    'full_face': 'fullFace',
  };

  @override
  final Iterable<Type> types = const <Type>[MaskLogUpdateRequestStyleEnum];
  @override
  final String wireName = 'MaskLogUpdateRequestStyleEnum';

  @override
  Object serialize(
          Serializers serializers, MaskLogUpdateRequestStyleEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  MaskLogUpdateRequestStyleEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      MaskLogUpdateRequestStyleEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$MaskLogUpdateRequest extends MaskLogUpdateRequest {
  @override
  final String? brand;
  @override
  final String? model;
  @override
  final String? notes;
  @override
  final String? size;
  @override
  final Date? startDate;
  @override
  final MaskLogUpdateRequestStyleEnum? style;

  factory _$MaskLogUpdateRequest(
          [void Function(MaskLogUpdateRequestBuilder)? updates]) =>
      (MaskLogUpdateRequestBuilder()..update(updates))._build();

  _$MaskLogUpdateRequest._(
      {this.brand,
      this.model,
      this.notes,
      this.size,
      this.startDate,
      this.style})
      : super._();
  @override
  MaskLogUpdateRequest rebuild(
          void Function(MaskLogUpdateRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  MaskLogUpdateRequestBuilder toBuilder() =>
      MaskLogUpdateRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is MaskLogUpdateRequest &&
        brand == other.brand &&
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
    return (newBuiltValueToStringHelper(r'MaskLogUpdateRequest')
          ..add('brand', brand)
          ..add('model', model)
          ..add('notes', notes)
          ..add('size', size)
          ..add('startDate', startDate)
          ..add('style', style))
        .toString();
  }
}

class MaskLogUpdateRequestBuilder
    implements Builder<MaskLogUpdateRequest, MaskLogUpdateRequestBuilder> {
  _$MaskLogUpdateRequest? _$v;

  String? _brand;
  String? get brand => _$this._brand;
  set brand(String? brand) => _$this._brand = brand;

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

  MaskLogUpdateRequestStyleEnum? _style;
  MaskLogUpdateRequestStyleEnum? get style => _$this._style;
  set style(MaskLogUpdateRequestStyleEnum? style) => _$this._style = style;

  MaskLogUpdateRequestBuilder() {
    MaskLogUpdateRequest._defaults(this);
  }

  MaskLogUpdateRequestBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _brand = $v.brand;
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
  void replace(MaskLogUpdateRequest other) {
    _$v = other as _$MaskLogUpdateRequest;
  }

  @override
  void update(void Function(MaskLogUpdateRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  MaskLogUpdateRequest build() => _build();

  _$MaskLogUpdateRequest _build() {
    final _$result = _$v ??
        _$MaskLogUpdateRequest._(
          brand: brand,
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
