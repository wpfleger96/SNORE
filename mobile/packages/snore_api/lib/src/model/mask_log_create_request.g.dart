// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'mask_log_create_request.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

const MaskLogCreateRequestStyleEnum _$maskLogCreateRequestStyleEnum_pillows =
    const MaskLogCreateRequestStyleEnum._('pillows');
const MaskLogCreateRequestStyleEnum _$maskLogCreateRequestStyleEnum_nasal =
    const MaskLogCreateRequestStyleEnum._('nasal');
const MaskLogCreateRequestStyleEnum _$maskLogCreateRequestStyleEnum_fullFace =
    const MaskLogCreateRequestStyleEnum._('fullFace');

MaskLogCreateRequestStyleEnum _$maskLogCreateRequestStyleEnumValueOf(
    String name) {
  switch (name) {
    case 'pillows':
      return _$maskLogCreateRequestStyleEnum_pillows;
    case 'nasal':
      return _$maskLogCreateRequestStyleEnum_nasal;
    case 'fullFace':
      return _$maskLogCreateRequestStyleEnum_fullFace;
    default:
      throw ArgumentError(name);
  }
}

final BuiltSet<MaskLogCreateRequestStyleEnum>
    _$maskLogCreateRequestStyleEnumValues = BuiltSet<
        MaskLogCreateRequestStyleEnum>(const <MaskLogCreateRequestStyleEnum>[
  _$maskLogCreateRequestStyleEnum_pillows,
  _$maskLogCreateRequestStyleEnum_nasal,
  _$maskLogCreateRequestStyleEnum_fullFace,
]);

Serializer<MaskLogCreateRequestStyleEnum>
    _$maskLogCreateRequestStyleEnumSerializer =
    _$MaskLogCreateRequestStyleEnumSerializer();

class _$MaskLogCreateRequestStyleEnumSerializer
    implements PrimitiveSerializer<MaskLogCreateRequestStyleEnum> {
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
  final Iterable<Type> types = const <Type>[MaskLogCreateRequestStyleEnum];
  @override
  final String wireName = 'MaskLogCreateRequestStyleEnum';

  @override
  Object serialize(
          Serializers serializers, MaskLogCreateRequestStyleEnum object,
          {FullType specifiedType = FullType.unspecified}) =>
      _toWire[object.name] ?? object.name;

  @override
  MaskLogCreateRequestStyleEnum deserialize(
          Serializers serializers, Object serialized,
          {FullType specifiedType = FullType.unspecified}) =>
      MaskLogCreateRequestStyleEnum.valueOf(
          _fromWire[serialized] ?? (serialized is String ? serialized : ''));
}

class _$MaskLogCreateRequest extends MaskLogCreateRequest {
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
  final MaskLogCreateRequestStyleEnum? style;

  factory _$MaskLogCreateRequest(
          [void Function(MaskLogCreateRequestBuilder)? updates]) =>
      (MaskLogCreateRequestBuilder()..update(updates))._build();

  _$MaskLogCreateRequest._(
      {this.brand,
      this.model,
      this.notes,
      this.size,
      this.startDate,
      this.style})
      : super._();
  @override
  MaskLogCreateRequest rebuild(
          void Function(MaskLogCreateRequestBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  MaskLogCreateRequestBuilder toBuilder() =>
      MaskLogCreateRequestBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is MaskLogCreateRequest &&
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
    return (newBuiltValueToStringHelper(r'MaskLogCreateRequest')
          ..add('brand', brand)
          ..add('model', model)
          ..add('notes', notes)
          ..add('size', size)
          ..add('startDate', startDate)
          ..add('style', style))
        .toString();
  }
}

class MaskLogCreateRequestBuilder
    implements Builder<MaskLogCreateRequest, MaskLogCreateRequestBuilder> {
  _$MaskLogCreateRequest? _$v;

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

  MaskLogCreateRequestStyleEnum? _style;
  MaskLogCreateRequestStyleEnum? get style => _$this._style;
  set style(MaskLogCreateRequestStyleEnum? style) => _$this._style = style;

  MaskLogCreateRequestBuilder() {
    MaskLogCreateRequest._defaults(this);
  }

  MaskLogCreateRequestBuilder get _$this {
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
  void replace(MaskLogCreateRequest other) {
    _$v = other as _$MaskLogCreateRequest;
  }

  @override
  void update(void Function(MaskLogCreateRequestBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  MaskLogCreateRequest build() => _build();

  _$MaskLogCreateRequest _build() {
    final _$result = _$v ??
        _$MaskLogCreateRequest._(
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
