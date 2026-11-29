// GENERATED CODE - DO NOT MODIFY BY HAND

part of 'connect_ticket_response.dart';

// **************************************************************************
// BuiltValueGenerator
// **************************************************************************

class _$ConnectTicketResponse extends ConnectTicketResponse {
  @override
  final String ticket;

  factory _$ConnectTicketResponse(
          [void Function(ConnectTicketResponseBuilder)? updates]) =>
      (ConnectTicketResponseBuilder()..update(updates))._build();

  _$ConnectTicketResponse._({required this.ticket}) : super._();
  @override
  ConnectTicketResponse rebuild(
          void Function(ConnectTicketResponseBuilder) updates) =>
      (toBuilder()..update(updates)).build();

  @override
  ConnectTicketResponseBuilder toBuilder() =>
      ConnectTicketResponseBuilder()..replace(this);

  @override
  bool operator ==(Object other) {
    if (identical(other, this)) return true;
    return other is ConnectTicketResponse && ticket == other.ticket;
  }

  @override
  int get hashCode {
    var _$hash = 0;
    _$hash = $jc(_$hash, ticket.hashCode);
    _$hash = $jf(_$hash);
    return _$hash;
  }

  @override
  String toString() {
    return (newBuiltValueToStringHelper(r'ConnectTicketResponse')
          ..add('ticket', ticket))
        .toString();
  }
}

class ConnectTicketResponseBuilder
    implements Builder<ConnectTicketResponse, ConnectTicketResponseBuilder> {
  _$ConnectTicketResponse? _$v;

  String? _ticket;
  String? get ticket => _$this._ticket;
  set ticket(String? ticket) => _$this._ticket = ticket;

  ConnectTicketResponseBuilder() {
    ConnectTicketResponse._defaults(this);
  }

  ConnectTicketResponseBuilder get _$this {
    final $v = _$v;
    if ($v != null) {
      _ticket = $v.ticket;
      _$v = null;
    }
    return this;
  }

  @override
  void replace(ConnectTicketResponse other) {
    _$v = other as _$ConnectTicketResponse;
  }

  @override
  void update(void Function(ConnectTicketResponseBuilder)? updates) {
    if (updates != null) updates(this);
  }

  @override
  ConnectTicketResponse build() => _build();

  _$ConnectTicketResponse _build() {
    final _$result = _$v ??
        _$ConnectTicketResponse._(
          ticket: BuiltValueNullFieldError.checkNotNull(
              ticket, r'ConnectTicketResponse', 'ticket'),
        );
    replace(_$result);
    return _$result;
  }
}

// ignore_for_file: deprecated_member_use_from_same_package,type=lint
