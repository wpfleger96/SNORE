"""File log levels: quiet by default, verbose only on request."""

import io
import logging

import pytest

from snore import logging_config
from snore.logging_config import _build_logging_config


def test_default_file_log_info_noisy_libraries_warning() -> None:
    config = _build_logging_config()
    assert config["handlers"]["file"]["level"] == "INFO"
    assert config["loggers"]["aiosqlite"]["level"] == "WARNING"
    assert config["loggers"]["httpcore"]["level"] == "WARNING"


def test_verbose_file_log_debug() -> None:
    assert _build_logging_config(verbose=True)["handlers"]["file"]["level"] == "DEBUG"


def test_non_terminal_console_keeps_long_record_on_one_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Container stderr isn't a terminal; a record must stay one log line."""
    from snore.cli.display import err_console

    monkeypatch.setattr(type(err_console), "is_terminal", property(lambda _: False))
    monkeypatch.setattr(logging_config, "_logging_configured", False)
    monkeypatch.setattr(logging.config, "dictConfig", lambda _: None)
    root = logging.getLogger()
    before = list(root.handlers)
    try:
        logging_config.setup_logging(show_time=False)
        (handler,) = [h for h in root.handlers if h not in before]
        assert isinstance(handler, logging.StreamHandler)
        stream = io.StringIO()
        handler.setStream(stream)
        logging.getLogger("snore.api.routers.auth").warning(
            "auth_failure outcome=%s client_ip=%s",
            "reused_pending_token",
            "2001:0db8:85a3:0000:0000:8a2e:0370:7334",
        )
        assert stream.getvalue().count("\n") == 1
        assert "client_ip=2001:0db8:85a3:0000:0000:8a2e:0370:7334" in stream.getvalue()
    finally:
        for h in root.handlers[:]:
            if h not in before:
                root.removeHandler(h)
