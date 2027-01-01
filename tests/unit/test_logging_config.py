"""File log levels: quiet by default, verbose only on request."""

from snore.logging_config import _build_logging_config


def test_default_file_log_info_noisy_libraries_warning() -> None:
    config = _build_logging_config()
    assert config["handlers"]["file"]["level"] == "INFO"
    assert config["loggers"]["aiosqlite"]["level"] == "WARNING"
    assert config["loggers"]["httpcore"]["level"] == "WARNING"


def test_verbose_file_log_debug() -> None:
    assert _build_logging_config(verbose=True)["handlers"]["file"]["level"] == "DEBUG"
