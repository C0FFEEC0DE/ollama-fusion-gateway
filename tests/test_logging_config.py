"""Tests for logging configuration."""

from __future__ import annotations

import logging

from ollama_fusion_gateway.logging_config import _JsonFormatter, configure_logging


def test_configure_logging_adds_handler() -> None:
    """When no StreamHandler exists, configure_logging adds one."""
    root = logging.getLogger()
    original_handlers = list(root.handlers)
    root.handlers = [h for h in root.handlers if not isinstance(h, logging.StreamHandler)]
    try:
        before = len([h for h in root.handlers if isinstance(h, logging.StreamHandler)])
        configure_logging(logging.DEBUG)
        after = len([h for h in root.handlers if isinstance(h, logging.StreamHandler)])
        assert after == before + 1
        assert root.level == logging.DEBUG
    finally:
        root.handlers = original_handlers


def test_configure_logging_idempotent() -> None:
    """Calling configure_logging twice should not duplicate handlers."""
    root = logging.getLogger()
    count_before = len([h for h in root.handlers if isinstance(h, logging.StreamHandler)])
    configure_logging(logging.WARNING)
    configure_logging(logging.INFO)
    count_after = len([h for h in root.handlers if isinstance(h, logging.StreamHandler)])
    assert count_after == count_before
    assert root.level == logging.INFO


def test_json_formatter_output() -> None:
    import json

    formatter = _JsonFormatter()
    record = logging.LogRecord(
        name="test", level=logging.INFO, pathname="", lineno=0, msg="hello", args=(), exc_info=None
    )
    record.custom_field = "extra"
    output = formatter.format(record)
    parsed = json.loads(output)
    assert parsed["message"] == "hello"
    assert parsed["custom_field"] == "extra"


def test_json_formatter_exception() -> None:
    import json
    import sys

    formatter = _JsonFormatter()
    try:
        raise ValueError("bad")
    except Exception:
        exc_info = sys.exc_info()
        record = logging.LogRecord(
            name="test",
            level=logging.ERROR,
            pathname="",
            lineno=0,
            msg="oops",
            args=(),
            exc_info=exc_info,
        )
    output = formatter.format(record)
    parsed = json.loads(output)
    assert "exception" in parsed
