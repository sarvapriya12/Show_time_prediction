"""JSON logging to stdout: one JSON object per line, never to a file."""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone

# attributes every LogRecord has; anything else was passed via `extra=`
_STANDARD = set(vars(logging.LogRecord("", 0, "", 0, "", (), None))) | {"message", "asctime", "taskName", "color_message"}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        payload.update({k: v for k, v in record.__dict__.items() if k not in _STANDARD})
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class StdoutHandler(logging.StreamHandler):
    """Always writes to the *current* sys.stdout (so redirection and tests work)."""

    def __init__(self):
        super().__init__(sys.stdout)

    @property
    def stream(self):
        return sys.stdout

    @stream.setter
    def stream(self, _value):
        pass


def get_json_logger(name: str = "showtime-api", level: int = logging.INFO) -> logging.Logger:
    """A logger with a single stdout handler that prints JSON lines."""
    logger = logging.getLogger(name)
    if not any(isinstance(h.formatter, JsonFormatter) for h in logger.handlers):
        handler = StdoutHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


# dictConfig for uvicorn (`--log-config app/log_config.json`): server, error and access logs become JSON lines on stdout.
# app/log_config.json is this dict written as JSON (tests/test_api.py checks they stay equal).
_UVICORN_LOGGER = {"handlers": ["stdout_json"], "level": "INFO", "propagate": False}
LOG_CONFIG = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {"json": {"()": "showtime.logging_utils.JsonFormatter"}},
    "handlers": {"stdout_json": {"class": "showtime.logging_utils.StdoutHandler", "formatter": "json"}},
    "loggers": {
        "uvicorn": dict(_UVICORN_LOGGER),
        "uvicorn.error": dict(_UVICORN_LOGGER),
        "uvicorn.access": dict(_UVICORN_LOGGER),
    },
}
