"""
Stop smartapi-python writing secrets to the console and logs/.

On a failed request the library logs its headers and parameters, which hold the API key,
session token and, at login, the password and one-time code.
"""
import logging

_CUT = ("Headers:", "Request:", "Params:", "password", "Authorization")


class _Redact(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        found = [message.find(mark) for mark in _CUT if mark in message]
        if found:
            record.msg, record.args = message[:min(found)] + "[request details removed]", None
        return True


def install() -> None:
    try:
        from logzero import logger
    except ImportError:          # Angel library not installed
        return
    if not any(isinstance(f, _Redact) for f in logger.filters):
        logger.addFilter(_Redact())
