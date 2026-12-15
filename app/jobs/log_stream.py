"""Throttled text stream for the worker's job log.
"""


from typing import Any


class ThrottledProgressStream:
    """Text stream wrapper for the job log that rate-limits carriage-return
    progress-bar redraws (ultralytics redraws ~10x/second with '\\r'), so a
    long run doesn't bloat train.log. Complete lines pass straight through;
    an in-progress '\\r' redraw is written at most once per ``interval``.
    """

    def __init__(self, raw: Any, interval: float = 2.0) -> None:
        self._raw = raw
        self._interval = interval
        self._pending = ""
        self._last = 0.0

    def write(self, s: str) -> int:
        import time
        if "\r" not in s and not self._pending:
            self._raw.write(s)
            return len(s)
        text = self._pending + s
        if "\n" in text:
            head, _, tail = text.rpartition("\n")
            self._raw.write(head + "\n")
            text = tail
        self._pending = text
        now = time.monotonic()
        if text and now - self._last >= self._interval:
            self._raw.write(text if text.startswith("\r") else "\r" + text)
            self._raw.flush()
            self._pending = ""
            self._last = now
        return len(s)

    def flush(self) -> None:
        self._raw.flush()

    def isatty(self) -> bool:
        return False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)
