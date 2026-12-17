"""Raw-mode keyboard capture for voice mode (C1 / C2).

Voice mode blocks inside the audio recording loop, so stdin is free: this
module turns a single keypress into a small action token while the mic is
listening.

Design notes
------------
* **No background thread.** The recording loop already polls every
  ``chunk_time_s`` (0.1 s), so a non-blocking :meth:`KeyListener.poll` called
  from that loop gives <=100 ms latency without a thread, an ``Event`` or a
  ``wait()``.
* **Per-turn lifetime.** The listener is opened and closed around a single
  ``listen_and_transcribe`` call, so the terminal is only in raw mode while
  the mic is listening. Raw mode is released *before* the caller reads a
  typed line with ``input()``, otherwise this listener would swallow the
  characters the user types.
* **Injectable source.** Both platform backends sit behind a tiny
  ``start``/``stop``/``read_key`` interface so tests can drive the listener
  without a real terminal.

See ``PLAN-voice-keyboard-text.md`` for the full design.
"""

from __future__ import annotations

import os
import sys

__all__ = ["KeyListener", "supports_raw_keys", "keyboard_hint"]

# A lone ESC is also the first byte of an arrow-key sequence (``\x1b[A``).
# Single-character reads cannot tell them apart, so ESC is never mapped.
_ESC = "\x1b"


def _normalize_key(key: str | None) -> str:
    """Return a single lower-case character, or ``""`` when the key is off.

    Only single-character keys are supported; anything else (``None``, ``""``
    or a longer string) disables that key.
    """
    if not key:
        return ""
    key = str(key)
    if len(key) != 1:
        return ""
    return key.lower()


def keyboard_hint(switch_key: str = "t", insert_key: str = "i") -> str:
    """Build the listening hint for the C1/C2 keys ("" when both are off).

    A key whose value is ``""`` is omitted, so a disabled key is never
    advertised. Lives here (not in ``src.audio_wrapper``) so the session
    banner can use it without importing the audio stack.
    """
    parts = []
    if switch_key:
        parts.append(f"[{switch_key}] type")
    if insert_key:
        parts.append(f"[{insert_key}] edit")
    return " · ".join(parts)


def keyboard_hint(switch_key: str = "t", insert_key: str = "i") -> str:
    """Build the listening hint for the C1/C2 keys ("" when both are off).

    A key whose value is ``""`` is omitted, so a disabled key is never
    advertised. Lives here (not in ``src.audio_wrapper``) so the session
    banner can use it without importing the audio stack.
    """
    parts = []
    if switch_key:
        parts.append(f"[{switch_key}] type")
    if insert_key:
        parts.append(f"[{insert_key}] edit")
    return " · ".join(parts)


class _RawKeySource:
    """Minimal raw-key backend interface (also the test seam)."""

    def start(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def stop(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def read_key(self) -> str | None:  # pragma: no cover - interface
        raise NotImplementedError


class _PosixRawKeySource(_RawKeySource):
    """``termios`` + ``tty.setcbreak`` backend (Linux / macOS)."""

    def __init__(self, stdin=None):
        self._stdin = stdin if stdin is not None else sys.stdin
        self._fd: int | None = None
        self._saved: list | None = None

    def start(self) -> None:
        import termios
        import tty

        self._fd = self._stdin.fileno()
        self._saved = termios.tcgetattr(self._fd)
        tty.setcbreak(self._fd)

    def stop(self) -> None:
        if self._saved is not None and self._fd is not None:
            import termios

            termios.tcsetattr(self._fd, termios.TCSADRAIN, self._saved)
        self._saved = None

    def read_key(self) -> str | None:
        import select

        if self._fd is None:
            return None
        ready, _, _ = select.select([self._fd], [], [], 0)
        if not ready:
            return None
        data = os.read(self._fd, 1)
        if not data:
            return None
        return data.decode("utf-8", errors="ignore")


class _WindowsRawKeySource(_RawKeySource):
    """``msvcrt`` backend (Windows). No raw mode to set or restore."""

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    def read_key(self) -> str | None:
        import msvcrt

        if msvcrt.kbhit():
            return msvcrt.getwch()
        return None


def supports_raw_keys(stdin=None) -> bool:
    """True when ``stdin`` is a terminal that can be put in raw mode.

    ``False`` for piped input and for ``pythonw.exe``, where the feature is
    unavailable and voice mode must behave as before.
    """
    stream = stdin if stdin is not None else sys.stdin
    isatty = getattr(stream, "isatty", None)
    try:
        return bool(callable(isatty) and isatty())
    except Exception:  # noqa: BLE001 - a broken stream means "no raw keys"
        return False


def _make_source(stdin=None) -> _RawKeySource | None:
    """Build the platform backend, or ``None`` when keys cannot be read.

    ``None`` means "feature unavailable": stdin is not a TTY (piped input,
    ``pythonw.exe``) or the platform module is missing. The caller then
    degrades to today's behavior.
    """
    stream = stdin if stdin is not None else sys.stdin
    if not supports_raw_keys(stream):
        return None

    if os.name == "nt":
        return _WindowsRawKeySource()
    return _PosixRawKeySource(stream)


class KeyListener:
    """Map a keypress to ``"switch"`` (C1) or ``"insert"`` (C2).

    Parameters
    ----------
    switch_key:
        Key that discards the recording and types the whole prompt.
    insert_key:
        Key that finishes the recording and lets the user replace/extend the
        transcript.
    source:
        Test seam: a prebuilt ``_RawKeySource``. When given, no platform
        backend is created and ``stdin`` is ignored.
    stdin:
        Test seam: the stream whose TTY-ness decides whether the listener can
        start.

    Both keys are case-insensitive single characters; ``""`` or a longer
    string disables that key. :attr:`started` is ``False`` when stdin is not
    a TTY or raw mode could not be enabled; :meth:`poll` then always returns
    ``None``.
    """

    def __init__(self, switch_key: str = "t", insert_key: str = "i",
                 source: _RawKeySource | None = None, stdin=None):
        self._switch = _normalize_key(switch_key)
        self._insert = _normalize_key(insert_key)
        self._source = source
        self._stdin = stdin
        self.started = False

    # ------------------------------------------------------------- accessors

    @property
    def switch_key(self) -> str:
        """The configured C1 key (``""`` when disabled)."""
        return self._switch

    @property
    def insert_key(self) -> str:
        """The configured C2 key (``""`` when disabled)."""
        return self._insert

    # ------------------------------------------------------- context manager

    def __enter__(self) -> "KeyListener":
        self.start()
        return self

    def __exit__(self, *exc_info) -> bool:
        self.close()
        return False

    # ---------------------------------------------------------------- control

    def start(self) -> None:
        """Enter raw mode. Never raises: a failure leaves ``started`` False."""
        if self._source is None:
            self._source = _make_source(self._stdin)
        if self._source is None:
            self.started = False
            return
        try:
            self._source.start()
        except Exception:  # noqa: BLE001 - degrade to "no raw keys"
            self.started = False
            return
        self.started = True

    def close(self) -> None:
        """Restore the terminal. Safe to call twice and on a failed start."""
        if self._source is not None:
            try:
                self._source.stop()
            except Exception:  # noqa: BLE001 - restoring must never raise
                pass
        self.started = False

    # ------------------------------------------------------------------ input

    def poll(self) -> str | None:
        """Return ``"switch"`` / ``"insert"`` for a pending key, else ``None``.

        Non-blocking: at most one character is consumed per call.
        """
        if not self.started or self._source is None:
            return None
        try:
            key = self._source.read_key()
        except Exception:  # noqa: BLE001 - a broken source must not kill a turn
            return None
        if key is None:
            return None
        return self._map(key)

    def _map(self, key: str) -> str | None:
        if key == _ESC:
            return None
        lowered = key.lower()
        if self._switch and lowered == self._switch:
            return "switch"
        if self._insert and lowered == self._insert:
            return "insert"
        return None
