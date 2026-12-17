"""Unit tests for src.keyboard_listener (Task 1 of the voice keyboard plan).

No real terminal is needed: a fake ``_RawKeySource`` drives the listener.
"""

import io
import os

import pytest

from src import keyboard_listener as kl
from src.keyboard_listener import KeyListener


class FakeSource:
    """Scripted key source: records start/stop, serves queued characters."""

    def __init__(self, keys=(), fail_start=False, fail_read=False):
        self.keys = list(keys)
        self.fail_start = fail_start
        self.fail_read = fail_read
        self.started = 0
        self.stopped = 0
        self.reads = 0

    def start(self):
        if self.fail_start:
            raise OSError("no raw mode")
        self.started += 1

    def stop(self):
        self.stopped += 1

    def read_key(self):
        self.reads += 1
        if self.fail_read:
            raise OSError("stdin gone")
        if self.keys:
            return self.keys.pop(0)
        return None


class FakeTty:
    """Stands in for sys.stdin: only ``isatty`` and ``fileno`` matter."""

    def __init__(self, isatty=True):
        self._isatty = isatty

    def isatty(self):
        return self._isatty

    def fileno(self):
        return 0


# --------------------------------------------------------------- key mapping


def test_switch_key_returns_switch():
    src = FakeSource(keys=["t"])
    with KeyListener(source=src) as listener:
        assert listener.poll() == "switch"


def test_insert_key_returns_insert():
    src = FakeSource(keys=["i"])
    with KeyListener(source=src) as listener:
        assert listener.poll() == "insert"


def test_mapping_is_case_insensitive():
    src = FakeSource(keys=["T", "I"])
    with KeyListener(source=src) as listener:
        assert listener.poll() == "switch"
        assert listener.poll() == "insert"


def test_other_keys_are_ignored():
    src = FakeSource(keys=["x", " ", "\n", "3"])
    with KeyListener(source=src) as listener:
        assert [listener.poll() for _ in range(4)] == [None] * 4


def test_escape_is_ignored():
    """A lone ESC is also the start of an arrow key: never mapped."""
    src = FakeSource(keys=["\x1b"])
    with KeyListener(source=src) as listener:
        assert listener.poll() is None


def test_no_pending_key_returns_none():
    src = FakeSource()
    with KeyListener(source=src) as listener:
        assert listener.poll() is None
        assert listener.poll() is None


def test_custom_keys_and_disabled_key():
    src = FakeSource(keys=["s", "t"])
    with KeyListener(switch_key="s", insert_key="", source=src) as listener:
        assert listener.poll() == "switch"
        # "t" is no longer the switch key and insert is disabled.
        assert listener.poll() is None


def test_multi_char_key_is_disabled():
    src = FakeSource(keys=["t"])
    with KeyListener(switch_key="tt", insert_key="i", source=src) as listener:
        assert listener.poll() is None


# ------------------------------------------------------------ lifecycle


def test_context_manager_starts_and_stops_source():
    src = FakeSource()
    with KeyListener(source=src) as listener:
        assert listener.started is True
        assert src.started == 1
    assert listener.started is False
    assert src.stopped == 1


def test_close_is_idempotent():
    src = FakeSource()
    listener = KeyListener(source=src)
    listener.start()
    listener.close()
    listener.close()
    assert src.stopped == 2  # stop is called, but never raises
    assert listener.started is False


def test_poll_before_start_returns_none():
    src = FakeSource(keys=["t"])
    listener = KeyListener(source=src)
    assert listener.poll() is None
    assert src.reads == 0


def test_poll_after_close_returns_none():
    src = FakeSource(keys=["t"])
    listener = KeyListener(source=src)
    listener.start()
    listener.close()
    assert listener.poll() is None


def test_start_failure_degrades_gracefully():
    src = FakeSource(keys=["t"], fail_start=True)
    listener = KeyListener(source=src)
    listener.start()
    assert listener.started is False
    assert listener.poll() is None


def test_read_failure_does_not_raise():
    src = FakeSource(fail_read=True)
    with KeyListener(source=src) as listener:
        assert listener.poll() is None


def test_stop_failure_does_not_raise():
    class BadStop(FakeSource):
        def stop(self):
            raise OSError("cannot restore")

    listener = KeyListener(source=BadStop())
    listener.start()
    listener.close()  # must not raise
    assert listener.started is False


# --------------------------------------------------------- backend selection


def test_non_tty_stdin_does_not_start():
    listener = KeyListener(stdin=FakeTty(isatty=False))
    listener.start()
    assert listener.started is False
    assert listener.poll() is None


def test_supports_raw_keys_true_for_tty():
    assert kl.supports_raw_keys(FakeTty(isatty=True)) is True


def test_supports_raw_keys_false_for_pipe():
    assert kl.supports_raw_keys(io.StringIO()) is False


def test_supports_raw_keys_false_when_isatty_raises():
    class Broken:
        def isatty(self):
            raise ValueError("closed")

    assert kl.supports_raw_keys(Broken()) is False


def test_supports_raw_keys_false_without_isatty():
    assert kl.supports_raw_keys(object()) is False


def test_broken_isatty_does_not_start():
    class Broken:
        def isatty(self):
            raise ValueError("closed")

    listener = KeyListener(stdin=Broken())
    listener.start()
    assert listener.started is False


def test_posix_backend_selected_on_posix(monkeypatch):
    monkeypatch.setattr(kl.os, "name", "posix")
    src = kl._make_source(FakeTty(isatty=True))
    assert isinstance(src, kl._PosixRawKeySource)


def test_windows_backend_selected_on_windows(monkeypatch):
    monkeypatch.setattr(kl.os, "name", "nt")
    src = kl._make_source(FakeTty(isatty=True))
    assert isinstance(src, kl._WindowsRawKeySource)


def test_posix_source_sets_and_restores_cbreak(monkeypatch):
    """The POSIX backend must call tcsetattr with the saved attributes."""
    import termios
    import tty

    calls = {"setcbreak": [], "tcsetattr": []}
    monkeypatch.setattr(tty, "setcbreak", lambda fd: calls["setcbreak"].append(fd))
    monkeypatch.setattr(termios, "tcgetattr", lambda fd: ["saved-attrs"])
    monkeypatch.setattr(
        termios, "tcsetattr",
        lambda fd, when, attrs: calls["tcsetattr"].append((fd, when, attrs)),
    )

    src = kl._PosixRawKeySource(FakeTty(isatty=True))
    src.start()
    src.stop()

    assert calls["setcbreak"] == [0]
    assert calls["tcsetattr"] == [(0, termios.TCSADRAIN, ["saved-attrs"])]


def test_posix_source_reads_one_char_when_ready(monkeypatch):
    import select

    monkeypatch.setattr(select, "select", lambda r, w, x, t: (r, [], []))
    monkeypatch.setattr(kl.os, "read", lambda fd, n: b"t")

    src = kl._PosixRawKeySource(FakeTty(isatty=True))
    src._fd = 0
    assert src.read_key() == "t"


def test_posix_source_returns_none_when_not_ready(monkeypatch):
    import select

    monkeypatch.setattr(select, "select", lambda r, w, x, t: ([], [], []))

    src = kl._PosixRawKeySource(FakeTty(isatty=True))
    src._fd = 0
    assert src.read_key() is None


def test_posix_source_returns_none_on_eof(monkeypatch):
    import select

    monkeypatch.setattr(select, "select", lambda r, w, x, t: ([0], [], []))
    monkeypatch.setattr(kl.os, "read", lambda fd, n: b"")

    src = kl._PosixRawKeySource(FakeTty(isatty=True))
    src._fd = 0
    assert src.read_key() is None


def test_windows_source_uses_msvcrt(monkeypatch):
    import sys
    import types

    fake = types.ModuleType("msvcrt")
    fake.kbhit = lambda: True
    fake.getwch = lambda: "i"
    monkeypatch.setitem(sys.modules, "msvcrt", fake)

    src = kl._WindowsRawKeySource()
    src.start()
    assert src.read_key() == "i"
    src.stop()


def test_windows_source_returns_none_without_key(monkeypatch):
    import sys
    import types

    fake = types.ModuleType("msvcrt")
    fake.kbhit = lambda: False
    monkeypatch.setitem(sys.modules, "msvcrt", fake)

    src = kl._WindowsRawKeySource()
    assert src.read_key() is None


# ------------------------------------------------------------- normalisation


@pytest.mark.parametrize("raw,expected", [
    ("t", "t"),
    ("T", "t"),
    ("", ""),
    (None, ""),
    ("tt", ""),
])
def test_normalize_key(raw, expected):
    assert kl._normalize_key(raw) == expected


def test_default_keys_are_t_and_i():
    listener = KeyListener(source=FakeSource())
    assert listener._switch == "t" and listener._insert == "i"


def test_real_stdin_is_not_a_tty_under_pytest():
    """Under pytest stdin is usually captured, so the feature stays off."""
    listener = KeyListener(stdin=io.StringIO())
    listener.start()
    assert listener.started is False


def test_make_source_returns_none_for_non_tty():
    assert kl._make_source(io.StringIO()) is None


def test_os_name_posix_default_backend():
    """Sanity: on this Linux runner the real backend is the POSIX one."""
    if os.name != "posix":
        pytest.skip("POSIX-only assertion")
    assert isinstance(kl._make_source(FakeTty(isatty=True)), kl._PosixRawKeySource)
