"""Tests for the C1/C2 voice keyboard flows (Task 2 of the voice plan).

Covers the ``should_abort`` hook in ``capture_speech`` and the
``key_listener`` handling in ``SpeechDetector.listen_and_transcribe``.
No real terminal and no real audio are used.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from tests.conftest import FakeDevice, FakeStream, require_import

require_import("sounddevice", "faster_whisper")

import src.audio_wrapper as aw  # noqa: E402
from src.audio_wrapper import capture_speech, read_text_line  # noqa: E402


class _Clock:
    def __init__(self, step=0.0):
        self.t = 0.0
        self.step = step

    def __call__(self):
        self.t += self.step
        return self.t


def _silent(n):
    return np.zeros(n, dtype=np.int16)


def _loud(n):
    return np.full(n, 5000, dtype=np.int16)


class FakeListener:
    """Stand-in for KeyListener: scripted poll() results, records lifecycle."""

    def __init__(self, actions=(), started=True):
        self.actions = list(actions)
        self.started = started
        self.entered = 0
        self.exited = 0
        self.polls = 0

    def __enter__(self):
        self.entered += 1
        return self

    def __exit__(self, *exc):
        self.exited += 1
        return False

    def poll(self):
        self.polls += 1
        if self.actions:
            return self.actions.pop(0)
        return None


def _fake_detector(audio=None, text="spoken text"):
    """A ``SpeechDetector`` double: no audio, no model, no stream.

    ``listen`` mimics ``capture_speech`` closely enough for the flows: it
    honours ``should_abort`` and returns the configured audio.
    """
    listen_calls = []
    transcribe_calls = []

    def fake_listen(silence_timeout_s=None, samplerate=None, should_abort=None,
                    hint="", **kw):
        listen_calls.append({"should_abort": should_abort, "hint": hint})
        if should_abort is not None and should_abort():
            return np.empty(0, dtype=np.int16)
        return _loud(4) if audio is None else audio

    def fake_transcribe(buf):
        transcribe_calls.append(buf)
        return text

    return SimpleNamespace(
        listen=fake_listen,
        transcribe=fake_transcribe,
        listen_calls=listen_calls,
        transcribe_calls=transcribe_calls,
    )


def _call(detector, listener=None, silence_timeout_s=0.2):
    return aw.SpeechDetector.listen_and_transcribe(
        detector, silence_timeout_s, samplerate=8000, key_listener=listener
    )


# ------------------------------------------------------- capture_speech abort


def test_capture_abort_returns_empty_array():
    stream = FakeStream([_loud(4)] * 100)
    calls = {"n": 0}

    def should_abort():
        calls["n"] += 1
        return calls["n"] >= 2  # abort on the second chunk

    audio = capture_speech(
        threshold=100.0, device_index=0, chunk_time_s=0.1,
        silence_timeout_s=100.0, stream_factory=lambda **kw: stream,
        time_func=_Clock(), max_record_chunks=50, should_abort=should_abort,
    )
    assert audio.size == 0 and audio.dtype == np.int16
    assert stream.read_count == 2  # stopped as soon as abort fired


def test_capture_abort_checked_once_per_chunk():
    stream = FakeStream([_loud(4)] * 3)
    calls = {"n": 0}

    def should_abort():
        calls["n"] += 1
        return False

    capture_speech(
        threshold=100.0, device_index=0, chunk_time_s=0.1,
        silence_timeout_s=0.2, stream_factory=lambda **kw: stream,
        time_func=_Clock(), max_record_chunks=3, should_abort=should_abort,
    )
    assert calls["n"] == 3


def test_capture_without_abort_is_unchanged():
    stream = FakeStream([_loud(4), _silent(4), _silent(4)])
    audio = capture_speech(
        threshold=100.0, device_index=0, chunk_time_s=0.1,
        silence_timeout_s=0.2, stream_factory=lambda **kw: stream,
        time_func=_Clock(), max_record_chunks=10,
    )
    assert audio.size > 0


def test_capture_abort_false_keeps_silence_path_intact():
    """Abort returning False must leave normal silence detection intact."""
    stream = FakeStream([_loud(4), _silent(4), _silent(4)])
    audio = capture_speech(
        threshold=100.0, device_index=0, chunk_time_s=0.1,
        silence_timeout_s=0.2, stream_factory=lambda **kw: stream,
        time_func=_Clock(), max_record_chunks=10, should_abort=lambda: False,
    )
    assert audio.size > 0


def test_listen_forwards_should_abort(monkeypatch):
    import logging

    captured = {}

    def fake_capture(**kw):
        captured.update(kw)
        return np.empty(0, dtype=np.int16)

    monkeypatch.setattr(aw, "capture_speech", fake_capture)
    sentinel = lambda: False  # noqa: E731
    fake_self = SimpleNamespace(
        silence_threshold=100.0, show_levels=False, device=FakeDevice(),
        _stream_factory=None, _time_func=_Clock(),
        logger=logging.getLogger("t"),
    )
    aw.SpeechDetector.listen(fake_self, silence_timeout_s=0.1, should_abort=sentinel)
    assert captured["should_abort"] is sentinel


# ------------------------------------------------------------- C1 switch flow


def test_c1_switch_discards_recording_and_uses_typed_text(monkeypatch):
    detector = _fake_detector()
    listener = FakeListener(actions=["switch"])
    monkeypatch.setattr(aw, "read_text_line",
                        lambda hint, preferred=None: "typed prompt")

    text = _call(detector, listener)

    assert text == "typed prompt"
    assert detector.transcribe_calls == []  # recording discarded, no STT
    assert listener.entered == 1 and listener.exited == 1


def test_c1_switch_aborts_recording_via_should_abort(monkeypatch):
    detector = _fake_detector()
    listener = FakeListener(actions=["switch"])
    monkeypatch.setattr(aw, "read_text_line", lambda hint, preferred=None: "typed")
    aw.SpeechDetector.listen_and_transcribe(
        detector, 0.2, samplerate=8000, key_listener=listener
    )
    assert detector.listen_calls[0]["should_abort"] is not None


def test_listen_receives_keyboard_hint(monkeypatch):
    """The keys must stay visible while the mic listens."""
    detector = _fake_detector(text="spoken text")
    listener = FakeListener()
    monkeypatch.setattr(aw, "read_text_line", lambda *a, **k: "")
    _call(detector, listener)
    assert detector.listen_calls[0]["hint"] == "[t] type · [i] edit"


def test_listen_hint_reflects_configured_keys(monkeypatch):
    detector = _fake_detector(text="spoken text")
    listener = FakeListener()
    listener.switch_key = "x"
    listener.insert_key = ""
    monkeypatch.setattr(aw, "read_text_line", lambda *a, **k: "")
    _call(detector, listener)
    assert detector.listen_calls[0]["hint"] == "[x] type"


def test_plain_path_has_no_hint(monkeypatch):
    """key_listener=None / not started: nothing extra is shown."""
    detector = _fake_detector(text="spoken text")
    monkeypatch.setattr(aw, "read_text_line", lambda *a, **k: "")
    _call(detector, None)
    assert detector.listen_calls[0]["hint"] == ""


# ------------------------------------------------- hint rendering in listen()


def _listen_self(show_levels=True):
    import logging

    return SimpleNamespace(
        silence_threshold=100.0, show_levels=show_levels, device=FakeDevice(),
        _stream_factory=None, _time_func=_Clock(),
        logger=logging.getLogger("t"),
    )


def _run_listen(monkeypatch, hint, show_levels=True, level=0.5):
    """Call SpeechDetector.listen with capture_speech stubbed to fire on_level."""

    def fake_capture(**kw):
        if kw.get("on_level") is not None:
            kw["on_level"](level)
        return np.empty(0, dtype=np.int16)

    monkeypatch.setattr(aw, "capture_speech", fake_capture)
    aw.SpeechDetector.listen(_listen_self(show_levels), silence_timeout_s=0.1, hint=hint)


def test_listen_prints_one_time_hint_line(monkeypatch, capsys):
    _run_listen(monkeypatch, "[t] type · [i] edit")
    out = capsys.readouterr().out
    assert "Listening" in out and "[t] type · [i] edit" in out


def test_listen_keeps_hint_in_live_level_line(monkeypatch, capsys):
    _run_listen(monkeypatch, "[t] type · [i] edit")
    out = capsys.readouterr().out
    assert "IN-Audio RMS" in out and out.count("[t] type · [i] edit") == 2


def test_listen_without_hint_prints_nothing_extra(monkeypatch, capsys):
    _run_listen(monkeypatch, "")
    out = capsys.readouterr().out
    assert "Listening" not in out
    assert "[t]" not in out


def test_listen_hint_visible_without_levels(monkeypatch, capsys):
    """show_levels=false: the one-time line still advertises the keys."""
    _run_listen(monkeypatch, "[t] type · [i] edit", show_levels=False)
    out = capsys.readouterr().out
    assert "[t] type · [i] edit" in out
    assert "IN-Audio RMS" not in out


def test_c1_empty_line_returns_empty_string_not_none(monkeypatch):
    """'' means skip the turn; None would be EOF and end the session."""
    detector = _fake_detector()
    listener = FakeListener(actions=["switch"])
    monkeypatch.setattr(aw, "read_text_line", lambda hint, preferred=None: "")

    text = _call(detector, listener)
    assert text == "" and text is not None


def test_c1_raw_mode_released_before_reading_line(monkeypatch):
    """The listener must be exited before read_text_line() calls input()."""
    detector = _fake_detector()
    listener = FakeListener(actions=["switch"])
    seen = {}

    def fake_read(hint, preferred=None):
        seen["exited"] = listener.exited
        return "x"

    monkeypatch.setattr(aw, "read_text_line", fake_read)
    _call(detector, listener)
    assert seen["exited"] == 1  # __exit__ already ran


def test_c1_listener_closed_even_on_input_error(monkeypatch):
    detector = _fake_detector()
    listener = FakeListener(actions=["switch"])

    def boom(hint, preferred=None):
        raise RuntimeError("input failed")

    monkeypatch.setattr(aw, "read_text_line", boom)
    with pytest.raises(RuntimeError):
        _call(detector, listener)
    assert listener.exited == 1


# ------------------------------------------------------------- C2 insert flow


def test_c2_insert_uses_replacement_text(monkeypatch):
    detector = _fake_detector(text="raw transcript")
    listener = FakeListener(actions=["insert"])
    monkeypatch.setattr(aw, "read_text_line",
                        lambda hint, preferred=None: "edited text")

    text = _call(detector, listener)
    assert text == "edited text"
    assert len(detector.transcribe_calls) == 1  # recording was transcribed


def test_c2_empty_line_keeps_raw_transcript(monkeypatch):
    detector = _fake_detector(text="raw transcript")
    listener = FakeListener(actions=["insert"])
    monkeypatch.setattr(aw, "read_text_line", lambda hint, preferred=None: "")

    text = _call(detector, listener)
    assert text == "raw transcript"


def test_c2_preferred_transcript_is_passed_to_helper(monkeypatch):
    detector = _fake_detector(text="raw transcript")
    listener = FakeListener(actions=["insert"])
    seen = {}

    def fake_read(hint, preferred=None):
        seen["preferred"] = preferred
        return ""

    monkeypatch.setattr(aw, "read_text_line", fake_read)
    _call(detector, listener)
    assert seen["preferred"] == "raw transcript"


# --------------------------------------------------------- unchanged behavior


def test_no_keys_pressed_is_unchanged(monkeypatch):
    detector = _fake_detector(text="spoken text")
    listener = FakeListener()
    monkeypatch.setattr(aw, "read_text_line",
                        lambda *a, **k: pytest.fail("must not read a line"))

    assert _call(detector, listener) == "spoken text"


def test_key_listener_none_is_unchanged(monkeypatch):
    detector = _fake_detector(text="spoken text")
    monkeypatch.setattr(aw, "read_text_line",
                        lambda *a, **k: pytest.fail("must not read a line"))

    assert _call(detector, None) == "spoken text"
    assert detector.listen_calls[0]["should_abort"] is None


def test_listener_that_could_not_start_is_unchanged(monkeypatch):
    detector = _fake_detector(text="spoken text")
    listener = FakeListener(started=False)
    monkeypatch.setattr(aw, "read_text_line",
                        lambda *a, **k: pytest.fail("must not read a line"))

    assert _call(detector, listener) == "spoken text"
    assert listener.entered == 1 and listener.exited == 1  # still closed
    assert detector.listen_calls[0]["should_abort"] is None


def test_silent_turn_without_keys_returns_empty():
    detector = _fake_detector(audio=np.empty(0, dtype=np.int16))
    listener = FakeListener()
    assert _call(detector, listener) == ""


def test_silent_turn_with_switch_key_still_types(monkeypatch):
    """C1 wins over the empty recording: the user asked for text mode."""
    detector = _fake_detector(audio=np.empty(0, dtype=np.int16))
    listener = FakeListener(actions=["switch"])
    monkeypatch.setattr(aw, "read_text_line",
                        lambda hint, preferred=None: "typed")

    assert _call(detector, listener) == "typed"


# ------------------------------------------------------------- read_text_line


def test_read_text_line_returns_typed_text(monkeypatch, capsys):
    monkeypatch.setattr("builtins.input", lambda: "  hello  ")
    assert read_text_line("hint") == "hello"
    assert "hint" in capsys.readouterr().out


def test_read_text_line_prints_preferred(capsys, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda: "")
    assert read_text_line("hint", preferred="transcript") == ""
    assert "transcript" in capsys.readouterr().out


def test_read_text_line_eof_returns_empty(monkeypatch):
    def boom():
        raise EOFError

    monkeypatch.setattr("builtins.input", boom)
    assert read_text_line("hint") == ""


def test_read_text_line_interrupt_returns_empty(monkeypatch):
    def boom():
        raise KeyboardInterrupt

    monkeypatch.setattr("builtins.input", boom)
    assert read_text_line("hint") == ""


def test_read_text_line_hint_starts_on_a_new_line(monkeypatch, capsys):
    """The live RMS line uses \\r with no newline: the hint must not garble it."""
    monkeypatch.setattr("builtins.input", lambda: "x")
    read_text_line("hint")
    out = capsys.readouterr().out
    assert "\r\nhint" in out  # the hint starts on a fresh line
