"""Tests for the voice-mode keyboard text wiring in main.py (Task 3).

Covers ``_build_key_listener`` and the ``[speech_det]`` config plumbing into
``read_prompt``. No audio, no terminal.
"""

import types

import main as main_mod
import src.keyboard_listener as keyboard_listener_mod
import src.session as session_mod
import src.live_ai as live_ai_mod


def _speech_det(**overrides):
    base = dict(
        model_path="m", language="en", silence_timeout_s=2.0,
        beam_size=5, show_levels=False, device="cpu",
        compute_type="int8", calibration_chunks=3, guard_factor=1.0,
    )
    base.update(overrides)
    return types.SimpleNamespace(**base)


def _cfg(speech_det):
    return types.SimpleNamespace(
        brain=types.SimpleNamespace(model="m"),
        agent=types.SimpleNamespace(bootstrap_prompt=""),
        speech_det=speech_det,
    )


# ------------------------------------------------------- _build_key_listener


def test_build_key_listener_off_by_default():
    """No keyboard_text_mode key at all: feature off (code fallback)."""
    assert main_mod._build_key_listener(_cfg(_speech_det())) is None


def test_build_key_listener_off_when_false():
    assert main_mod._build_key_listener(
        _cfg(_speech_det(keyboard_text_mode=False))
    ) is None


def test_build_key_listener_on_when_true(monkeypatch):
    monkeypatch.setattr(keyboard_listener_mod, "supports_raw_keys", lambda *a: True)
    listener = main_mod._build_key_listener(
        _cfg(_speech_det(keyboard_text_mode=True))
    )
    assert listener is not None
    assert listener.switch_key == "t" and listener.insert_key == "i"


def test_build_key_listener_uses_configured_keys(monkeypatch):
    monkeypatch.setattr(keyboard_listener_mod, "supports_raw_keys", lambda *a: True)
    listener = main_mod._build_key_listener(
        _cfg(_speech_det(keyboard_text_mode=True, switch_key="s", insert_key="e"))
    )
    assert listener.switch_key == "s" and listener.insert_key == "e"


def test_build_key_listener_off_when_stdin_not_a_tty(monkeypatch, capsys):
    """Piped stdin: no listener and no hint (Expected behavior 7)."""
    monkeypatch.setattr(keyboard_listener_mod, "supports_raw_keys", lambda *a: False)
    listener = main_mod._build_key_listener(
        _cfg(_speech_det(keyboard_text_mode=True))
    )
    assert listener is None
    assert capsys.readouterr().out == ""


def test_build_key_listener_no_speech_det_section():
    config = types.SimpleNamespace(brain=None, agent=None)
    assert main_mod._build_key_listener(config) is None


def test_build_key_listener_prints_no_hint(monkeypatch, capsys):
    """The keys are announced in the session banner, not at construction."""
    monkeypatch.setattr(keyboard_listener_mod, "supports_raw_keys", lambda *a: True)
    main_mod._build_key_listener(_cfg(_speech_det(keyboard_text_mode=True)))
    assert capsys.readouterr().out == ""


# ------------------------------------------------------------- main() wiring


def _run_voice(monkeypatch, speech_det, seen):
    """Drive main() through the voice branch with a recording detector."""

    class RecorderDetector:
        def __init__(self, **kw):
            pass

        def listen_and_transcribe(self, silence_timeout_s, key_listener=None):
            seen["key_listener"] = key_listener
            return "/quit"

    class StubSession:
        COMMANDS = ()

        def __init__(self, agent, read_prompt, use_tools=True,
                     quit_on_prompt_interrupt=False):
            self.read_prompt = read_prompt

        def run(self):
            self.read_prompt()  # exercise the voice read path once
            return 0

    import src.audio_wrapper as aw
    monkeypatch.setattr(aw, "SpeechDetector", RecorderDetector)
    monkeypatch.setattr(session_mod, "ConversationSession", StubSession)
    monkeypatch.setattr(live_ai_mod, "Agent", lambda config: object())
    monkeypatch.setattr(main_mod, "load_config", lambda p: _cfg(speech_det))
    return main_mod.main([])


def test_main_passes_listener_when_enabled(monkeypatch):
    monkeypatch.setattr(keyboard_listener_mod, "supports_raw_keys", lambda *a: True)
    seen = {}
    rc = _run_voice(monkeypatch, _speech_det(keyboard_text_mode=True), seen)
    assert rc == 0
    assert seen["key_listener"] is not None
    assert seen["key_listener"].switch_key == "t"


def test_main_passes_none_when_disabled(monkeypatch):
    seen = {}
    rc = _run_voice(monkeypatch, _speech_det(), seen)
    assert rc == 0
    assert seen["key_listener"] is None


def test_main_passes_configured_keys(monkeypatch):
    monkeypatch.setattr(keyboard_listener_mod, "supports_raw_keys", lambda *a: True)
    seen = {}
    _run_voice(
        monkeypatch,
        _speech_det(keyboard_text_mode=True, switch_key="x", insert_key="y"),
        seen,
    )
    assert seen["key_listener"].switch_key == "x"
    assert seen["key_listener"].insert_key == "y"
