# Written Plan — Voice-mode keyboard text handoff (C1 + C2)

## Goals

When running `main.py` **without** `--chat` (voice mode), allow the user to
add typed text around the prompt produced by the audio wrapper
(`SpeechDetector.listen_and_transcribe`):

- **C1 — switch to text** (configurable key, default `t`): while the mic is
  listening, pressing the key discards the current recording and the turn
  prompt is typed text instead of speech.
- **C2 — insert/edit transcript** (configurable key, default `i`): pressing
  the key lets the recording finish and transcribe normally; the transcript is
  then pre-filled into an editable text line so the user can correct or extend
  it before it is sent.
- Both keys are configurable in `config.toml` under `[speech_det]`; the whole
  feature has a master switch.
- Platforms: **Linux (termios)** and **Windows (msvcrt)**.

## Current behavior

- `main.py` (voice mode) builds
  `read_prompt = lambda: detector.listen_and_transcribe(silence_timeout_s=...)`.
- `SpeechDetector.listen_and_transcribe` (`src/audio_wrapper.py`) blocks in
  `record_audio()` until a silence timeout, transcribes with faster-whisper
  and returns the text.
- stdin is not read at all during voice turns: the terminal is fully occupied
  by the recording loop, so no typed text can be captured.
- `ConversationSession.run()` (`src/session.py`) simply calls `read_prompt()`
  and uses the returned string as the turn prompt.

## Expected behavior

1. In voice mode, a background key-listener thread reads stdin in raw mode
   (no echo) while the mic listens.
2. Pressing the **switch key** (`t` by default):
   - the current recording is discarded and the stream closed;
   - a hint is printed (`✏️ Text mode — Enter to send, Esc to cancel`);
   - a normal text line is read via `input()`;
   - Enter → the typed text becomes the turn prompt;
     Esc / empty line → back to voice listening (no turn).
3. Pressing the **insert key** (`i` by default):
   - recording continues until the normal silence-based end and is
     transcribed;
   - a hint is printed and the transcript is pre-filled into an editable
     text line (`✏️ Edit transcript — Enter to send, Esc to keep original`);
   - Enter → the edited text becomes the turn prompt;
     Esc → the raw transcript is used unchanged.
4. Any other key is ignored (no accidental triggers).
5. Terminal state (echo, raw mode) is always restored, even on errors or
   Ctrl+C (`finally` cleanup).
6. With `keyboard_text_mode = false` (default in code when the section is
   missing), behavior is **identical to today**.

## Design

### New module: `src/keyboard_listener.py`

- `class KeyListener`: context manager; background daemon thread;
  `wait(timeout_s=None) -> "switch" | "insert" | None`.
- POSIX backend: `termios` + `tty.setcbreak`, `select` on stdin, single
  character read per poll tick.
- Windows backend: `msvcrt.kbhit()/getwch()` polling loop.
- Both backends isolated behind a small `_RawKeySource` interface so tests can
  inject a fake source (no real terminal needed).

### `src/audio_wrapper.py`

- `SpeechDetector.listen_and_transcribe(..., key_listener=None)`:
  - runs `record_audio` with an `on_key`-style check (or a thread racing
    `key_listener.wait()`);
  - C1: on switch key → stop/flush recording, return sentinel so the caller
    reads a typed line;
  - C2: on insert key → record/transcribe as usual, then hand the transcript
    to an editable-input callback.
- The typed-line editing itself lives in a small helper
  (`read_text_line(preferred=None)`), reused by both C1 and C2.

### `main.py`

- Build a `KeyListener` from `[speech_det]` config when the master switch is
  on; pass it into `read_prompt`; print the mode hints; close the listener in
  the existing `finally`.

### `config.toml` (new `[speech_det]` keys, documented with comments)

```toml
keyboard_text_mode = true   # master switch for type-to-text during listening
switch_key = "t"            # C1: discard recording, type the whole prompt
insert_key = "i"            # C2: finish recording, edit/extend the transcript
```

(`""` disables the individual key; empty/missing section = feature off.)

## Verification — unit tests

- `tests/test_keyboard_listener.py` (new):
  - fake raw-key source delivers `t` → `wait()` returns `"switch"`;
  - `i` → `"insert"`; other keys ignored;
  - timeout returns `None`;
  - context-manager exit restores the source / stops the thread;
  - backend selection picks termios on POSIX, msvcrt on Windows (mocked).
- `tests/test_audio_wrapper.py` (extended):
  - C1: switch key during recording → recording discarded, typed line used;
  - C2: insert key → transcript transcribed, edited text used; Esc keeps
    original;
  - no keys pressed → current behavior unchanged;
  - `key_listener=None` → current behavior unchanged;
  - terminal/stdin state restored on exception.
- `tests/test_main.py` (extended):
  - `[speech_det] keyboard_text_mode` off → no listener created;
  - on → listener created with configured keys and passed to `read_prompt`.
- Full `pytest` run after every task; suite must stay green.

## Task breakdown — one commit per task

Each task ends with: unit tests written and passing, then **ask the user
before committing** and before starting the next task. Commit messages detail
what was done.

1. **Task 1 — keyboard listener core**
   `src/keyboard_listener.py` with POSIX + Windows backends behind an
   injectable key-source interface, plus `tests/test_keyboard_listener.py`.
   Commit: "feat(audio): add KeyListener for raw-mode key capture in voice
   mode (POSIX termios + Windows msvcrt) with unit tests".
2. **Task 2 — SpeechDetector integration (C1/C2)**
   `listen_and_transcribe(..., key_listener=...)`, C1 discard-and-type,
   C2 edit-transcript flows, `read_text_line` helper; extend
   `tests/test_audio_wrapper.py`.
   Commit: "feat(audio): C1 switch-to-text and C2 edit-transcript flows in
   listen_and_transcribe, driven by KeyListener; unit tests".
3. **Task 3 — wiring and configuration**
   `main.py` builds/closes the listener from `[speech_det]` config, hints
   printed; new documented keys in `config.toml`; README note; extend
   `tests/test_main.py`.
   Commit: "feat(main): wire KeyListener into voice-mode read_prompt with
   [speech_det] keyboard_text_mode/switch_key/insert_key config; tests +
   docs".
4. **Task 4 — final verification**
   Full `pytest` run, review diffs, fix-ups if needed.
   Commit (only if changes were required): "test: final regression pass for
   voice keyboard text handoff".

## Open points

- Exact hint wording / UX polish may evolve during implementation.
- If the terminal does not support raw mode (piped stdin), the feature
  degrades gracefully to current behavior (listener not started).