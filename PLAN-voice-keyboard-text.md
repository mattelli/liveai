# Written Plan — Voice-mode keyboard text handoff (C1 + C2)

> Revision 2 — review fixes applied. Changes vs. revision 1:
> - **No Esc, no pre-fill**: the typed/edited line uses plain `input()`.
>   `input()` cannot see Esc and cannot pre-fill, so both were dropped.
>   "Cancel" is now an **empty line** (Enter on an empty line).
> - **Per-turn listener scope**: the key listener lives only for the duration
>   of one `listen_and_transcribe` call, not for the whole session. This
>   removes the raw-mode-vs-`input()` race and stops key capture during TTS
>   playback / agent processing.
> - **`capture_speech` gets an abort hook**: C1 needs to stop the recording
>   loop, which revision 1 did not cover.
> - **No background thread**: `capture_speech` already polls every
>   `chunk_time_s` (0.1 s), so a non-blocking `poll()` in that loop gives
>   ≤100 ms latency with no thread, no `Event`, no `wait()`.
> - Sentinel pinned to `""` (never `None`); `config-code.toml` included;
>   default contradiction resolved; existing tests that must be touched are
>   listed explicitly.

## Goals

When running `main.py` **without** `--chat` (voice mode), allow the user to
add typed text around the prompt produced by the audio wrapper
(`SpeechDetector.listen_and_transcribe`):

- **C1 — switch to text** (configurable key, default `t`): while the mic is
  listening, pressing the key discards the current recording and the turn
  prompt is typed text instead of speech.
- **C2 — replace/extend transcript** (configurable key, default `i`): pressing
  the key lets the recording finish and transcribe normally; the transcript is
  then shown and the user may type a replacement/extended line before it is
  sent.
- Both keys are configurable in `config.toml` under `[speech_det]`; the whole
  feature has a master switch.
- Platforms: **Linux (termios)** and **Windows (msvcrt)**.

## Current behavior

- `main.py` (voice mode) builds
  `read_prompt = lambda: detector.listen_and_transcribe(silence_timeout_s=...)`.
- `SpeechDetector.listen_and_transcribe` (`src/audio_wrapper.py:315`) calls
  `self.listen(...)` → `capture_speech(...)` (`src/audio_wrapper.py:127`),
  which blocks in a `stream.read(chunk_size)` loop until a silence timeout,
  then transcribes with faster-whisper and returns the text.
- `capture_speech` has **no abort/cancel hook**: the loop only exits on
  silence timeout, `clear_timeout_s` bookkeeping, or `max_record_chunks`.
- stdin is not read at all during voice turns, so no typed text can be
  captured.
- `ConversationSession.run()` (`src/session.py:123`) calls `read_prompt()` and
  uses the returned string as the turn prompt; `None` means **EOF → session
  ends**, `""` means **skip turn** (`src/session.py:130-134`).

## Expected behavior

1. In voice mode, for the duration of **one** `listen_and_transcribe` call, a
   key listener reads stdin in raw mode (no echo) while the mic listens.
2. Pressing the **switch key** (`t` by default):
   - the current recording is discarded and the stream closed;
   - a hint is printed (`✏️ Text mode — Enter to send, empty line to cancel`);
   - a normal text line is read via `input()`;
   - non-empty line → the typed text becomes the turn prompt;
     empty line → back to voice listening (no turn).
3. Pressing the **replace key** (`i` by default):
   - recording continues until the normal silence-based end and is
     transcribed;
   - the transcript is printed, then a hint
     (`✏️ Type a replacement, or Enter to keep the transcript`);
   - non-empty line → the typed text becomes the turn prompt;
     empty line → the raw transcript is used unchanged.
4. Any other key is ignored (no accidental triggers).
5. Terminal state (echo, raw mode) is always restored, even on errors or
   Ctrl+C (`finally` cleanup), and **before** any `input()` call.
6. With `keyboard_text_mode = false` (code fallback when the section/key is
   missing), behavior is **identical to today**.
7. If stdin is not a TTY (piped input, `pythonw.exe`), the listener is not
   started and behavior is **identical to today**.

## Design

### New module: `src/keyboard_listener.py`

- `class KeyListener`: context manager, **no background thread**.
  - `poll() -> "switch" | "insert" | None`: non-blocking; returns the mapped
    key if one is pending, else `None`.
  - `__enter__` puts the terminal in raw/cbreak mode; `__exit__` restores it
    (idempotent, safe on exception).
  - `started: bool` — `False` when stdin is not a TTY or raw mode is
    unavailable; `poll()` then always returns `None`.
- POSIX backend: `termios` + `tty.setcbreak`, `select.select([stdin], [], [], 0)`
  then a single-character `os.read`. `\x1b` (Esc) is **consumed and ignored**,
  never mapped (avoids arrow-key false positives).
- Windows backend: `msvcrt.kbhit()` / `msvcrt.getwch()`.
- Both backends behind a small `_RawKeySource` interface so tests inject a
  fake source (no real terminal needed).
- Key mapping is case-insensitive, driven by the configured `switch_key` /
  `insert_key`; `""` disables that key.

### `src/audio_wrapper.py`

- `capture_speech(..., should_abort=None)`: `should_abort` is an optional
  zero-arg callable checked once per loop iteration (next to the existing
  `on_level` call); when it returns `True` the loop breaks immediately and
  returns an **empty array** (recording discarded).
- `SpeechDetector.listen(..., should_abort=None)`: forwards to
  `capture_speech`.
- `SpeechDetector.listen_and_transcribe(..., key_listener=None)`:
  - opens the listener for the call only (`with`), so raw mode is released
    before any `input()`;
  - C1: `should_abort=lambda: key_listener.poll() == "switch"` → on abort,
    close the stream, print the hint, `read_text_line()`; non-empty → return
    it, empty → return `""` (skip turn, **never `None`**);
  - C2: records/transcribes as usual; if `key_listener.poll() == "insert"`
    was seen during recording, print the transcript + hint and
    `read_text_line()`; non-empty → return it, empty → return the raw
    transcript;
  - `key_listener=None` or `not key_listener.started` → unchanged behavior.
- Helper `read_text_line(hint, preferred=None) -> str`: prints the hint and
  calls `input()`; returns `""` on `EOFError`/`KeyboardInterrupt`. `preferred`
  is only used for the printed transcript (no pre-fill is possible with
  `input()`).

### `main.py`

- Build the `KeyListener` from `[speech_det]` config when the master switch is
  on and pass it into `read_prompt`; the listener is created per turn inside
  the lambda (or reused but entered/exited per turn by
  `listen_and_transcribe`).
- Print the available keys once at startup when the feature is on.
- No session-wide `finally` close is needed (per-turn `with`), but the
  listener object is closed defensively in the existing `finally`.

### `config.toml` **and** `config-code.toml` (new `[speech_det]` keys)

```toml
keyboard_text_mode = true   # master switch for type-to-text during listening
switch_key = "t"            # C1: discard recording, type the whole prompt
insert_key = "i"            # C2: finish recording, then replace/extend the transcript
```

- Shipped template (`config-code.toml`): `keyboard_text_mode = true`.
- Code fallback when the key/section is missing: `False` (feature off).
- `""` disables the individual key.

## Verification — unit tests

- `tests/test_keyboard_listener.py` (new):
  - fake raw-key source delivers `t` → `poll()` returns `"switch"`;
  - `i` → `"insert"`; other keys ignored; `\x1b` ignored;
  - no pending key → `None`;
  - context-manager exit restores the source (raw mode off);
  - non-TTY stdin → `started is False`, `poll()` always `None`;
  - backend selection picks termios on POSIX, msvcrt on Windows (mocked).
- `tests/test_audio_wrapper.py` (extended):
  - `capture_speech(should_abort=...)` aborts mid-recording and returns an
    empty array; existing `capture_speech` tests stay green;
  - C1: switch key during recording → recording discarded, typed line used;
    empty line → `""` (not `None`);
  - C2: insert key → transcript transcribed, replacement used; empty line →
    raw transcript kept;
  - no keys pressed → current behavior unchanged;
  - `key_listener=None` → current behavior unchanged;
  - raw mode released before `input()` is called (asserted via the fake
    source), and restored on exception.
- `tests/test_main.py` (extended):
  - `[speech_det] keyboard_text_mode` off → no listener created;
  - on → listener created with configured keys and passed to `read_prompt`;
  - **fix the existing stub** at `tests/test_main.py:285`
    (`def listen_and_transcribe(self, silence_timeout_s)`) to accept the new
    keyword argument, otherwise `main()` raises `TypeError`.
- Full `pytest` run after every task; suite must stay green.

## Task breakdown — one commit per task

Each task ends with: unit tests written and passing, then **ask the user
before committing** and before starting the next task. Commit messages detail
what was done.

1. **Task 1 — keyboard listener core**
   `src/keyboard_listener.py` with POSIX + Windows backends behind an
   injectable key-source interface, plus `tests/test_keyboard_listener.py`.
   Commit: "feat(audio): add KeyListener for raw-mode key capture in voice
   mode (POSIX termios + Windows msvcrt, injectable key source); unit tests".
2. **Task 2 — recording abort hook + C1/C2 flows**
   `should_abort` in `capture_speech` / `listen`; C1/C2 flows and
   `read_text_line` helper in `listen_and_transcribe`; extend
   `tests/test_audio_wrapper.py`.
   Commit: "feat(audio): C1 switch-to-text and C2 replace-transcript flows in
   listen_and_transcribe, driven by KeyListener; should_abort hook in
   capture_speech; unit tests".
3. **Task 3 — wiring and configuration**
   `main.py` builds the listener from `[speech_det]` config per turn, hints
   printed; new documented keys in `config.toml` and `config-code.toml`;
   README section; extend `tests/test_main.py` (including the stub fix).
   Commit: "feat(main): wire KeyListener into voice-mode read_prompt with
   [speech_det] keyboard_text_mode/switch_key/insert_key config; tests +
   docs".
4. **Task 4 — final verification**
   Full `pytest` run, review diffs, fix-ups if needed.
   Commit (only if changes were required): "test: final regression pass for
   voice keyboard text handoff".

## Open points

- Exact hint wording / UX polish may evolve during implementation.
- No pre-fill and no Esc: `input()` cannot do either. If pre-fill or Esc
  cancel is wanted later, the text line must move to `prompt_toolkit`
  (already a dependency, used by `--chat`), which would also remove the need
  for two raw-key backends.
- `session.py:431` also calls `read_prompt()` for tool interactions; with the
  per-turn scope the keys are live there too (same behavior as a normal turn).
- If the terminal does not support raw mode (piped stdin), the feature
  degrades gracefully to current behavior (listener not started).
