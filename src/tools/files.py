"""File tools: read/write text files, search and replace their content."""

import hashlib
import os
import stat
import tempfile
from pathlib import Path

from src.common import dump_func_call, normalize_extensions


def _dominant_eol(text: str) -> str:
    """Return the dominant line ending ("\r\n" or "\n") of *text*."""
    crlf = text.count("\r\n")
    lf = text.count("\n") - crlf
    return "\r\n" if crlf >= lf else "\n"


__all__ = [
    "read_text_file", "replace_string_in_file",
    "search_in_file", "search_pattern_in_files",
    "write_text_file",
]


@dump_func_call
def read_text_file(file: str, start_line: int = 0, line_count: int = 0,
                   number_lines: bool = False,
                   max_file_bytes: int = 5_000_000,
                   checksum: bool = False) -> str:
    """
    Read a text file and return its contents as a string.
    Useful when user asks for content description.
    Optional start_line (1-based) and line_count read only a window of the
    file, e.g. after search_in_file / search_pattern_in_files report line
    numbers. number_lines prefixes each line with its number ("12: text"),
    useful to cite exact positions for replace_string_in_file.
    ``max_file_bytes`` (0 = unlimited) caps how many bytes are read;
    the read stops at the cap and the returned text is truncated, with a
    ``… [truncated: …]`` notice appended so callers know the output is
    incomplete rather than silently receiving a partial file.
    With ``checksum`` a ``[sha1:…]`` line of the returned text is appended,
    giving a reference digest to verify the content against the file on
    disk (detects transport/assembly corruption of large results).
    """
    file_path = Path(file).resolve()
    if not (file_path.exists() and file_path.is_file()):
        # Actionable error: say *why* it failed and suggest nearby names so
        # the caller fixes the path instead of retrying the identical call.
        if file_path.is_dir():
            return f"Unable to read '{file}': it is a directory, not a file."
        hint = ""
        parent = file_path.parent
        try:
            if parent.is_dir():
                near = [p.name for p in parent.iterdir()
                        if p.name.lower().startswith(file_path.name[:3].lower())
                        or file_path.name.lower().startswith(p.name[:3].lower())]
                if near:
                    hint = f" Nearby entries in '{parent}': {', '.join(sorted(near)[:8])}."
            else:
                hint = f" Directory '{parent}' does not exist."
        except OSError:
            pass
        return f"Unable to read '{file}': file not found.{hint}"
    truncated = False
    try:
        # Read at most max_file_bytes (0 = unlimited).  f.read(cap) is a hard
        # cap, unlike f.readlines(cap) which is only a hint and overshoots by
        # whole lines (a single huge line would bypass the cap entirely).
        # newline="" keeps the original line endings so a CRLF file is
        # reported as CRLF.  A peek after the cap tells us whether the file
        # actually extends beyond it so we can flag truncation.
        with open(file_path, "r", encoding="utf-8", newline="") as f:
            text = f.read(max_file_bytes)
            truncated = bool(f.read(1)) if max_file_bytes else False
    except Exception as exc:
        return f"Error: {exc!r}"
    if start_line > 0 or line_count > 0 or number_lines:
        eol = _dominant_eol(text)
        raw_lines = text.split("\n")
        if raw_lines and raw_lines[-1] == "":
            raw_lines.pop()
        lines = [line.rstrip("\r\n") for line in raw_lines]
        start = max(start_line - 1, 0) if start_line > 0 else 0
        window = lines[start:start + line_count] if line_count > 0 else lines[start:]
        if number_lines:
            width = len(str(start + len(window)))
            window = [f"{start + i + 1:>{width}}: {line}"
                      for i, line in enumerate(window)]
        payload = eol.join(window)  # digest covers content, not UI markers
        if line_count > 0 and start + line_count < len(lines):
            window.append(
                f"… [windowed: lines {start + 1}-{start + line_count} of "
                f"{len(lines)} total — raise line_count or re-read for more]")
        if truncated:
            window.append(
                f"… [truncated: file exceeds {max_file_bytes} byte cap — "
                f"raise max_file_bytes or re-read for more]")
        if checksum:
            digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]
            window.append(f"[sha1:{digest}]")
        return eol.join(window)
    if checksum:
        # Digest covers content only, not the appended markers, matching the
        # windowed branch (payload excludes markers).
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]
    if truncated:
        text += (f"\n… [truncated: file exceeds {max_file_bytes} byte cap — "
                 f"raise max_file_bytes or re-read for more]")
    if checksum:
        text += f"\n[sha1:{digest}]"
    return text


@dump_func_call
def write_text_file(file: str, content: str, overwrite: bool = False,
                    append: bool = False) -> str:
    """
    Write a text file with the given its path and string content.
    Useful when user asks for content generation, e.g. code generation.
    Existing files are only replaced when ``overwrite`` is True; with
    ``append`` the content is added to the end of an existing file instead
    (cheaper than resending the whole file for incremental updates).
    For modifying existing files prefer replace_string_in_file: it sends
    only the changed fragment, not the whole file.
    """
    dest_path = Path(file).resolve()
    if dest_path.exists():
        if dest_path.is_dir():
            return f"Error: '{dest_path}' is a directory."
        if append:
            try:
                with open(dest_path, "a", encoding="utf-8", newline="") as f:
                    f.write(content)
            except Exception as exc:
                return f"Error: {exc!r}"
            return f"Appended to '{dest_path.resolve()}'"
        if not overwrite:
            return "File already exists."
    try:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with open(dest_path, "w", encoding="utf-8", newline="") as f:
            f.write(content)
    except Exception as exc:
        return f"Error: {exc!r}"
    # Read-back verification: catch partial writes / disk-level corruption
    # at write time instead of silently committing a damaged file.
    try:
        with open(dest_path, "r", encoding="utf-8", newline="") as f:
            if f.read() != content:
                return (f"Error: verification failed for '{dest_path}' — "
                        "file content differs from what was written.")
    except Exception as exc:
        return f"Error: verification read failed for '{dest_path}': {exc!r}"
    return f"File created at '{dest_path.resolve()}' (verified)"


@dump_func_call
def search_in_file(pattern: str, file: str) -> str:
    """
    Search for a pattern in a specified file.
    Returns the line numbers where pattern is found.
    """
    file_path = Path(file).resolve()
    if not file_path.exists():
        return f"Error: '{file_path}' does not exist!"
    if file_path.is_dir():
        return f"Error: '{file_path}' is a directory!"
    found_lines: list[int] = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            for line_num, line in enumerate(lines):
                if pattern in line:
                    found_lines.append(line_num + 1)  # Line numbers are 1-based
    except Exception as e:
        return f"Error reading '{file_path}': {e}"

    if not found_lines:
        # Hint a case-insensitive retry instead of a bare miss, so the
        # caller can decide deliberately rather than looping on the same
        # exact search.
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                ci = any(pattern.lower() in line.lower() for line in f)
            ci_hint = (" A case-insensitive search WOULD match — check the "
                       "capitalization.") if ci else ""
        except Exception:
            ci_hint = ""
        return (f"Did not find pattern '{pattern}' in file '{file_path}'.{ci_hint} "
                "Do not repeat the identical search; verify the pattern or "
                "read the file instead.")
    return f"Found pattern '{pattern}' in file '{file_path}' at lines: " + ", ".join(map(str, found_lines)) + f" ({len(found_lines)} match(es))\n"


@dump_func_call
def search_pattern_in_files(
        pattern: str,
        directory: str,
        include_extensions: str = "",
        exclude_extensions: str = "",
        exclude_glob: str | None = ".*",
        exclude_dirs: str = "target",
        max_file_bytes: int = 5_000_000,
    ) -> str:
    """
    Search for a pattern in files within a directory recursively.
    Returns a list of the file paths and the line numbers where pattern is found.
    ``include_extensions``/``exclude_extensions`` accept ``py`` or ``.py``.
    ``exclude_glob`` (default ``".*"``) skips hidden entries at any depth
    (matched as exact paths).
    ``exclude_dirs`` (default ``"target"``) skips whole build/dependency
    directories (comma-separated names, matched against any path part);
    pass ``""`` to disable.
    Files that are binary/undecodable or larger than ``max_file_bytes``
    (0 = unlimited) are skipped and reported instead of silently ignored.
    """
    include_extensions_list = normalize_extensions(include_extensions)
    exclude_extensions_list = normalize_extensions(exclude_extensions)
    excluded_dir_names = {d.strip().lower()
                          for d in exclude_dirs.split(",") if d.strip()}
    results: dict[str, list[int]] = {}
    skipped: list[str] = []
    search_dir = Path(directory).resolve()
    if not search_dir.exists():
        return f"'{search_dir}' does not exist!"
    if not search_dir.is_dir():
        return f"'{search_dir}' is not a directory!"
    excluded_paths: list[Path] = []
    if exclude_glob:
        # Recursive glob so hidden entries at any depth are excluded, and
        # compare resolved paths exactly (no substring false positives). A
        # matched directory excludes its whole subtree.
        excluded_paths = [p.resolve() for p in search_dir.rglob(exclude_glob)]
    for file_path in search_dir.rglob("*"):
        if file_path.is_dir():
            continue
        resolved = file_path.resolve()
        if any(resolved == ex or ex in resolved.parents
               for ex in excluded_paths):
            continue
        if any(part.lower() in excluded_dir_names
               for part in file_path.parts[:-1]):
            continue
        ext = file_path.suffix.lower()
        if include_extensions_list and ext not in include_extensions_list:
            continue
        if exclude_extensions_list and ext in exclude_extensions_list:
            continue
        try:
            if max_file_bytes and file_path.stat().st_size > max_file_bytes:
                skipped.append(f"{file_path} (exceeds max_file_bytes)")
                continue
            found_in_file: list[int] = []
            with open(file_path, 'r', encoding='utf-8') as f:
                for line_num, line in enumerate(f):  # streamed, not readlines()
                    if pattern in line:
                        found_in_file.append(line_num + 1)  # 1-based
            if found_in_file:
                results[file_path] = found_in_file
        except (UnicodeDecodeError, ValueError):
            skipped.append(f"{file_path} (binary/undecodable)")
            continue
        except OSError as e:
            skipped.append(f"{file_path} ({e})")
            continue
    if not results:
        result = f"Did not find file having pattern '{pattern}' in directory '{search_dir}' "
    else:
        result = (f"Found '{len(results)}' files having pattern '{pattern}' "
                  f"in directory '{search_dir}' :\n")
        for path, lines in results.items():
            result += f"- in file '{str(path)}' at lines: " + ", ".join(map(str, lines)) + "\n"
    if skipped:
        result += f"\nSkipped {len(skipped)} file(s):\n"
        for item in skipped:
            result += f"- {item}\n"
    return result


def _brief(s: str, n: int = 80) -> str:
    """Shorten *s* for tool-result messages (keeps results compact)."""
    return s if len(s) <= n else s[:n] + f"… ({len(s)} chars)"


def _is_uniform_eol(text: str) -> bool:
    """True when *text* uses a single line-ending style (all LF or all CRLF)."""
    crlf = text.count("\r\n")
    lf = text.count("\n")
    return crlf == 0 or lf == crlf


@dump_func_call
def replace_string_in_file(path: str, old_string: str, new_string: str,
                           expected_replacements: int = 0) -> str:
    """
    Replace all literal occurrences of old_string in a file with new_string and count replacements.
    Line endings are matched tolerantly: if the literal old_string is not
    found, the search is retried with normalized (\\n) line endings, so an
    agent that passes \\n-based strings still patches a CRLF file (and vice
    versa).  The file's dominant line ending is preserved.  On files with
    mixed line endings the tolerant retry is skipped (normalizing would
    rewrite unrelated lines); use the exact line endings instead.
    ``expected_replacements`` (0 = no check) aborts without writing when
    the number of matches differs, protecting against non-unique matches.
    The original file's permission bits and timestamps are preserved; the
    write itself is atomic (temp file + os.replace, which also works on
    Windows and overwrites the destination there).
    """
    _file_path = Path(path).resolve()
    if _file_path.is_dir():
        return f"Error: '{_file_path}' is a directory."
    if not old_string:
        return "Error: 'old_string' must not be empty."
    if old_string == new_string:
        # No-op guard: identical strings "succeed" but change nothing, which
        # confuses callers into thinking an edit landed. Reject explicitly.
        return ("Error: 'old_string' and 'new_string' are identical (no-op); "
                "nothing to replace. Restate the actual change.")
    try:
        try:
            before = _file_path.stat()
        except FileNotFoundError:
            return f"Error: File '{_file_path}' not found."
        with open(_file_path, 'r', encoding='utf-8', newline='') as file:
            content = file.read()
        count = content.count(old_string)
        if count == 0:
            # Tolerant retry: the caller may have used \n on a CRLF file
            # (or \r\n on an LF file).  Only safe on uniform-EOL files:
            # normalizing a mixed-EOL file would rewrite every line.
            if not _is_uniform_eol(content):
                return (f"'{old_string}' not found in '{_file_path}' and the "
                        "file has mixed line endings (tolerant matching "
                        "skipped): use the exact line endings.")
            eol = _dominant_eol(content)
            content_norm = content.replace("\r\n", "\n")
            old_norm = old_string.replace("\r\n", "\n")
            new_norm = new_string.replace("\r\n", "\n")
            count = content_norm.count(old_norm)
            if count == 0:
                # Near-miss diagnostics: show the closest line(s) verbatim so
                # the caller can copy exact text (unicode/whitespace mismatches
                # are the main cause of repeated failed replacements).
                import difflib
                content_lines = content_norm.split("\n")
                old_first = old_norm.split("\n")[0].strip()
                close = difflib.get_close_matches(
                    old_first, content_lines, n=2, cutoff=0.6)
                near = ""
                if close:
                    near = (" Closest lines in the file (copy verbatim):\n"
                            + "\n".join(f"  |{line.strip()}" for line in close))
                return (f"'{_brief(old_string)}' not found in '{_file_path}': "
                        f"nothing replaced.{near} "
                        "Do not retry the identical edit; read the exact line "
                        "first.")
            content = content_norm.replace(old_norm, new_norm)
            if eol != "\n":
                content = content.replace("\n", eol)
        else:
            content = content.replace(old_string, new_string)
        if expected_replacements and count != expected_replacements:
            return (f"Error: found {count} occurrence(s) of "
                    f"'{_brief(old_string)}', expected "
                    f"{expected_replacements}; nothing replaced.")
        # Guard against concurrent modification between read and write
        # (best effort: TOCTOU window remains but is very small).
        after = _file_path.stat()
        if (after.st_mtime_ns != before.st_mtime_ns
                or after.st_size != before.st_size):
            return (f"Error: '{_file_path}' changed on disk while being "
                    "patched; nothing replaced. Retry.")
        # Atomic write: never leave a truncated file behind on crash.
        fd, tmp_name = tempfile.mkstemp(
            dir=str(_file_path.parent), prefix=_file_path.name + ".",
            suffix=".tmp")
        try:
            with os.fdopen(fd, 'w', encoding='utf-8', newline='') as tmp:
                tmp.write(content)
            # Preserve the original permission bits (mkstemp creates 060)
            # and timestamps.  os.chmod is best-effort: on Windows it only
            # honors the read-only flag and ACLs are not preserved.
            try:
                os.chmod(tmp_name, stat.S_IMODE(before.st_mode))
                os.utime(tmp_name, ns=(before.st_atime_ns, before.st_mtime_ns))
            except OSError:
                pass
            os.replace(tmp_name, _file_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        # Read-back verification: confirm the replacement actually landed on
        # disk (catches silent write failures that would otherwise send the
        # caller into a retry loop).
        try:
            with open(_file_path, "r", encoding="utf-8", newline="") as f:
                verify = f.read()
            # EOL-tolerant check: the tolerant LF/CRLF retry path means the
            # written new_string may differ from the on-disk line endings.
            v_norm = verify.replace("\r\n", "\n")
            n_norm = new_string.replace("\r\n", "\n")
            o_norm = old_string.replace("\r\n", "\n")
            if n_norm not in v_norm or o_norm in v_norm:
                return (f"Error: verification failed for '{_file_path}' — "
                        "the replacement does not appear in the file after "
                        "writing. Re-read the file before retrying.")
        except Exception as exc:
            return (f"Error: verification read failed for '{_file_path}': "
                    f"{exc!r}")
        return (f"'{count}' occurrences of '{_brief(old_string)}' have been "
                f"replaced by '{_brief(new_string)}' (verified)")
    except UnicodeDecodeError:
        return f"Error: File '{_file_path}' is not valid UTF-8; refusing to patch."
    except FileNotFoundError:
        return f"Error: File '{_file_path}' not found."
    except PermissionError as e:
        return (f"Error: Permission denied writing '{_file_path}' (file may "
                f"be open in another program): {e}")
    except Exception as e:
        return f"Error: {e}"
