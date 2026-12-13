"""Mine harness session logs for file-tool failure/loop patterns and turn
them into corrected training examples.

Scans ``**/.liveai/sessions/*.json`` session logs, finds file-tool calls
(read_text_file, write_text_file, search_in_file, search_pattern_in_files,
replace_string_in_file) whose result indicates failure or whose pattern
indicates looping (repeated identical/similar calls, no-op edits, 0-match
replacements, timeouts followed by identical retries), and emits one
training example per incident: the failing call, the error result, and a
*corrected* recovery turn (re-read exact text / verify / change approach).

Output: mined_examples.jsonl (same OpenAI messages format as dataset.jsonl).

Usage:
    python3 mine_sessions.py                 # scan default roots
    python3 mine_sessions.py --roots a b c   # explicit session roots
    python3 mine_sessions.py --out mined.jsonl --max-per-file 20
"""
import argparse
import glob
import json
import re
from pathlib import Path

FILE_TOOLS = {
    "read_text_file", "write_text_file", "search_in_file",
    "search_pattern_in_files", "replace_string_in_file",
}

DEFAULT_ROOTS = [
    "/home/max/workspace/*/.liveai/sessions/*.json",
    "/home/max/.liveai/sessions/*.json",
]

# Result patterns that indicate a failure worth training on.
FAIL_PATTERNS = [
    (re.compile(r"0 occurrences|no changes were made|not found; expected", re.I),
     "replace_no_match"),
    (re.compile(r"identical|no-op", re.I), "replace_noop"),
    (re.compile(r"Unable to read|does not exist|is a directory|Permission denied", re.I),
     "read_error"),
    (re.compile(r"Did not find pattern", re.I), "search_no_match"),
    (re.compile(r"timed out|timeout", re.I), "timeout"),
    (re.compile(r"Return code \[1\]|Traceback|Error:", re.I), "tool_error"),
]

SYS = ("You are a helpful coding assistant with access to file tools. Use "
       "tools when they help answer or act on the user's request; answer "
       "directly otherwise.")


def classify_result(content: str):
    for rx, kind in FAIL_PATTERNS:
        if rx.search(content or ""):
            return kind
    return None


def call_sig(name: str, args: str) -> str:
    """Cheap signature to detect repeated identical calls."""
    return f"{name}:{re.sub(r'\\s+', ' ', (args or '')[:20])}"


def recovery_turn(kind: str, call, result: str):
    """Build the corrected assistant turn(s) for each failure kind."""
    fn = call["function"]
    name = fn["name"]
    try:
        args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
    except json.JSONDecodeError:
        args = {}

    if kind == "replace_no_match":
        path = args.get("path") or args.get("file") or ""
        return [
            {"role": "assistant", "content":
             "The replacement matched 0 occurrences — my old_string doesn't "
             "match the file exactly (often a unicode or whitespace mismatch). "
             "I will not repeat the same edit. First I locate the exact line, "
             "then read it verbatim and retry once with copied text."},
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "rec_1", "type": "function",
                "function": {"name": "search_in_file", "arguments": json.dumps(
                    {"pattern": (args.get("old_string") or "")[:40], "file": path})}}]},
        ]
    if kind == "replace_noop":
        return [
            {"role": "assistant", "content":
             "That edit was a no-op — old_string and new_string were identical. "
             "I'll restate the actual change instead of re-running it."},
        ]
    if kind in ("read_error", "search_no_match"):
        return [
            {"role": "assistant", "content":
             "The tool reported the file/pattern is missing. I won't retry the "
             "same call — I'll verify the path or search more broadly, and if "
             "it's genuinely absent I'll tell the user instead of guessing."},
        ]
    if kind == "timeout":
        return [
            {"role": "assistant", "content":
             "The command timed out. Repeating it identically will time out "
             "again, so I'll raise the timeout and/or narrow the scope before "
             "retrying."},
        ]
    # generic tool_error
    return [
        {"role": "assistant", "content":
         "The tool returned an error. I'll inspect the cause and adjust my "
         "approach rather than repeating the identical call."},
    ]


def mine_file(path: str, max_per_file: int):
    try:
        data = json.load(open(path, encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    msgs = data.get("messages") or []
    examples, seen_sigs = [], set()
    counts = {}

    for i, m in enumerate(msgs):
        if m.get("role") != "assistant":
            continue
        for tc in (m.get("tool_calls") or []):
            fn = tc.get("function", {})
            if fn.get("name") not in FILE_TOOLS:
                continue
            # find the matching tool result
            result = None
            for j in range(i + 1, min(i + 6, len(msgs))):
                if msgs[j].get("role") == "tool" and msgs[j].get("tool_call_id") == tc.get("id"):
                    result = msgs[j].get("content") or ""
                    break
            if result is None:
                continue
            kind = classify_result(result)
            if not kind:
                continue
            # loop signal: same call signature repeated nearby, or failure kind
            sig = call_sig(fn.get("name", ""), fn.get("arguments", ""))
            is_repeat = sig in seen_sigs
            seen_sigs.add(sig)
            counts[sig] = counts.get(sig, 0) + 1
            if not is_repeat and counts[sig] > 2:
                continue  # only keep first occurrences + repeats
            if len(examples) >= max_per_file:
                return examples
            # user context: nearest preceding user message
            user_msg = ""
            for j in range(i, -1, -1):
                if msgs[j].get("role") == "user":
                    user_msg = (msgs[j].get("content") or "")[:30]
                    break
            ex = {"messages": [
                {"role": "system", "content": SYS},
                {"role": "user", "content": user_msg or "Continue the task."},
                {"role": "assistant", "content": None, "tool_calls": [tc]},
                {"role": "tool", "tool_call_id": tc.get("id", "x"), "content": result[:50]},
                *recovery_turn(kind, tc, result),
            ], "meta": {"source": path, "kind": kind, "repeat": is_repeat}}
            examples.append(ex)
    return examples


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--roots", nargs="*", default=DEFAULT_ROOTS)
    ap.add_argument("--out", default=str(Path(__file__).parent / "mined_examples.jsonl"))
    ap.add_argument("--max-per-file", type=int, default=20)
    args = ap.parse_args()

    files = []
    for root in args.roots:
        files.extend(glob.glob(root))
    files = [f for f in files if "compact" not in f]

    all_ex, kinds = [], {}
    for f in sorted(files):
        exs = mine_file(f, args.max_per_file)
        all_ex.extend(exs)
        for e in exs:
            kinds[e["meta"]["kind"]] = kinds.get(e["meta"]["kind"], 0) + 1
        if exs:
            print(f"{f}: {len(exs)} examples")

    with open(args.out, "w", encoding="utf-8") as out:
        for ex in all_ex:
            out.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"\n{len(all_ex)} mined examples -> {args.out}")
    print("By kind:", kinds)


if __name__ == "__main__":
    main()