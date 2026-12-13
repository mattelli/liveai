"""Template-based expansion of the hand-crafted dataset.

Takes the base examples in dataset.jsonl and generates phrasing/path/argument
variations programmatically to increase volume cheaply. Each variation keeps
the same tool-call structure but varies:

  - user phrasing (paraphrase templates per intent)
  - file paths / directories (from a pool of plausible paths)
  - optional arguments (start_line/line_count windows, extensions filters)

Output: expanded_examples.jsonl (OpenAI messages format, same as dataset.jsonl).

Usage:
    python3 expand_templates.py                 # ~150 examples
    python3 expand_templates.py --multiplier 3  # ~3x base volume
"""
import argparse
import json
import random
from pathlib import Path

HERE = Path(__file__).parent.resolve()
BASE = HERE / "dataset.jsonl"
OUT = HERE / "expanded_examples.jsonl"

SYS = ("You are a helpful coding assistant with access to file tools. Use "
       "tools when they help answer or act on the user's request; answer "
       "directly otherwise.")

# --- Variation pools ---------------------------------------------------------
PATHS = [
    "/home/max/workspace/liveai/config.toml",
    "/home/max/workspace/liveai/main.py",
    "/home/max/workspace/liveai/src/common.py",
    "/home/max/workspace/liveai/src/session.py",
    "/home/max/notes/todo.md",
    "/home/max/logs/run.log",
    "/home/max/data/report.txt",
    "/home/max/photos/rename.py",
]
DIRS = [
    "/home/max/workspace/liveai/src",
    "/home/max/workspace/liveai/tests",
    "/home/max/workspace/avatar_module/crates",
]
PATTERNS = ["TODO", "load_config", "def main", "timeout", "import os",
            "CONFIG_FILE", "prompt_toolkit", "DEFAULT_TIMEOUT"]
EXTS = ["py", "toml", "md", "py,toml"]

# Paraphrase templates keyed by intent. {p}=path, {d}=dir, {pat}=pattern,
# {ext}=extensions, {a}/{b}=line window.
PHRASES = {
    "read": [
        "What does the file {p} contain?",
        "Can you show me the contents of {p}?",
        "Read {p} for me",
        "What's inside {p}?",
        "Open {p} and tell me what it has",
    ],
    "read_window": [
        "Show me lines {a} to {b} of {p}",
        "Read lines {a}-{b} from {p}",
        "What's on lines {a} through {b} in {p}?",
        "Give me a window of {p}, lines {a} to {b}",
    ],
    "search_one": [
        "Find where '{pat}' is defined in {p}",
        "Search {p} for '{pat}'",
        "Does {p} contain '{pat}'? Where?",
        "Locate '{pat}' in {p}",
    ],
    "search_recursive": [
        "Search all {ext} files under {d} for '{pat}'",
        "Find '{pat}' in every {ext} file under {d}",
        "Grep for '{pat}' across {d} ({ext} files only)",
        "Where is '{pat}' used in {d}? Only look at {ext} files",
    ],
    "write": [
        "Create {p} with the following content",
        "Write this to {p}",
        "Make a new file {p} and put this in it",
    ],
    "append": [
        "Append the line '{pat}' to {p}",
        "Add '{pat}' at the end of {p}",
        "Add this line to {p}: '{pat}'",
    ],
}


def u(t): return {"role": "user", "content": t}
def a_tc(cid, name, args): return {"role": "assistant", "content": None, "tool_calls": [{"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}
def t(cid, content): return {"role": "tool", "tool_call_id": cid, "content": content}
def a(content): return {"role": "assistant", "content": content}


def gen_read(rng, cid):
    p = rng.choice(PATHS)
    ph = rng.choice(PHRASES["read"])
    content = "[example file content]\nkey = value\n"
    return {"messages": [
        {"role": "system", "content": SYS},
        u(ph.format(p=p)),
        a_tc(cid, "read_text_file", {"file": p}),
        t(cid, content),
        a(f"The file {p} contains a short configuration-style snippet with a "
          f"'key = value' entry. Let me know if you need a specific part explained."),
    ]}


def gen_read_window(rng, cid):
    p = rng.choice(PATHS)
    start = rng.randint(1, 50)
    count = rng.randint(5, 30)
    ph = rng.choice(PHRASES["read_window"])
    return {"messages": [
        {"role": "system", "content": SYS},
        u(ph.format(p=p, a=start, b=start + count)),
        a_tc(cid, "read_text_file", {"file": p, "start_line": start,
                                     "line_count": count, "number_lines": True}),
        t(cid, f"{start}: (line content)\n... ({count} lines shown)"),
        a(f"Here are lines {start}–{start + count - 1} of {p}, numbered. "
          f"Want me to focus on any particular line?"),
    ]}


def gen_search_one(rng, cid):
    p = rng.choice(PATHS)
    pat = rng.choice(PATTERNS)
    line = rng.randint(1, 20)
    ph = rng.choice(PHRASES["search_one"])
    return {"messages": [
        {"role": "system", "content": SYS},
        u(ph.format(p=p, pat=pat)),
        a_tc(cid, "search_in_file", {"pattern": pat, "file": p}),
        t(cid, f"Found pattern '{pat}' in file '{p}' at lines: {line}\n"),
        a(f"'{pat}' appears at line {line} of {p}."),
    ]}


def gen_search_recursive(rng, cid):
    d = rng.choice(DIRS)
    pat = rng.choice(PATTERNS)
    ext = rng.choice(EXTS)
    ph = rng.choice(PHRASES["search_recursive"])
    hits = "\n".join(f"{d}/{rng.choice(['a.py','b.py','c.py'])}:{rng.randint(1,9)}: # {pat}"
                     for _ in range(rng.randint(1, 3)))
    return {"messages": [
        {"role": "system", "content": SYS},
        u(ph.format(d=d, pat=pat, ext=ext)),
        a_tc(cid, "search_pattern_in_files", {"pattern": pat, "directory": d,
                                              "include_extensions": ext}),
        t(cid, hits),
        a(f"Found '{pat}' in {hits.count(chr(10)) + 1} location(s) under {d} "
          f"({ext} files). See the file:line list above."),
    ]}


def gen_write(rng, cid):
    p = rng.choice([x for x in PATHS if x.endswith((".md", ".py", ".txt"))])
    ph = rng.choice(PHRASES["write"])
    body = "# Generated\nSome content here.\n"
    return {"messages": [
        {"role": "system", "content": SYS},
        u(ph.format(p=p) + f"\n\nContent:\n{body}"),
        a_tc(cid, "write_text_file", {"file": p, "content": body}),
        t(cid, f"Wrote {len(body)} bytes to '{p}'"),
        a(f"Done — wrote the content to {p}."),
    ]}


def gen_append(rng, cid):
    p = rng.choice([x for x in PATHS if x.endswith((".log", ".md", ".txt"))])
    line = rng.choice(["done at 5pm", "session ended", "check ok", "build finished"])
    ph = rng.choice(PHRASES["append"])
    return {"messages": [
        {"role": "system", "content": SYS},
        u(ph.format(p=p, pat=line)),
        a_tc(cid, "write_text_file", {"file": p, "content": line + "\n", "append": True}),
        t(cid, f"Appended {len(line) + 1} bytes to '{p}'"),
        a(f"Appended \"{line}\" to {p}."),
    ]}


GENERATORS = [gen_read, gen_read_window, gen_search_one,
              gen_search_recursive, gen_write, gen_append]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--multiplier", type=int, default=8,
                    help="examples per generator (default 8 -> ~150 total)")
    ap.add_argument("--seed", type=int, default=3407)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out = []
    cid = 0
    for gen in GENERATORS:
        for _ in range(args.multiplier):
            cid += 1
            out.append(gen(rng, f"gen_{cid:04d}"))

    rng.shuffle(out)
    with open(OUT, "w", encoding="utf-8") as f:
        for ex in out:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"{len(out)} expanded examples -> {OUT}")


if __name__ == "__main__":
    main()