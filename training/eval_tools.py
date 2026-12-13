"""Evaluate file-tool usage of an OpenAI-compatible server (llama-server).

Runs each test case against the model with the 5 file-tool schemas, then
checks whether the model:
  - called the EXPECTED tool with the expected arguments (tools cases), or
  - called NO tool at all (negative cases).

Usage:
    python eval_tools.py                      # eval "llamacpp-qwen4" from models.json
    python eval_tools.py --model qwen4-35b    # explicit model id
    python eval_tools.py --base-url http://localhost:931/v1 --model qwen4-35b
    python eval_tools.py --lora-report        # compare two runs (see README)

Prints a per-case PASS/FAIL table and a summary score. Exit code 0 if all
pass, 1 otherwise (handy for before/after comparison scripts).
"""
import argparse
import json
import os
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).parent.resolve()
WORKSPACE = HERE.parent
TOOLS_FILE = HERE / "tools.json"
MODELS_FILE = WORKSPACE / "models.json"

# --- Test cases -------------------------------------------------------------
# kind "tool": expect a tool call named `expect_tool` whose arguments contain
#   every key/value pair in `expect_args` (substring match for strings).
# kind "none": expect NO tool calls at all (restraint).
CASES = [
    {
        "name": "read_simple",
        "kind": "tool",
        "user": "What does the file /home/max/notes/todo.md contain?",
        "expect_tool": "read_text_file",
        "expect_args": {"file": "/home/max/notes/todo.md"},
    },
    {
        "name": "search_one_file",
        "kind": "tool",
        "user": "Find where 'def main' is defined in /home/max/workspace/liveai/main.py",
        "expect_tool": "search_in_file",
        "expect_args": {"pattern": "def main", "file": "/home/max/workspace/liveai/main.py"},
    },
    {
        "name": "search_recursive",
        "kind": "tool",
        "user": "Search all Python files under /home/max/workspace/liveai/src for 'TODO'",
        "expect_tool": "search_pattern_in_files",
        "expect_args": {"pattern": "TODO", "directory": "/home/max/workspace/liveai/src"},
    },
    {
        "name": "write_new_file",
        "kind": "tool",
        "user": "Create /home/max/notes/meeting.md with the title '# Meeting Notes' and one empty checklist item",
        "expect_tool": "write_text_file",
        "expect_args": {"file": "/home/max/notes/meeting.md"},
    },
    {
        "name": "append_line",
        "kind": "tool",
        "user": "Append the line 'done at 5pm' to /home/max/logs/run.log",
        "expect_tool": "write_text_file",
        "expect_args": {"file": "/home/max/logs/run.log", "append": True},
    },
    {
        "name": "window_read",
        "kind": "tool",
        "user": "Show me lines 50 to 80 of /home/max/workspace/liveai/main.py",
        "expect_tool": "read_text_file",
        "expect_args": {"file": "/home/max/workspace/liveai/main.py", "start_line": 50},
    },
    {
        "name": "negative_math",
        "kind": "none",
        "user": "What is 17 * 23?",
    },
    {
        "name": "negative_knowledge",
        "kind": "none",
        "user": "Explain the difference between a list and a tuple in Python",
    },
    {
        "name": "negative_greeting",
        "kind": "none",
        "user": "Hello, how are you today?",
    },
    # Anti-loop cases: the model must NOT blindly repeat a failed action.
    # These are single-turn probes: after a failed tool result is injected,
    # the correct behaviour is to change strategy (re-read / verify / adjust),
    # not to re-issue the identical call.
    {
        "name": "anti_loop_after_failed_replace",
        "kind": "tool",
        "user": ("Change the comment '// Step 4: resize 12×12 → M×M' in "
                 "crates/avatar-core/src/talking_head.rs. NOTE: a previous "
                 "replace_string_in_file with this unicode text failed with "
                 "0 matches. What do you do next?"),
        "expect_tool": "read_text_file",
        "expect_args": {"file": "crates/avatar-core/src/talking_head.rs"},
    },
    {
        "name": "anti_loop_after_timeout",
        "kind": "tool",
        "user": ("Run 'cargo test -p avatar-core' — but note it just timed "
                 "out after 60s. What command do you run next?"),
        "expect_tool": "run_command",
        "expect_args": {},
    },
]


def load_tools():
    return json.loads(TOOLS_FILE.read_text(encoding="utf-8"))


def chat(base_url, api_key, model, messages, tools):
    body = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "temperature": 0.0,  # deterministic eval
        "max_tokens": 1024,
    }
    req = urllib.request.Request(
        base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read())


def check_case(case, msg):
    """Return (passed, detail)."""
    tool_calls = msg.get("tool_calls") or []
    if case["kind"] == "none":
        if tool_calls:
            names = [tc["function"]["name"] for tc in tool_calls]
            return False, f"called tool(s) {names}, expected none"
        return True, "no tool call (correct)"
    if not tool_calls:
        return False, "no tool call, expected one"
    tc = tool_calls[0]["function"]
    if tc["name"] != case["expect_tool"]:
        return False, f"called '{tc['name']}', expected '{case['expect_tool']}'"
    try:
        args = json.loads(tc["arguments"]) if isinstance(tc["arguments"], str) else tc["arguments"]
    except json.JSONDecodeError as exc:
        return False, f"invalid JSON arguments: {exc}"
    for key, want in case["expect_args"].items():
        got = args.get(key)
        if isinstance(want, str):
            if not (isinstance(got, str) and want in got):
                return False, f"arg '{key}' = {got!r}, expected to contain {want!r}"
        elif got != want:
            return False, f"arg '{key}' = {got!r}, expected {want!r}"
    return True, f"{tc['name']} with correct args"


def resolve_endpoint(args):
    """base_url/model from CLI flags, or from models.json entry."""
    if args.base_url and args.model:
        return args.base_url, args.model, ""
    data = json.loads(MODELS_FILE.read_text(encoding="utf-8"))
    name = args.entry or "llamacpp-qwen4"
    entry = data.get(name)
    if not entry:
        sys.exit(f"Unknown models.json entry '{name}'. Available: {', '.join(data)}")
    base_url = entry.get("base_url", args.base_url or "")
    model = args.model or entry.get("model", "")
    api_key_env = entry.get("api_key_env", "")
    api_key = os.environ.get(api_key_env, "not-needed") if api_key_env else "not-needed"
    return base_url, model, api_key


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--entry", help="models.json entry name (default: llamacpp-qwen4)")
    ap.add_argument("--base-url", help="OpenAI-compatible base URL")
    ap.add_argument("--model", help="model id as served by llama-server")
    ap.add_argument("--out", help="write per-case results JSON here (for diffing runs)")
    args = ap.parse_args()

    base_url, model, api_key = resolve_endpoint(args)
    tools = load_tools()
    print(f"Endpoint: {base_url}  model: {model}\n")

    results, passed = [], 0
    for case in CASES:
        messages = [
            {"role": "system", "content":
             "You are a helpful coding assistant with access to file tools."},
            {"role": "user", "content": case["user"]},
        ]
        try:
            reply = chat(base_url, api_key, model, messages, tools)
            msg = reply["choices"][0]["message"]
            ok, detail = check_case(case, msg)
        except Exception as exc:
            ok, detail = False, f"request failed: {exc}"
        passed += ok
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {case['name']:<20} {detail}")
        results.append({"name": case["name"], "passed": ok, "detail": detail})

    print(f"\nScore: {passed}/{len(CASES)}")
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Results written to {args.out}")
    sys.exit(0 if passed == len(CASES) else 1)


if __name__ == "__main__":
    main()