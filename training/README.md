# Tool-use fine-tuning dataset — files tools

Starter dataset to improve Qwen4-35B-A3B's tool usage for the harness file
tools (`src/tools/files.py`).

## Tools covered

| Tool | Purpose |
|---|---|
| `read_text_file(file, start_line, line_count, number_lines, max_file_bytes, checksum)` | Read a text file, optionally a line window |
| `write_text_file(file, content, overwrite, append)` | Write/append a text file |
| `search_in_file(pattern, file)` | Find line numbers of a pattern in one file |
| `search_pattern_in_files(pattern, directory, include_extensions, exclude_extensions, exclude_glob, exclude_dirs, max_file_bytes)` | Recursive grep |
| `replace_string_in_file(path, old_string, new_string, expected_replacements)` | Exact string replacement |

## Format

One JSON object per line. `messages` follows the OpenAI chat format the
harness uses (system / user / assistant with `tool_calls` / tool results).
At training time these are rendered with Qwen4's chat template + tool-call
format (Unsloth takes the template from the GGUF automatically).

## Example categories

- `single_*` — one tool call answers the request
- `chain_*` — multi-step (search → read window → replace)
- `negative_*` — no tool call needed (restraint examples)
- `error_*` — tool returns an error, model recovers gracefully
- `anti-loop_*` — recovery patterns learned from a real looping session
  (avatar_module session 2026-12-12):
  - **failed replace (unicode mismatch)** → re-read the exact line, copy
    text verbatim, retry once — never repeat the same failed edit
  - **no-op edit** (identical old/new strings) → detect and restate the
    real change instead of re-running
  - **silent insertion failure** → verify with `search_in_file` after every
    edit; if it didn't stick, change approach (line-based insert) instead
    of repeating
  - **test filter matches 0 tests** → the test isn't in the binary; check
    the source rather than re-running the same command
  - **command timeout** → raise timeout / narrow scope instead of retrying
    the identical command
  - **no redundant re-reads** of regions already in context
  - **ASCII anchors** for edits in files containing unicode (×, →, …)

## Evaluation

`eval_tools.py` runs 9 test cases (6 tool-use + 3 negative/restraint)
against any OpenAI-compatible endpoint and scores PASS/FAIL:

```bash
# baseline (before LoRA) — uses "llamacpp-qwen4" from models.json
python eval_tools.py --out results-before.json

# after loading the LoRA in llama-server (--lora qwen4-files-lora-gguf.gguf)
python eval_tools.py --out results-after.json

# compare
diff <(python -c "import json;[print(r['name'],r['passed']) for r in json.load(open('results-before.json'))]") \
     <(python -c "import json;[print(r['name'],r['passed']) for r in json.load(open('results-after.json'))]")
```

Checks: expected tool name + key arguments for tool cases; **no** tool call
for negative cases. `temperature=0` for deterministic runs.

## Python environments

| Script | Environment | Why |
|---|---|---|
| `eval_tools.py` | **any Python 3** (e.g. system `python3` 3.12) | pure stdlib (`urllib`, `json`) — no deps |
| `train.py` | **Unsloth Studio venv**: `/home/max/.unsloth/studio/unsloth_studio/bin/python` | has unsloth 2026.12.8, torch 2.13 cu130 (CUDA ✓), transformers, trl, peft, gguf 0.19 |

Do **not** use the harness venv (`/home/max/workspace/liveai/.liveai-cpu`) —
it has torch but no `unsloth`.

```bash
# training with the Studio venv
cd /home/max/workspace/liveai/training
/home/max/.unsloth/studio/unsloth_studio/bin/python train.py

# or activate it first
source /home/max/.unsloth/studio/unsloth_studio/bin/activate
python train.py

# evaluation with system python (no activation needed)
python3 eval_tools.py --out results-before.json
```

## Unsloth Studio GUI training

Unsloth Studio is already installed (`unsloth studio` → http://127.0.0.1:8).
For the GUI, use **`dataset_sharegpt.jsonl`** — the same 12 examples converted
to ShareGPT format (`conversations` with `from`/`value` turns), which Studio
auto-detects on upload:

- `human` = user turn
- `gpt` = assistant turn; tool calls are embedded as JSON
  `{"name": ..., "arguments": {...}}` in the text
- `observation` = tool result
- `system` field carries the system prompt per example

GUI workflow matching `train.py`:

1. **Unsloth** page → select model `Qwen4-35B-A3B-GGUF` (`UD-Q4_K_XL`),
   enable packed GGUF + layer offload ("auto").
2. Upload `dataset_sharegpt.jsonl`.
3. Hyperparameters: LoRA rank **16**, alpha **16**, target the attention +
   MLP linear layers, dropout 0, batch size **1**, gradient accumulation
   **4**, epochs **3**, learning rate **2e-4**, cosine scheduler, seed 3407.
4. Train, then **Export** → GGUF / Llama.cpp → **LoRA Only** → load in
   llama-server with `--lora`.

Note: if the GUI's tool-call rendering differs from the embedded JSON style,
prefer `train.py` (it renders with the GGUF's own chat template, guaranteeing
the exact Qwen4 tool-call format).

## Dataset pipeline (1 + 4: mining + template expansion)

| File | Examples | Source |
|---|---|---|
| `dataset.jsonl` | 19 | hand-crafted (incl. anti-loop cases) |
| `mined_examples.jsonl` | 16 | `mine_sessions.py` — real failures extracted from `.liveai/sessions/*.json` logs (read errors, tool errors, repeated calls) with corrected recovery turns |
| `expanded_examples.jsonl` | 72 | `expand_templates.py` — phrasing/path/argument variations of the 6 core intents |
| **`train_full.jsonl`** | **96** | merged + deduplicated → **what `train.py` trains on** |
| `dataset_sharegpt.jsonl` | 96 | ShareGPT conversion of `train_full.jsonl` for the Studio GUI |

Regenerate everything:

```bash
python3 mine_sessions.py                          # scan session logs
python3 expand_templates.py --multiplier 12       # template variations
# merge step: see train.py header / rebuild train_full.jsonl
```

Honest caveat: 96 examples is still a **pipeline-validation** scale dataset —
enough to prove the loop works end-to-end and measure eval deltas, but for a
production-grade tool-use model you'll want to grow `mined_examples.jsonl`
(keep using the harness; every failed/looping session is fuel) and add
synthetic generation from a strong model.

## Next steps

1. Expand to ~20–50 examples (vary phrasings, paths, edge cases).
2. Train with Unsloth `SFTTrainer` (attention LoRA, r=16, 1–3 epochs).
3. Export LoRA GGUF, load with `llama-server --lora`.
4. Evaluate against the harness before/after.