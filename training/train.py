"""Train a LoRA adapter on the files-tools dataset (Unsloth, GGUF base).

Usage:
    python train.py            # local run (RTX 5070 Ti, offload auto)
    # or upload dataset.jsonl to a free Colab/Kaggle T4 notebook and run there.
"""
import json

from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig

MAX_SEQ_LENGTH = 2048  # start small; raise after checking VRAM usage

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="unsloth/Qwen4-35B-A3B-GGUF",
    gguf_file="UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-01-of-02.gguf",
    gguf_packed=True,        # keep GGUF blocks packed (saves memory)
    offload_layers="auto",   # GPU first, then system RAM, then SSD
    max_seq_length=MAX_SEQ_LENGTH,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=16,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    lora_alpha=16,
    lora_dropout=0,
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=3407,
)


def to_prompt(example):
    """Render messages with the GGUF's own chat template (tool calls included)."""
    return tokenizer.apply_chat_template(
        example["messages"], tokenize=False, add_generation_prompt=False
    )


# Full training set: hand-crafted + mined from sessions + template-expanded.
# Use "dataset.jsonl" instead to train on the 19 curated examples only.
DATASET = "train_full.jsonl"

with open(DATASET, encoding="utf-8") as f:
    data = [json.loads(line) for line in f if line.strip()]
print(f"Loaded {len(data)} examples from {DATASET}")

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=data,
    dataset_text_field=None,
    formatting_func=to_prompt,
    args=SFTConfig(
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,   # effective batch 4 for first run
        num_train_epochs=3,
        learning_rate=2e-4,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        logging_steps=1,
        output_dir="out-qwen4-files-lora",
        save_strategy="epoch",
    ),
)

trainer.train()

model.save_pretrained("qwen4-files-lora")
tokenizer.save_pretrained("qwen4-files-lora")
model.save_pretrained_gguf("qwen4-files-lora-gguf", tokenizer)  # for llama-server --lora
print("Saved adapter to qwen4-files-lora/ and GGUF adapter to qwen4-files-lora-gguf/")