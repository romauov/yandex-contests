"""QLoRA fine-tune Qwen3-0.6B on the 10K dataset, then merge back to bf16."""

import gc
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from peft import (
    LoraConfig,
    get_peft_model,
    prepare_model_for_kbit_training,
    TaskType,
    PeftModel,
)

MODEL_DIR = "./weights"
LORA_DIR = "./lora-adapter"
OUTPUT_DIR = "./weights-merged"

SYSTEM_PROMPT = (
    "Ты — школьный учитель. Отвечай на вопросы учеников понятно и структурированно.\n"
    "Правила оформления ответа:\n"
    "1. Используй LaTeX для математических формул: $...$ для inline, $$...$$ для display.\n"
    "2. Химические реакции оформляй в LaTeX с символом \\to.\n"
    "3. Разбивай решение на шаги, используй нумерацию (1., 2., 3.) или маркированные списки.\n"
    "4. Если вопрос на русском — отвечай на русском; если на английском — на английском.\n"
    "5. Будь точным: давай конкретный ответ, а не общие рассуждения.\n"
    "6. Если в вопросе есть варианты ответов — выбери правильный и объясни почему."
)

RESPONSE_TEMPLATE_IDS = [151644, 77091]  # <|im_start|>assistant


class CompletionCollator:
    """Mask all tokens before <|im_start|>assistant (inclusive)."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        batch = self.tokenizer.pad(features, return_tensors="pt", padding=True)
        labels = batch["input_ids"].clone()

        for i in range(labels.shape[0]):
            ids = labels[i].tolist()
            # Find the first occurrence of the response template
            pos = -1
            for j in range(len(ids) - len(RESPONSE_TEMPLATE_IDS) + 1):
                if ids[j:j + len(RESPONSE_TEMPLATE_IDS)] == RESPONSE_TEMPLATE_IDS:
                    pos = j
                    break
            if pos >= 0:
                labels[i, :pos + len(RESPONSE_TEMPLATE_IDS)] = -100
            else:
                labels[i, :] = -100
            # Mask padding tokens
            labels[i][batch["attention_mask"][i] == 0] = -100

        batch["labels"] = labels
        return batch


def format_chat(query, answer=None):
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    messages.append({"role": "user", "content": query})
    if answer is not None:
        messages.append({"role": "assistant", "content": answer})
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=(answer is None),
        enable_thinking=False,
    )


# ── 1. Load tokenizer ──────────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, use_fast=True)

# ── 2. Load & format dataset ──────────────────────────────────────────────────
df = pd.read_parquet("dataset_ml_challenge.parquet")
texts = [format_chat(row["query"], row["answer"]) for _, row in df.iterrows()]
dataset = Dataset.from_dict({"text": texts})
print(f"Dataset: {len(dataset)} examples")

# Tokenize
def tok_fn(examples):
    return tokenizer(examples["text"], truncation=True, max_length=2048)

dataset = dataset.map(tok_fn, batched=True, remove_columns=["text"])
print(f"Example tokens: {len(dataset[0]['input_ids'])}")

# ── 3. QLoRA training ─────────────────────────────────────────────────────────
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR,
    quantization_config=bnb_config,
    device_map="auto",
    torch_dtype=torch.bfloat16,
)
model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

training_args = TrainingArguments(
    output_dir="./training-checkpoints",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    num_train_epochs=1,
    learning_rate=2e-4,
    bf16=True,
    logging_steps=10,
    save_strategy="epoch",
    save_total_limit=2,
    remove_unused_columns=False,
    dataloader_num_workers=4,
    optim="adamw_8bit",
    report_to="none",
    gradient_checkpointing=True,
)

collator = CompletionCollator(tokenizer)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=collator,
)

print("Starting training...")
trainer.train()
print("Saving LoRA adapter...")
trainer.save_model(LORA_DIR)
tokenizer.save_pretrained(LORA_DIR)

# ── 4. Clean up for merge ─────────────────────────────────────────────────────
del model, trainer
gc.collect()
torch.cuda.empty_cache()

# ── 5. Merge LoRA into bf16 base model ────────────────────────────────────────
print("Loading base model in bf16 for merge...")
base_model = AutoModelForCausalLM.from_pretrained(
    MODEL_DIR,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)

print("Loading LoRA adapter...")
peft_model = PeftModel.from_pretrained(base_model, LORA_DIR)

print("Merging...")
merged = peft_model.merge_and_unload()

print(f"Saving merged model to {OUTPUT_DIR}...")
merged.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("Done!")
