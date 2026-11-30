
import json
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType

# --------------------------------------------------
# Configuration
# --------------------------------------------------

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "data" / "training_data.json"
ADAPTER_DIR = PROJECT_DIR / "adapters" / "rank8"

MAX_LENGTH = 512
EPOCHS = 3
GRAD_ACCUMULATION = 4
LEARNING_RATE = 2e-4

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is required for this experiment.")

device = torch.device("cuda")

print("GPU:", torch.cuda.get_device_name(0))
print("VRAM:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2), "GB")

# --------------------------------------------------
# Load dataset
# --------------------------------------------------

with open(DATA_PATH, "r", encoding="utf-8") as f:
    training_data = json.load(f)

print("Training examples:", len(training_data))

# --------------------------------------------------
# Load tokenizer
# --------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# --------------------------------------------------
# Prepare training examples
# --------------------------------------------------

encoded_data = []

for example in training_data:

    prompt_messages = [
        {"role": "user", "content": example["instruction"]}
    ]

    full_messages = [
        {"role": "user", "content": example["instruction"]},
        {"role": "assistant", "content": example["response"]}
    ]

    prompt_text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True
    )

    full_text = tokenizer.apply_chat_template(
        full_messages,
        tokenize=False,
        add_generation_prompt=False
    )

    prompt_ids = tokenizer(
        prompt_text,
        add_special_tokens=False
    )["input_ids"]

    full_ids = tokenizer(
        full_text,
        add_special_tokens=False,
        truncation=True,
        max_length=MAX_LENGTH
    )["input_ids"]

    prompt_length = min(len(prompt_ids), len(full_ids))

    labels = full_ids.copy()

    # Mask user prompt tokens
    labels[:prompt_length] = [-100] * prompt_length

    # Mask padding is handled later
    encoded_data.append({
        "input_ids": full_ids,
        "labels": labels
    })

print("Tokenization completed.")
print("Example token count:", len(encoded_data[0]["input_ids"]))

# --------------------------------------------------
# Load base model on GPU
# --------------------------------------------------

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16
)

model = model.to(device)

model.config.use_cache = False

# --------------------------------------------------
# Configure Rank-8 LoRA
# --------------------------------------------------

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=[
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj"
    ],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM
)

model = get_peft_model(model, lora_config)

model.print_trainable_parameters()

model.train()

# --------------------------------------------------
# Optimizer
# --------------------------------------------------

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

# --------------------------------------------------
# Training
# --------------------------------------------------

training_losses = []

for epoch in range(EPOCHS):

    total_loss = 0.0
    optimizer.zero_grad(set_to_none=True)
    accumulation_count = 0

    for i, example in enumerate(encoded_data):

        input_ids = torch.tensor(
            example["input_ids"],
            dtype=torch.long,
            device=device
        ).unsqueeze(0)

        labels = torch.tensor(
            example["labels"],
            dtype=torch.long,
            device=device
        ).unsqueeze(0)

        attention_mask = torch.ones_like(input_ids)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )

        loss = outputs.loss

        loss.backward()

        total_loss += loss.item()
        accumulation_count += 1

        del outputs, input_ids, labels, attention_mask

        # Update after accumulated gradients
        if accumulation_count == GRAD_ACCUMULATION or i == len(encoded_data) - 1:

            # Normalize accumulated gradients
            for parameter in model.parameters():
                if parameter.grad is not None:
                    parameter.grad.div_(accumulation_count)

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            accumulation_count = 0

    average_loss = total_loss / len(encoded_data)
    training_losses.append(average_loss)

    print(f"Epoch {epoch + 1}/{EPOCHS} | Average Loss: {average_loss:.4f}")

# --------------------------------------------------
# Save adapter
# --------------------------------------------------

ADAPTER_DIR.mkdir(parents=True, exist_ok=True)

model.save_pretrained(ADAPTER_DIR)
tokenizer.save_pretrained(ADAPTER_DIR)

# --------------------------------------------------
# Save metrics
# --------------------------------------------------

metrics = {
    "model": MODEL_NAME,
    "lora_rank": 8,
    "epochs": EPOCHS,
    "learning_rate": LEARNING_RATE,
    "training_examples": len(training_data),
    "training_losses": training_losses,
    "gpu": torch.cuda.get_device_name(0)
}

with open(ADAPTER_DIR / "training_metrics.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=4)

print("\nRank-8 training completed successfully!")
print("Adapter saved to:", ADAPTER_DIR)
print("Training losses:", training_losses)

# --------------------------------------------------
# Cleanup
# --------------------------------------------------

del model, optimizer
torch.cuda.empty_cache()