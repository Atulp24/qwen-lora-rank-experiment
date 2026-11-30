
import json
import gc
import torch
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

# --------------------------------------------------
# Configuration
# --------------------------------------------------

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

PROJECT_DIR = Path(__file__).resolve().parent.parent

RANK4_DIR = PROJECT_DIR / "adapters" / "rank4"
RANK8_DIR = PROJECT_DIR / "adapters" / "rank8"

EVAL_PATH = PROJECT_DIR / "evaluation" / "eval_dataset.json"
OUTPUT_PATH = PROJECT_DIR / "evaluation" / "evaluation_results.json"

MAX_NEW_TOKENS = 150

if not torch.cuda.is_available():
    raise RuntimeError("CUDA GPU is required for this evaluation.")

device = "cuda"

print("GPU:", torch.cuda.get_device_name(0))

# --------------------------------------------------
# Load evaluation dataset
# --------------------------------------------------

with open(EVAL_PATH, "r", encoding="utf-8") as f:
    evaluation_data = json.load(f)

print("Evaluation questions:", len(evaluation_data))

# --------------------------------------------------
# Load tokenizer
# --------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# --------------------------------------------------
# Generate response
# --------------------------------------------------

def generate_answer(model, instruction):

    messages = [
        {"role": "user", "content": instruction}
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    prompt_length = inputs["input_ids"].shape[1]

    generated_tokens = outputs[0][prompt_length:]

    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    del inputs, outputs, generated_tokens

    return response.strip()

# --------------------------------------------------
# Evaluate one model
# --------------------------------------------------

def evaluate_model(model_name, adapter_path=None):

    print("\n" + "=" * 50)
    print("Evaluating:", model_name)
    print("=" * 50)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float16
    )

    model = model.to(device)

    if adapter_path is not None:
        model = PeftModel.from_pretrained(
            model,
            adapter_path
        )

    model.eval()

    results = []

    for index, example in enumerate(evaluation_data, start=1):

        answer = generate_answer(
            model,
            example["instruction"]
        )

        result = {
            "question_id": index,
            "question": example["instruction"],
            "expected_topics": example["expected_topics"],
            "response": answer
        }

        results.append(result)

        print(f"\nQuestion {index}/{len(evaluation_data)}")
        print("Question:", example["instruction"])
        print("Response:", answer)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    return results

# --------------------------------------------------
# Run all evaluations
# --------------------------------------------------

all_results = {}

all_results["base"] = evaluate_model(
    "Base Model"
)

all_results["rank4"] = evaluate_model(
    "Rank-4",
    RANK4_DIR
)

all_results["rank8"] = evaluate_model(
    "Rank-8",
    RANK8_DIR
)

# --------------------------------------------------
# Save results
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(
        all_results,
        f,
        indent=4,
        ensure_ascii=False
    )

print("\n" + "=" * 50)
print("EVALUATION COMPLETED SUCCESSFULLY!")
print("Results saved to:", OUTPUT_PATH)
print("=" * 50)