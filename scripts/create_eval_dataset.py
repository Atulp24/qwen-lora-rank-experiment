
import json
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
EVAL_PATH = PROJECT_DIR / "evaluation" / "eval_dataset.json"

eval_data = [
    {
        "instruction": "Why do machine learning models need training data?",
        "expected_topics": ["patterns", "examples", "learning"]
    },
    {
        "instruction": "Explain the difference between AI and machine learning.",
        "expected_topics": ["artificial intelligence", "subset", "learning"]
    },
    {
        "instruction": "What role do weights play in a neural network?",
        "expected_topics": ["parameters", "connections", "output"]
    },
    {
        "instruction": "Why is the learning rate important during model training?",
        "expected_topics": ["step size", "optimization", "loss"]
    },
    {
        "instruction": "What is the purpose of an optimizer in deep learning?",
        "expected_topics": ["parameters", "gradients", "update"]
    },
    {
        "instruction": "How can a model perform well on training data but poorly on new data?",
        "expected_topics": ["overfitting", "generalization", "unseen"]
    },
    {
        "instruction": "Why do Transformers use attention mechanisms?",
        "expected_topics": ["context", "relationships", "tokens"]
    },
    {
        "instruction": "What happens when text is converted into tokens?",
        "expected_topics": ["tokenization", "tokens", "text"]
    },
    {
        "instruction": "Why is fine-tuning useful for pretrained language models?",
        "expected_topics": ["pretrained", "task", "adapt"]
    },
    {
        "instruction": "What is the purpose of validation data in machine learning?",
        "expected_topics": ["evaluation", "unseen", "parameters"]
    }
]

EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(EVAL_PATH, "w", encoding="utf-8") as f:
    json.dump(eval_data, f, indent=4, ensure_ascii=False)

print("Evaluation dataset created successfully!")
print("Total evaluation questions:", len(eval_data))
print("Saved to:", EVAL_PATH)
