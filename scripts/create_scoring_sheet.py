
import json
import csv
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

RESULTS_PATH = PROJECT_DIR / "evaluation" / "evaluation_results.json"
SCORING_PATH = PROJECT_DIR / "evaluation" / "human_evaluation.csv"

with open(RESULTS_PATH, "r", encoding="utf-8") as f:
    evaluation_results = json.load(f)

criteria = [
    "accuracy",
    "completeness",
    "relevance",
    "clarity"
]

rows = []

for model_name, results in evaluation_results.items():

    for result in results:

        row = {
            "model": model_name,
            "question_id": result["question_id"],
            "question": result["question"],
            "response": result["response"],
            "accuracy": "",
            "completeness": "",
            "relevance": "",
            "clarity": "",
            "overall_score": ""
        }

        rows.append(row)

SCORING_PATH.parent.mkdir(parents=True, exist_ok=True)

fieldnames = [
    "model",
    "question_id",
    "question",
    "response",
    "accuracy",
    "completeness",
    "relevance",
    "clarity",
    "overall_score"
]

with open(SCORING_PATH, "w", encoding="utf-8-sig", newline="") as f:

    writer = csv.DictWriter(f, fieldnames=fieldnames)

    writer.writeheader()
    writer.writerows(rows)

print("Human evaluation scoring sheet created!")
print("Total responses:", len(rows))
print("Saved to:", SCORING_PATH)
