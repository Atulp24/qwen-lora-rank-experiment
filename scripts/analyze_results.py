
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# Configuration
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

SCORES_PATH = PROJECT_DIR / "evaluation" / "human_evaluation_scored.csv"
RESULTS_DIR = PROJECT_DIR / "results"

SUMMARY_PATH = RESULTS_DIR / "evaluation_summary.csv"
CRITERIA_CHART_PATH = RESULTS_DIR / "criteria_comparison.png"
OVERALL_CHART_PATH = RESULTS_DIR / "overall_comparison.png"
IMPROVEMENT_PATH = RESULTS_DIR / "improvement_over_base.csv"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# Load scoring data
# --------------------------------------------------

df = pd.read_csv(SCORES_PATH)

criteria = [
    "accuracy",
    "completeness",
    "relevance",
    "clarity"
]

# Calculate per-model average scores
summary = df.groupby("model")[criteria].mean()

summary["overall_score"] = summary[criteria].mean(axis=1)

summary = summary.round(3)

# Consistent model order
model_order = ["base", "rank4", "rank8"]
summary = summary.reindex(model_order)

# --------------------------------------------------
# Save summary
# --------------------------------------------------

summary.to_csv(SUMMARY_PATH)

print("\nAverage scores:")
print(summary.to_string())

# --------------------------------------------------
# Calculate improvement over Base
# --------------------------------------------------

base_score = summary.loc["base", "overall_score"]

improvements = {}

for model_name in ["rank4", "rank8"]:

    model_score = summary.loc[model_name, "overall_score"]

    percentage_improvement = (
        (model_score - base_score) / base_score
    ) * 100

    improvements[model_name] = round(
        percentage_improvement, 2
    )

improvement_df = pd.DataFrame(
    list(improvements.items()),
    columns=["model", "improvement_percent"]
)

improvement_df.to_csv(
    IMPROVEMENT_PATH,
    index=False
)

print("\nPercentage improvement over Base:")
print(improvement_df.to_string(index=False))

# --------------------------------------------------
# Chart 1: Overall comparison
# --------------------------------------------------

overall_scores = summary["overall_score"]

plt.figure(figsize=(8, 5))
overall_scores.plot(kind="bar")
plt.title("Overall Human Evaluation Scores")
plt.ylabel("Average Score (1-5)")
plt.xlabel("Model")
plt.ylim(0, 5)
plt.tight_layout()
plt.savefig(OVERALL_CHART_PATH, dpi=300)
plt.close()

# --------------------------------------------------
# Chart 2: Criteria comparison
# --------------------------------------------------

criteria_scores = summary[criteria]

plt.figure(figsize=(9, 5))
criteria_scores.T.plot(kind="bar")
plt.title("Model Comparison by Evaluation Criterion")
plt.ylabel("Average Score (1-5)")
plt.xlabel("Evaluation Criterion")
plt.ylim(0, 5)
plt.tight_layout()
plt.savefig(CRITERIA_CHART_PATH, dpi=300)
plt.close()

# --------------------------------------------------
# Final output
# --------------------------------------------------

print("\nQuantitative analysis completed!")

print("Summary CSV:", SUMMARY_PATH)
print("Overall chart:", OVERALL_CHART_PATH)
print("Criteria chart:", CRITERIA_CHART_PATH)
print("Improvement CSV:", IMPROVEMENT_PATH)
