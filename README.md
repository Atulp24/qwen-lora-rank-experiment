Qwen2.5-0.5B-Instruct LoRA Fine-Tuning Experiment
A small-scale post-training experiment comparing Rank-4 and Rank-8 LoRA adapters fine-tuned on Qwen2.5-0.5B-Instruct. The project includes GPU-based training, response evaluation, provisional human scoring, and quantitative comparison.
Scope: This is a preliminary experiment on a small dataset and evaluation set. The results are exploratory and should not be interpreted as evidence of robust or statistically significant generalization.

Experiment at a Glance
Item	Details
Base model	Qwen/Qwen2.5-0.5B-Instruct
Method	Low-Rank Adaptation (LoRA)
Adapter ranks	4 and 8
Training examples	15
Evaluation prompts	10
Epochs	3
Learning rate	2e-4
Max sequence length	512
Training precision	FP16
GPU	NVIDIA GeForce RTX 2050 (4 GB VRAM)
Evaluation	Provisional 1–5 human-assigned scores


Objectives
- Practice parameter-efficient fine-tuning of an instruction-tuned language model.
- Train and compare LoRA adapters with ranks 4 and 8.
- Compare training-loss trends.
- Evaluate responses from the base model and both adapters.
- Analyze response accuracy, completeness, relevance, and clarity.
- Document results and limitations.
Repository Structure
qwen-lora-experiment/
├── adapters/
│   ├── rank4/
│   └── rank8/
├── data/
│   └── training_data.json
├── evaluation/
│   ├── eval_dataset.json
│   ├── evaluation_results.json
│   └── human_evaluation_scored.csv
├── results/
│   ├── evaluation_summary.csv
│   ├── improvement_over_base.csv
│   ├── overall_comparison.png
│   └── criteria_comparison.png
├── scripts/
│   ├── train_rank4.py
│   ├── train_rank8.py
│   ├── evaluate_models.py
│   ├── create_scoring_sheet.py
│   └── analyze_results.py
└── reports/
    └── experiment_report.md
Directory contents may evolve as the project is cleaned up and published. Large model or adapter files may be excluded from version control.
Methodology
Base model
Qwen/Qwen2.5-0.5B-Instruct
Training data
The dataset contains 15 instruction-response examples covering introductory machine-learning and deep-learning topics such as neural networks, backpropagation, gradient descent, Adam, loss, regularization, Transformers, attention, tokenization, fine-tuning, and data preprocessing.
LoRA configuration
Parameter	Value
Rank (r)	4 or 8
Alpha	16
Dropout	0.05
Bias	none
Target modules	q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
Task type	CAUSAL_LM
Epochs	3
Learning rate	2e-4
Max sequence length	512
Gradient accumulation	4
Gradient clipping	1.0
Precision	FP16


The adapters were trained separately, using the same dataset and training settings, with the rank as the intended comparison variable.
Training Results
Rank-4
Epoch	Average training loss
1	1.5635
2	1.0759
3	0.7324


- Trainable parameters: 2,199,552
- Total parameters: 496,232,320
- Trainable parameter percentage: ~0.4433%
Rank-8
Epoch	Average training loss
1	1.4947
2	0.8077
3	0.4152


- Trainable parameters: 4,399,104
- Total parameters: 498,431,872
- Trainable parameter percentage: ~0.8826%
Both adapters showed declining training loss across the three epochs. Rank-8 had the lower final training loss in this run; this alone does not demonstrate superior generalization.
Evaluation
The base model, Rank-4, and Rank-8 were evaluated on the same 10 prompts. Generation used deterministic decoding (do_sample=False) with up to 150 new tokens.

The questions used different wording from the training prompts, but covered related subject matter. This is a small paraphrase/generalization test rather than an independent benchmark.

Responses were scored provisionally from 1 to 5 on:
- Accuracy
- Completeness
- Relevance
- Clarity
The overall score is the arithmetic mean of the four criteria. These scores were preliminary subjective assessments, not independent annotator ratings.
Score comparison
Model	Accuracy	Completeness	Relevance	Clarity	Overall
Base	3.20	3.10	4.80	3.40	3.625
Rank-4	3.70	3.60	4.90	3.90	4.025
Rank-8	3.70	3.70	4.90	4.00	4.075


Relative change in overall score vs. Base
Model	Relative change
Rank-4	+11.03%
Rank-8	+12.41%


These percentages represent relative changes in the provisional overall mean score, not objective benchmark improvements.
Visual Results
Overall score

Criteria comparison

Findings
- Both LoRA adapters received higher aggregate provisional scores than the base model on this evaluation.
- Rank-4 and Rank-8 received the same average accuracy and relevance scores.
- Rank-8 had slightly higher completeness and clarity scores.
- The overall score difference between Rank-4 and Rank-8 was 0.05, which is too small to support a strong preference.
- Rank-8 also had a lower final training loss, but this is not evidence by itself of better performance on unseen data.
Limitations
- The training dataset contains only 15 examples.
- Evaluation uses only 10 prompts.
- Training and evaluation topics overlap.
- Scoring is subjective and provisional.
- No multiple independent annotators or inter-rater reliability analysis were used.
- No standardized external benchmark or statistical significance analysis was performed.
Future Work
- Expand the dataset and improve coverage and quality.
- Develop a larger held-out evaluation set with less topic and content overlap.
- Obtain scores from multiple independent annotators.
- Investigate objective metrics and carefully validated graders.
- Explore dataset mixtures, sampling, and additional LoRA ranks.
- Run a separate preference-optimization experiment (e.g., DPO).
- Evaluate robustness and generalization beyond the training topics.
Project Report
See [experiment_report.md](reports/experiment_report.md) for the detailed experiment report.
Reproducing the Experiment
1. Set up the Python environment with compatible PyTorch, Transformers, PEFT, and related dependencies.
2. Ensure GPU/CUDA is available if reproducing the GPU run.
3. Review the scripts and dataset files.
4. Run the Rank-4 and Rank-8 training scripts.
5. Run the evaluation script.
6. Prepare and review the human scoring file.
7. Run the quantitative analysis script.
Exact reproduction may depend on package versions, random seeds, hardware, and training-loop implementation.
Acknowledgements
- Qwen team for the Qwen2.5 model.
- Hugging Face Transformers and PEFT ecosystem.
This repository is an educational and portfolio experiment documenting hands-on work with language-model fine-tuning and evaluation.