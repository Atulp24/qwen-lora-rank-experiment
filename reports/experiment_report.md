# Qwen2.5-0.5B-Instruct LoRA Fine-Tuning: Rank-4 vs Rank-8

## Abstract

This project explores parameter-efficient fine-tuning (PEFT) of the Qwen2.5-0.5B-Instruct language model using Low-Rank Adaptation (LoRA). Two adapters (rank 4 and rank 8) were trained on a small instruction dataset and compared with the base model using a 10-question evaluation set and a provisional human-scoring rubric. Both adapters received higher average scores than the base model in this preliminary evaluation. Rank-8 achieved the highest aggregate score, though its difference from Rank-4 was small. Results should be interpreted cautiously due to the small training and evaluation sets and the subjective nature of the scores.

## 1. Objective

- Fine-tune an instruction-following language model using LoRA.
- Compare adapters with ranks 4 and 8.
- Observe training-loss behavior.
- Compare the base model and adapters using human-assigned scores for accuracy, completeness, relevance, and clarity.
- Document the experimental setup, findings, limitations, and possible next experiments.

## 2. Model and Hardware

- **Base model:** `Qwen/Qwen2.5-0.5B-Instruct`
- **Training framework:** PyTorch, Transformers, PEFT
- **Hardware used for training and evaluation:** NVIDIA GeForce RTX 2050 (4 GB VRAM)
- **Training precision:** FP16
- **CUDA:** GPU-based execution
- **Training dataset:** 15 instruction/response examples

## 3. Dataset

The training dataset contained 15 examples covering introductory machine-learning and deep-learning concepts, including:

- Machine learning and deep learning
- Neural networks
- Backpropagation
- Gradient descent
- Adam optimizer
- Loss functions
- Overfitting and underfitting
- Regularization
- Transformers and self-attention
- Tokenization
- Fine-tuning
- Data preprocessing

The evaluation dataset contained 10 questions with wording different from the training prompts. The questions addressed related concepts, so this should be treated as a small paraphrase/generalization test rather than a fully independent benchmark.

## 4. Fine-Tuning Method

LoRA was used to train a small set of adapter parameters while leaving the base model weights frozen.

### Shared configuration

| Parameter | Value |
|---|---|
| Model | Qwen2.5-0.5B-Instruct |
| Maximum sequence length | 512 |
| Epochs | 3 |
| Learning rate | 0.0002 (2e-4) |
| Gradient accumulation steps | 4 |
| Maximum gradient norm | 1.0 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| Bias | none |
| Task | CAUSAL_LM |
| Precision | FP16 |
| Target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |

### Rank comparison

| Configuration | LoRA rank (r) |
|---|---:|
| Rank-4 | 4 |
| Rank-8 | 8 |

The two adapters were trained separately using the same base model, dataset, and training settings, with LoRA rank as the intended experimental variable.

## 5. Training Results

### Rank-4

| Epoch | Average training loss |
|---|---:|
| 1 | 1.5635 |
| 2 | 1.0759 |
| 3 | 0.7324 |

Trainable parameters: 2,199,552  
Total parameters: 496,232,320  
Trainable parameter percentage: approximately 0.4433%

Adapter location: `adapters/rank4`

### Rank-8

| Epoch | Average training loss |
|---|---:|
| 1 | 1.4947 |
| 2 | 0.8077 |
| 3 | 0.4152 |

Trainable parameters: 4,399,104  
Total parameters: 498,431,872  
Trainable parameter percentage: approximately 0.8826%

Adapter location: `adapters/rank8`

Both experiments showed a decrease in average training loss across epochs. Rank-8 achieved a lower final training loss than Rank-4 in this run. Training loss alone does not establish improved generalization or quality.

## 6. Evaluation Methodology

The base model, Rank-4 adapter, and Rank-8 adapter were evaluated on the same set of 10 prompts. Generation was deterministic (`do_sample=False`) with a maximum of 150 new tokens.

The responses were assigned provisional scores on a 1–5 scale using four criteria:

- **Accuracy:** factual correctness
- **Completeness:** adequacy of the answer
- **Relevance:** how directly the answer addressed the prompt
- **Clarity:** readability and clarity

The overall score is the mean of these four criteria. The scores represent a preliminary subjective assessment of the generated answers and are not independent evaluator ratings or statistically validated measurements.

## 7. Human Evaluation Results

### Mean scores

| Model | Accuracy | Completeness | Relevance | Clarity | Overall |
|---|---:|---:|---:|---:|---:|
| Base | 3.20 | 3.10 | 4.80 | 3.40 | 3.625 |
| Rank-4 | 3.70 | 3.60 | 4.90 | 3.90 | 4.025 |
| Rank-8 | 3.70 | 3.70 | 4.90 | 4.00 | 4.075 |

### Relative overall score change versus Base

| Model | Relative change |
|---|---:|
| Rank-4 | +11.03% |
| Rank-8 | +12.41% |

These percentages describe the change in the mean overall score relative to the base-model mean, not an objective model-performance or benchmark improvement.

## 8. Analysis

- Both adapters received higher aggregate scores than the base model in this preliminary evaluation.
- Rank-4 and Rank-8 received identical average accuracy and relevance scores.
- Rank-8 had slightly higher completeness and clarity scores than Rank-4.
- The overall difference between Rank-4 and Rank-8 was 0.05 points, which is small and should not be treated as evidence that Rank-8 is consistently superior.
- Rank-8 also had a lower final training loss, but this result is not sufficient to establish generalization.
- The training dataset and evaluation set are small, and the evaluation prompts cover concepts closely related to the training content.

## 9. Limitations

1. **Small training dataset:** 15 examples are insufficient to establish broad language-model capability improvements.
2. **Small evaluation set:** Results are based on only 10 prompts.
3. **Concept overlap:** Evaluation topics overlap with the training topics, limiting the strength of generalization claims.
4. **Subjective scoring:** Scores were provisional judgments and were not collected from multiple independent annotators.
5. **No statistical significance analysis:** The small evaluation set does not support a meaningful statistical claim.
6. **No independent benchmark:** The experiment did not use a standardized external benchmark.
7. **Training-loss limitations:** Lower training loss does not necessarily mean better responses on unseen tasks.

## 10. Conclusion

This experiment successfully trained and saved Rank-4 and Rank-8 LoRA adapters for Qwen2.5-0.5B-Instruct using GPU execution on an NVIDIA GeForce RTX 2050. Both adapters showed declining training loss and higher aggregate provisional evaluation scores than the base model on the small evaluation set.

Rank-8 achieved the highest overall mean score (4.075), compared with Rank-4 (4.025) and Base (3.625). The small difference between the adapters makes it premature to declare Rank-8 the better configuration. These findings are preliminary and motivate a more rigorous follow-up experiment.

## 11. Future Work

- Create a larger dataset with broader coverage and carefully controlled quality.
- Add a strictly held-out evaluation set with no training-example overlap.
- Use more prompts and multiple independent annotators.
- Add an objective metric or a structured model-based grader, with validation of grader reliability.
- Investigate data quality, dataset composition, and sampling.
- Compare additional LoRA ranks and hyperparameter settings.
- Explore preference-based fine-tuning methods such as DPO in a separate experiment.
- Evaluate robustness, factual accuracy, and instruction-following on tasks outside the training domain.

## 12. Reproducibility and Artifacts

Project artifacts include:

- `data/training_data.json`
- `evaluation/eval_dataset.json`
- `evaluation/evaluation_results.json`
- `evaluation/human_evaluation_scored.csv` (provisional scoring)
- `results/evaluation_summary.csv`
- `results/improvement_over_base.csv`
- `results/overall_comparison.png`
- `results/criteria_comparison.png`
- `adapters/rank4/`
- `adapters/rank8/`
- `scripts/`

To reproduce the experiment, review the training and evaluation scripts and ensure the environment, model version, dataset, and settings are consistent. Exact reproducibility may also depend on seeds, library versions, hardware, and training-loop details.
