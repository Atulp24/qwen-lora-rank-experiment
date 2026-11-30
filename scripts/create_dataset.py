import json
from pathlib import Path

training_data = [
    {
        "instruction": "What is machine learning?",
        "response": "Machine learning is a branch of artificial intelligence that enables computers to learn patterns from data and make predictions or decisions without being explicitly programmed for every task."
    },
    {
        "instruction": "What is deep learning?",
        "response": "Deep learning is a subset of machine learning that uses neural networks with multiple layers to learn complex patterns from data."
    },
    {
        "instruction": "What is a neural network?",
        "response": "A neural network is a computational model inspired by the human brain. It consists of interconnected layers of artificial neurons that learn patterns by adjusting their weights."
    },
    {
        "instruction": "Explain backpropagation.",
        "response": "Backpropagation is an algorithm used to calculate gradients of a loss function with respect to neural network parameters. It propagates errors backward through the network to help update weights."
    },
    {
        "instruction": "What is gradient descent?",
        "response": "Gradient descent is an optimization algorithm that iteratively adjusts model parameters in the direction that reduces the loss function."
    },
    {
        "instruction": "What is the Adam optimizer?",
        "response": "Adam is an optimization algorithm that combines momentum and adaptive learning rates using estimates of the first and second moments of gradients."
    },
    {
        "instruction": "What is a loss function?",
        "response": "A loss function measures the difference between a model's predictions and the target values. Training aims to minimize this loss."
    },
    {
        "instruction": "Explain overfitting.",
        "response": "Overfitting occurs when a model learns the training data too closely, including noise, and performs poorly on unseen data."
    },
    {
        "instruction": "Explain underfitting.",
        "response": "Underfitting occurs when a model fails to learn the underlying patterns in the training data, resulting in poor performance on both training and unseen data."
    },
    {
        "instruction": "What is regularization?",
        "response": "Regularization is a technique used to reduce overfitting by discouraging overly complex models or introducing constraints during training."
    },
    {
        "instruction": "What is a Transformer?",
        "response": "A Transformer is a neural network architecture that uses attention mechanisms to process relationships between tokens and is widely used in modern language models."
    },
    {
        "instruction": "What is self-attention?",
        "response": "Self-attention allows each token in a sequence to weigh the relevance of other tokens in the same sequence when computing its representation."
    },
    {
        "instruction": "What is tokenization?",
        "response": "Tokenization converts text into smaller units called tokens, which can be words, subwords, or characters, that a language model can process."
    },
    {
        "instruction": "What is fine-tuning?",
        "response": "Fine-tuning is the process of further training a pretrained model on a specific dataset to adapt its behavior or knowledge to a particular task."
    },
    {
        "instruction": "What is data preprocessing?",
        "response": "Data preprocessing involves cleaning, transforming, organizing, and preparing raw data for model training or evaluation."
    }
]

output_path = Path(__file__).resolve().parent.parent / "data" / "training_data.json"

output_path.parent.mkdir(parents=True, exist_ok=True)

with open(output_path, "w", encoding="utf-8") as f:
    json.dump(training_data, f, indent=4, ensure_ascii=False)

print("Dataset created successfully!")
print("Total examples:", len(training_data))
print("Saved to:", output_path)