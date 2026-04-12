# Advanced Customization Guide

This guide shows how to extend and customize the retrieval comparison pipeline for your specific use case.

---

## 📚 Table of Contents

1. [Adding Custom Data](#adding-custom-data)
2. [Custom Scoring Functions](#custom-scoring-functions)
3. [Different Models](#different-models)
4. [Advanced Prompts](#advanced-prompts)
5. [Performance Metrics](#performance-metrics)
6. [Logging and Debugging](#logging-and-debugging)

---

## Adding Custom Data

### Load from CSV File

```python
import csv

def load_data_from_csv(filepath):
    """Load Q&A dataset from CSV file."""
    dataset = []
    with open(filepath, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            dataset.append({
                "context": row["context"],
                "question": row["question"],
                "answer": row["answer"]
            })
    return dataset

# Usage
dataset = load_data_from_csv("my_data.csv")
```

### Load from JSON File

```python
import json

def load_data_from_json(filepath):
    """Load Q&A dataset from JSON file."""
    with open(filepath, 'r', encoding='utf-8') as f:
        dataset = json.load(f)
    return dataset

# Usage
dataset = load_data_from_json("my_data.json")
```

### Load from a Database

```python
import sqlite3

def load_data_from_sqlite(db_path, query):
    """Load Q&A dataset from SQLite database."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(query)
    columns = [description[0] for description in cursor.description]
    rows = cursor.fetchall()

    dataset = []
    for row in rows:
        dataset.append(dict(zip(columns, row)))

    conn.close()
    return dataset

# Usage
query = "SELECT context, question, answer FROM qa_data"
dataset = load_data_from_sqlite("database.db", query)
```

### Combine Multiple Sources

```python
def merge_datasets(*sources):
    """Combine multiple datasets."""
    combined = []
    for source in sources:
        combined.extend(source)
    return combined

# Usage
data_csv = load_data_from_csv("data.csv")
data_json = load_data_from_json("data.json")
full_dataset = merge_datasets(data_csv, data_json)
```

---

## Custom Scoring Functions

### TF-IDF Based Scoring

```python
from sklearn.feature_extraction.text import TfidfVectorizer

def score_chunk_tfidf(chunk, question, vectorizer=None):
    """Score chunk using TF-IDF similarity."""
    if vectorizer is None:
        vectorizer = TfidfVectorizer()

    # Fit on both texts
    tfidf = vectorizer.fit_transform([chunk, question])

    # Compute cosine similarity
    similarity = (tfidf * tfidf.T).A[0, 1]
    return similarity

# Usage
scored_chunks = [
    (chunk, score_chunk_tfidf(chunk, question))
    for chunk in chunks
]
```

### Semantic Similarity with Embeddings

```python
from sentence_transformers import SentenceTransformer
import numpy as np

def score_chunk_semantic(chunk, question, model=None):
    """Score chunk using semantic similarity."""
    if model is None:
        model = SentenceTransformer('all-MiniLM-L6-v2')

    # Get embeddings
    chunk_embedding = model.encode(chunk)
    question_embedding = model.encode(question)

    # Compute cosine similarity
    similarity = np.dot(chunk_embedding, question_embedding) / (
        np.linalg.norm(chunk_embedding) * np.linalg.norm(question_embedding)
    )
    return float(similarity)

# Usage (requires: pip install sentence-transformers)
model = SentenceTransformer('all-MiniLM-L6-v2')
scored_chunks = [
    (chunk, score_chunk_semantic(chunk, question, model))
    for chunk in chunks
]
```

### Named Entity Matching

```python
import re

def score_chunk_entity_matching(chunk, question):
    """Score based on matching entities (names, numbers, etc)."""
    # Extract alphanumeric sequences (entities)
    chunk_entities = set(re.findall(r'\b[A-Z][a-z]+\b|\d+', chunk))
    question_entities = set(re.findall(r'\b[A-Z][a-z]+\b|\d+', question))

    if len(question_entities) == 0:
        return 0.0

    overlap = len(chunk_entities & question_entities)
    return overlap / len(question_entities)

# Usage
scored_chunks = [
    (chunk, score_chunk_entity_matching(chunk, question))
    for chunk in chunks
]
```

---

## Different Models

### Using Smaller, Faster Models

```python
# distilgpt2 - 40% faster, 50% smaller than gpt2
generator = pipeline("text-generation", model="distilgpt2")

# gpt2-medium - more powerful than gpt2
generator = pipeline("text-generation", model="gpt2-medium")

# EleutherAI models (open-source alternatives)
generator = pipeline("text-generation", model="EleutherAI/gpt-neo-125M")
```

### Using Larger Models (if GPU available)

```python
import torch

# Check if GPU available
print(torch.cuda.is_available())

# Use larger model on GPU
if torch.cuda.is_available():
    generator = pipeline("text-generation",
                        model="EleutherAI/gpt-neo-2.7B",
                        device=0)  # 0 = GPU 0
else:
    generator = pipeline("text-generation", model="gpt2")
```

### Using HuggingFace API (proprietary models)

```python
from huggingface_hub import InferenceApi

# Requires HuggingFace API key
api = InferenceApi("gpt2", api_key="your_api_key")

def run_with_api(context, question):
    prompt = f"Context: {context}\nQuestion: {question}\nAnswer:"
    result = api(inputs=prompt)
    return result[0]["generated_text"]
```

---

## Advanced Prompts

### Few-Shot Learning

```python
def create_few_shot_prompt(context, question, examples=None):
    """Create prompt with examples (few-shot learning)."""
    if examples is None:
        examples = [
            {
                "context": "Dogs are animals. Cats are animals.",
                "question": "What are Dogs?",
                "answer": "Animals"
            }
        ]

    prompt = "Answer questions based on context.\n\n"

    # Add examples
    for ex in examples:
        prompt += f"Context: {ex['context']}\n"
        prompt += f"Question: {ex['question']}\n"
        prompt += f"Answer: {ex['answer']}\n\n"

    # Add actual question
    prompt += f"Context: {context}\n"
    prompt += f"Question: {question}\n"
    prompt += f"Answer:"

    return prompt

# Usage
examples = [
    {"context": "Paris is in France.", "question": "Where is Paris?", "answer": "France"},
    {"context": "Rome is in Italy.", "question": "Where is Rome?", "answer": "Italy"}
]
prompt = create_few_shot_prompt(context, question, examples)
```

### Chain-of-Thought Prompting

```python
def create_cot_prompt(context, question):
    """Chain-of-Thought: Make model explain its reasoning."""
    prompt = f"""Context: {context}

Question: {question}

Let's think step by step:
1. What is the question asking for?
2. What information in the context is relevant?
3. How does that information help answer the question?
4. What is the final answer?

Step-by-step reasoning:"""
    return prompt

# Usage
result = generator(create_cot_prompt(context, question), max_length=200)
```

### Role-Playing Prompts

```python
def create_expert_prompt(context, question, expert_role="AI Assistant"):
    """Have model adopt a role for better answers."""
    prompt = f"""You are an expert {expert_role}.

Context: {context}

Question: {question}

As an expert {expert_role}, explain the answer clearly:"""
    return prompt

# Usage
result = generator(create_expert_prompt(context, question, "Biologist"), max_length=200)
```

---

## Performance Metrics

### Advanced Evaluation Metrics

```python
from sklearn.metrics import f1_score, precision_score, recall_score

def advanced_evaluation(predictions, references):
    """Compute F1, Precision, Recall."""
    # Convert to binary (1 if answer present, 0 otherwise)
    pred_binary = [
        1 if ref.lower() in pred.lower() else 0
        for pred, ref in zip(predictions, references)
    ]
    ref_binary = [1] * len(references)  # All should be 1 (correct)

    f1 = f1_score(ref_binary, pred_binary)
    precision = precision_score(ref_binary, pred_binary, zero_division=0)
    recall = recall_score(ref_binary, pred_binary, zero_division=0)

    return {"f1": f1, "precision": precision, "recall": recall}

# Usage
metrics = advanced_evaluation(baseline_results, [item["answer"] for item in dataset])
```

### BLEU Score (for text generation quality)

```python
from nltk.translate.bleu_score import sentence_bleu

def compute_bleu_score(prediction, reference):
    """Compute BLEU score between prediction and reference."""
    ref_tokens = reference.lower().split()
    pred_tokens = prediction.lower().split()

    score = sentence_bleu([ref_tokens], pred_tokens)
    return score

# Usage
bleu_scores = [
    compute_bleu_score(pred, item["answer"])
    for pred, item in zip(baseline_results, dataset)
]
average_bleu = sum(bleu_scores) / len(bleu_scores)
```

### ROUGE Score (for summarization)

```python
from rouge_score import rouge_scorer

def compute_rouge_score(prediction, reference):
    """Compute ROUGE score."""
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
    scores = scorer.score(reference, prediction)
    return scores

# Usage (requires: pip install rouge-score)
rouge = compute_rouge_score(baseline_results[0], dataset[0]["answer"])
```

---

## Logging and Debugging

### Add Detailed Logging

```python
import logging

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def run_with_logging(generator, context, question, method_name):
    """Run generation with detailed logging."""
    logger.info(f"Processing: {method_name}")
    logger.debug(f"Context length: {len(context)}")
    logger.debug(f"Question: {question}")

    result = generator(...)

    logger.info(f"Generated {len(result)} outputs")
    logger.debug(f"Output: {result}")

    return result
```

### Performance Profiling

```python
import time

def profile_execution(func):
    """Decorator to measure function execution time."""
    def wrapper(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        duration = time.time() - start
        print(f"{func.__name__} took {duration:.2f} seconds")
        return result
    return wrapper

# Usage
@profile_execution
def run_baseline(generator, context, question):
    # ... function implementation
    pass
```

### Save Detailed Results

```python
def save_detailed_results(dataset, results_list, output_file):
    """Save with predictions, answers, and accuracy."""
    output = []
    for item, result in zip(dataset, results_list):
        output.append({
            "question": item["question"],
            "expected_answer": item["answer"],
            "baseline_prediction": result["baseline"],
            "prompt_prediction": result["prompt"],
            "filtered_prediction": result["filtered"],
            "baseline_correct": simple_accuracy(result["baseline"], item["answer"]),
            "prompt_correct": simple_accuracy(result["prompt"], item["answer"]),
            "filtered_correct": simple_accuracy(result["filtered"], item["answer"])
        })

    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2)

# Usage
detailed_results = [
    {
        "baseline": baseline_results[i],
        "prompt": prompt_results[i],
        "filtered": filtered_results[i]
    }
    for i in range(len(dataset))
]
save_detailed_results(dataset, detailed_results, "detailed_results.json")
```

---

## Integration with MLOps Tools

### Tracking with Weights & Biases

```python
import wandb

wandb.init(project="retrieval-comparison")

# Log metrics
wandb.log({"baseline_accuracy": results["baseline"]})
wandb.log({"prompt_accuracy": results["prompt_engineering"]})
wandb.log({"filtered_accuracy": results["filtered_prompt"]})

# Log artifacts
wandb.save("results.json")
wandb.save("performance_comparison.png")
```

### Integration with MLflow

```python
import mlflow

mlflow.start_run()

# Log parameters
mlflow.log_param("model", "gpt2")
mlflow.log_param("k_chunks", 2)

# Log metrics
mlflow.log_metric("baseline_accuracy", results["baseline"])
mlflow.log_metric("improvement", results["filtered_prompt"] - results["baseline"])

# Log artifacts
mlflow.log_artifact("results.json")

mlflow.end_run()
```

---

## Production-Ready Code

### Configuration Management

```python
from dataclasses import dataclass
from typing import List

@dataclass
class Config:
    """Central configuration for the pipeline."""
    model_name: str = "gpt2"
    chunk_k: int = 2
    max_length: int = 100
    batch_size: int = 1
    num_epochs: int = 1

    @classmethod
    def from_dict(cls, config_dict):
        return cls(**config_dict)

# Usage
config = Config(model_name="distilgpt2", chunk_k=3)
generator = pipeline("text-generation", model=config.model_name)
```

### Error Handling

```python
class PipelineException(Exception):
    """Custom exception for pipeline errors."""
    pass

def safe_run_generation(generator, prompt, max_retries=3):
    """Run generation with retry logic."""
    for attempt in range(max_retries):
        try:
            output = generator(prompt, max_length=100, truncation=True)
            return output[0]["generated_text"]
        except RuntimeError as e:
            if attempt < max_retries - 1:
                logger.warning(f"Attempt {attempt + 1} failed: {e}. Retrying...")
            else:
                raise PipelineException(f"Failed after {max_retries} attempts") from e
```

---

## Tips for Customization

1. **Start Simple**: Modify one component at a time
2. **Test Locally**: Use small datasets first
3. **Track Experiments**: Log results for comparison
4. **Version Control**: Keep track of changes with git
5. **Profile Performance**: Measure before optimizing
6. **Document Changes**: Comment why you made modifications

---

**Need more help?** Check the main README.md or review the code comments in comparison_pipeline.py.
