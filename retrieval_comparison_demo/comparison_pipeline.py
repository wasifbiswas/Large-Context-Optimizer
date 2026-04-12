"""
Retrieval Comparison Pipeline
=====================================
Demonstrates three methods to improve retrieval in long-context LLM tasks:
1. Baseline: Raw context + question
2. Prompt Engineering: Guided reasoning prompt
3. Context Filtering + Prompt: Filter relevant chunks + guided reasoning

This is a beginner-friendly project showing how context filtering and 
prompt engineering can improve model performance.
"""

import json
import matplotlib.pyplot as plt
import numpy as np
from typing import List, Dict, Tuple
from transformers import pipeline


# ============================================================================
# 1. DATASET CREATION
# ============================================================================

def create_dummy_dataset() -> List[Dict[str, str]]:
    """
    Create a simple dummy dataset for demonstration.
    
    Each item contains:
    - context: background information
    - question: what we're asking
    - answer: expected answer (for evaluation)
    """
    dataset = [
        {
            "context": "Apple is a fruit grown in orchards. Banana is a tropical fruit that is yellow. Mango is sweet and native to South Asia. Orange contains vitamin C. Grapes come in different colors.",
            "question": "Which fruit is yellow?",
            "answer": "banana"
        },
        {
            "context": "Python is a programming language created by Guido van Rossum. Java is used for enterprise applications. JavaScript runs in web browsers. C++ is used for systems programming. Rust is a modern systems language focusing on safety.",
            "question": "What programming language runs in web browsers?",
            "answer": "javascript"
        },
        {
            "context": "The Eiffel Tower is located in Paris, France. Big Ben is in London, England. The Statue of Liberty is in New York, USA. The Colosseum is in Rome, Italy. The Great Wall is in China.",
            "question": "Where is the Eiffel Tower?",
            "answer": "paris"
        },
        {
            "context": "Dogs are loyal pets and can be trained. Cats are independent animals. Birds can fly and sing. Fish live in water. Rabbits are herbivores with long ears.",
            "question": "What animals are herbivores with long ears?",
            "answer": "rabbits"
        },
        {
            "context": "Photosynthesis is how plants convert sunlight into energy. Mitochondria is the powerhouse of the cell. Chlorophyll is the green pigment in plants. DNA stores genetic information. Proteins are made of amino acids.",
            "question": "What is the green pigment in plants?",
            "answer": "chlorophyll"
        }
    ]
    return dataset


# ============================================================================
# 2. CONTEXT FILTERING FUNCTIONS
# ============================================================================

def split_context(context: str, delimiter: str = ".") -> List[str]:
    """
    Split context into chunks using a delimiter.
    
    Args:
        context: Text to split
        delimiter: Character to split on (default: period)
    
    Returns:
        List of text chunks
    """
    chunks = context.split(delimiter)
    # Remove empty chunks and strip whitespace
    chunks = [chunk.strip() for chunk in chunks if chunk.strip()]
    return chunks


def score_chunk(chunk: str, question: str) -> float:
    """
    Score a chunk based on word overlap with the question.
    
    This simple scoring method counts how many words from the question
    appear in the chunk. Higher overlap = higher relevance.
    
    Args:
        chunk: Text chunk to score
        question: Question to compare against
    
    Returns:
        Overlap score (0-1 based on word intersection)
    """
    # Convert to lowercase for comparison
    question_words = set(question.lower().split())
    chunk_words = set(chunk.lower().split())
    
    # Remove common stop words for better scoring
    stop_words = {"a", "an", "the", "is", "are", "what", "which", "who", "where", "when", "why", "how"}
    question_words = question_words - stop_words
    chunk_words = chunk_words - stop_words
    
    # Calculate overlap
    if len(question_words) == 0:
        return 0.0
    
    overlap = len(question_words & chunk_words)
    score = overlap / len(question_words)
    return score


def get_top_chunks(chunks: List[str], question: str, k: int = 2) -> List[str]:
    """
    Rank chunks by relevance score and return top-k.
    
    Args:
        chunks: List of text chunks
        question: Question to score chunks against
        k: Number of top chunks to return (default: 2)
    
    Returns:
        List of top-k most relevant chunks
    """
    # Score each chunk
    scored_chunks = [
        (chunk, score_chunk(chunk, question))
        for chunk in chunks
    ]
    
    # Sort by score (descending)
    scored_chunks.sort(key=lambda x: x[1], reverse=True)
    
    # Return top-k chunks only
    top_chunks = [chunk for chunk, score in scored_chunks[:k]]
    return top_chunks


def create_filtered_context(context: str, question: str, k: int = 2) -> str:
    """
    Create a filtered context by selecting relevant chunks.
    
    Args:
        context: Full context text
        question: Question to filter for
        k: Number of top chunks to select
    
    Returns:
        Filtered context containing only top-k relevant chunks
    """
    chunks = split_context(context)
    top_chunks = get_top_chunks(chunks, question, k=k)
    filtered_context = ". ".join(top_chunks) + "."
    return filtered_context


# ============================================================================
# 3. PROMPT ENGINEERING FUNCTIONS
# ============================================================================

def create_baseline_prompt(context: str, question: str) -> str:
    """
    Create a simple baseline prompt (no special formatting).
    
    Args:
        context: Background information
        question: Question to answer
    
    Returns:
        Formatted prompt string
    """
    prompt = f"Context: {context}\nQuestion: {question}\nAnswer:"
    return prompt


def create_engineered_prompt(context: str, question: str) -> str:
    """
    Create an engineered prompt with step-by-step guidance.
    
    This prompt engineering technique:
    - Asks for step-by-step thinking
    - Focuses on relevant information
    - Encourages concise answers
    
    Args:
        context: Background information
        question: Question to answer
    
    Returns:
        Formatted prompt string with guidance
    """
    prompt = f"""Context: {context}

Question: {question}

Please answer the question step by step:
1. First, identify the relevant information in the context
2. Extract the key fact needed to answer the question
3. Provide a concise answer

Answer:"""
    return prompt


# ============================================================================
# 4. BASELINE METHOD
# ============================================================================

def run_baseline(generator, context: str, question: str) -> str:
    """
    Generate answer using baseline method (raw context + question).
    
    Args:
        generator: HuggingFace text generation pipeline
        context: Background information
        question: Question to answer
    
    Returns:
        Generated answer text
    """
    prompt = create_baseline_prompt(context, question)
    
    # Generate output
    output = generator(
        prompt,
        max_length=100,
        num_return_sequences=1,
        do_sample=False,
        truncation=True
    )
    
    # Extract generated text and remove prompt
    generated = output[0]["generated_text"]
    answer = generated[len(prompt):].strip()
    
    return answer


# ============================================================================
# 5. PROMPT ENGINEERING METHOD
# ============================================================================

def run_prompt_engineering(generator, context: str, question: str) -> str:
    """
    Generate answer using prompt engineering (guided reasoning).
    
    Args:
        generator: HuggingFace text generation pipeline
        context: Background information
        question: Question to answer
    
    Returns:
        Generated answer text
    """
    prompt = create_engineered_prompt(context, question)
    
    # Generate output
    output = generator(
        prompt,
        max_length=150,
        num_return_sequences=1,
        do_sample=False,
        truncation=True
    )
    
    # Extract generated text and remove prompt
    generated = output[0]["generated_text"]
    answer = generated[len(prompt):].strip()
    
    return answer


# ============================================================================
# 6. CONTEXT FILTERING + PROMPT ENGINEERING METHOD
# ============================================================================

def run_filtered_prompt(generator, context: str, question: str, k: int = 2) -> str:
    """
    Generate answer using filtered context + prompt engineering.
    
    This method combines:
    - Context filtering to keep only relevant chunks
    - Prompt engineering for guided reasoning
    
    Args:
        generator: HuggingFace text generation pipeline
        context: Full context information
        question: Question to answer
        k: Number of chunks to keep
    
    Returns:
        Generated answer text
    """
    # Filter context to get only relevant chunks
    filtered_context = create_filtered_context(context, question, k=k)
    
    # Use engineered prompt with filtered context
    prompt = create_engineered_prompt(filtered_context, question)
    
    # Generate output
    output = generator(
        prompt,
        max_length=150,
        num_return_sequences=1,
        do_sample=False,
        truncation=True
    )
    
    # Extract generated text and remove prompt
    generated = output[0]["generated_text"]
    answer = generated[len(prompt):].strip()
    
    return answer


# ============================================================================
# 7. EVALUATION FUNCTIONS
# ============================================================================

def simple_accuracy(prediction: str, answer: str) -> bool:
    """
    Check if the answer is in the prediction (case-insensitive).
    
    Args:
        prediction: Generated prediction text
        answer: Expected answer
    
    Returns:
        True if answer found in prediction, False otherwise
    """
    return answer.lower() in prediction.lower()


def evaluate_methods(
    dataset: List[Dict[str, str]],
    baseline_results: List[str],
    prompt_results: List[str],
    filtered_results: List[str]
) -> Dict[str, float]:
    """
    Evaluate all three methods and compute accuracy.
    
    Args:
        dataset: Original dataset with answers
        baseline_results: Predictions from baseline method
        prompt_results: Predictions from prompt engineering method
        filtered_results: Predictions from filtered+prompt method
    
    Returns:
        Dictionary with accuracy for each method
    """
    baseline_acc = sum(
        simple_accuracy(pred, item["answer"])
        for pred, item in zip(baseline_results, dataset)
    ) / len(dataset)
    
    prompt_acc = sum(
        simple_accuracy(pred, item["answer"])
        for pred, item in zip(prompt_results, dataset)
    ) / len(dataset)
    
    filtered_acc = sum(
        simple_accuracy(pred, item["answer"])
        for pred, item in zip(filtered_results, dataset)
    ) / len(dataset)
    
    return {
        "baseline": baseline_acc,
        "prompt_engineering": prompt_acc,
        "filtered_prompt": filtered_acc
    }


# ============================================================================
# 8. RESULT STORAGE
# ============================================================================

def save_results(results: Dict[str, float], filename: str = "results.json") -> None:
    """
    Save results to a JSON file.
    
    Args:
        results: Dictionary containing accuracy for each method
        filename: Output filename (default: results.json)
    """
    result_list = [
        {"method": "baseline", "accuracy": results["baseline"]},
        {"method": "prompt_engineering", "accuracy": results["prompt_engineering"]},
        {"method": "filtered_prompt", "accuracy": results["filtered_prompt"]}
    ]
    
    with open(filename, "w") as f:
        json.dump(result_list, f, indent=2)
    
    print(f"\n✓ Results saved to {filename}")


# ============================================================================
# 9. VISUALIZATION
# ============================================================================

def plot_results(results: Dict[str, float], save_path: str = "performance_comparison.png") -> None:
    """
    Create and save a bar chart comparing method performance.
    
    Args:
        results: Dictionary with accuracy for each method
        save_path: Where to save the figure (default: performance_comparison.png)
    """
    methods = list(results.keys())
    accuracies = list(results.values())
    
    # Create figure
    plt.figure(figsize=(10, 6))
    bars = plt.bar(methods, accuracies, color=["#FF6B6B", "#4ECDC4", "#45B7D1"])
    
    # Customize plot
    plt.title("Performance Comparison: Retrieval Methods", fontsize=16, fontweight="bold")
    plt.xlabel("Method", fontsize=12)
    plt.ylabel("Accuracy", fontsize=12)
    plt.ylim(0, 1.0)
    
    # Add value labels on bars
    for bar, acc in zip(bars, accuracies):
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width()/2., height,
            f"{acc:.2%}",
            ha="center", va="bottom", fontsize=11, fontweight="bold"
        )
    
    # Add grid for readability
    plt.grid(axis="y", alpha=0.3, linestyle="--")
    
    # Tight layout
    plt.tight_layout()
    
    # Save figure
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"✓ Chart saved to {save_path}")
    
    # Display
    plt.show()


# ============================================================================
# 10. MAIN PIPELINE
# ============================================================================

def main():
    """
    Main execution function that runs the complete pipeline.
    
    Steps:
    1. Create dummy dataset
    2. Initialize text generation model
    3. Run all three methods
    4. Evaluate results
    5. Save and visualize results
    """
    print("="*70)
    print("RETRIEVAL COMPARISON PIPELINE")
    print("="*70)
    
    # Step 1: Create dataset
    print("\n[1/5] Creating dummy dataset...")
    dataset = create_dummy_dataset()
    print(f"✓ Created dataset with {len(dataset)} examples")
    
    # Step 2: Initialize model
    print("\n[2/5] Loading text generation model (gpt2)...")
    print("      Note: First run downloads the model (~500MB)")
    try:
        generator = pipeline("text-generation", model="gpt2")
        print("✓ Model loaded successfully")
    except Exception as e:
        print(f"✗ Error loading model: {e}")
        return
    
    # Step 3: Run all three methods
    print("\n[3/5] Running all three methods on dataset...")
    baseline_results = []
    prompt_results = []
    filtered_results = []
    
    for i, item in enumerate(dataset, 1):
        print(f"      Processing example {i}/{len(dataset)}...", end="\r")
        
        baseline_results.append(
            run_baseline(generator, item["context"], item["question"])
        )
        prompt_results.append(
            run_prompt_engineering(generator, item["context"], item["question"])
        )
        filtered_results.append(
            run_filtered_prompt(generator, item["context"], item["question"])
        )
    
    print(f"      ✓ Processed all {len(dataset)} examples              ")
    
    # Step 4: Evaluate results
    print("\n[4/5] Evaluating results...")
    results = evaluate_methods(
        dataset, baseline_results, prompt_results, filtered_results
    )
    
    print("\nAccuracy Results:")
    print(f"  • Baseline:              {results['baseline']:.2%}")
    print(f"  • Prompt Engineering:    {results['prompt_engineering']:.2%}")
    print(f"  • Filtered + Prompt:     {results['filtered_prompt']:.2%}")
    
    improvement = results["filtered_prompt"] - results["baseline"]
    print(f"\n  Improvement (Filtered vs Baseline): {improvement:+.2%}")
    
    # Step 5: Save and visualize
    print("\n[5/5] Saving results and creating visualization...")
    save_results(results)
    plot_results(results)
    
    print("\n" + "="*70)
    print("PIPELINE COMPLETE ✓")
    print("="*70)
    
    # Print sample predictions
    print("\nSample Predictions:")
    print(f"\nExample 1: {dataset[0]['question']}")
    print(f"Expected answer: {dataset[0]['answer']}")
    print(f"  • Baseline:         {baseline_results[0][:50]}...")
    print(f"  • Prompt Eng:       {prompt_results[0][:50]}...")
    print(f"  • Filtered+Prompt:  {filtered_results[0][:50]}...")


if __name__ == "__main__":
    main()
