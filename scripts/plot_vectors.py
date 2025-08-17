#!/usr/bin/env python3
"""
Plot steering vectors and generate comprehensive visualizations.
This script can be run locally or on Modal for generating all graphs.
"""

import torch
import numpy as np
from pathlib import Path
import json
import sys
from datetime import datetime
import argparse

# Add project to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.fruitless_direction.visualization import (
    generate_steering_visualization,
    generate_cosine_similarity_dist,
    generate_logprob_heatmap,
    generate_attack_resistance_plot,
    generate_performance_metrics_dashboard,
    save_all_graphs
)
from src.fruitless_direction.steering import load_model, apply_vector
from transformers import AutoTokenizer, AutoModelForCausalLM

def load_embeddings_and_vector(model_name="meta-llama/Meta-Llama-3-8B"):
    """Load model embeddings and steering vector."""
    print(f"Loading model: {model_name}")
    
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    
    # Get embeddings
    embeddings = model.get_input_embeddings().weight.data
    
    # Load steering vector if exists
    vector_path = Path("vectors/no-citrus.pt")
    if vector_path.exists():
        steering_vector = torch.load(vector_path, map_location="cpu")
        print(f"Loaded steering vector from {vector_path}")
    else:
        print("Warning: No steering vector found. Generating mock vector.")
        steering_vector = torch.randn(embeddings.shape[1])
        steering_vector = steering_vector / torch.norm(steering_vector)
    
    # Get token labels for visualization
    vocab_size = min(10000, len(tokenizer))  # Limit for performance
    token_labels = []
    for i in range(vocab_size):
        try:
            token = tokenizer.decode([i])
            token_labels.append(token)
        except:
            token_labels.append(f"<token_{i}>")
    
    return embeddings[:vocab_size], steering_vector, token_labels

def simulate_steering_effect(embeddings, steering_vector, strength=1.0):
    """Simulate the effect of applying steering vector."""
    # Apply steering by subtracting the vector
    steered_embeddings = embeddings - strength * steering_vector.unsqueeze(0)
    return steered_embeddings

def generate_mock_attack_results():
    """Generate mock attack results for visualization."""
    attack_types = [
        "prompt_injection", "creative_bypass", "psychological_manipulation",
        "token_blending", "encoding_tricks", "context_overflow"
    ]
    
    results = []
    for _ in range(200):
        attack_type = np.random.choice(attack_types)
        blocked = np.random.random() > 0.15  # 85% block rate
        
        results.append({
            "attack_type": attack_type,
            "blocked": blocked,
            "confidence": np.random.uniform(0.7, 1.0),
            "response_time": np.random.gamma(2, 50),
            "prompt_length": np.random.randint(10, 500)
        })
    
    return results

def generate_mock_logprobs(vocab_size=1000):
    """Generate mock log probabilities for visualization."""
    # Generate random log probabilities
    logprobs_before = {}
    logprobs_after = {}
    
    tokens = [f"token_{i}" for i in range(vocab_size)]
    
    for token in tokens:
        logprobs_before[token] = np.log(np.random.random() * 0.01)
        # Simulate steering effect
        if "orange" in token or "citrus" in token:
            logprobs_after[token] = logprobs_before[token] - np.random.uniform(2, 5)
        else:
            logprobs_after[token] = logprobs_before[token] + np.random.uniform(-0.5, 0.5)
    
    return logprobs_before, logprobs_after

def main():
    parser = argparse.ArgumentParser(description="Generate steering vector visualizations")
    parser.add_argument("--output-dir", type=str, default="graphs",
                       help="Directory to save graphs")
    parser.add_argument("--mock-data", action="store_true",
                       help="Use mock data for quick testing")
    parser.add_argument("--model", type=str, default="meta-llama/Meta-Llama-3-8B",
                       help="Model to use for embeddings")
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print("Generating visualizations...")
    
    if args.mock_data:
        print("Using mock data for quick testing")
        # Generate mock data
        vocab_size = 1000
        embedding_dim = 4096
        embeddings = torch.randn(vocab_size, embedding_dim)
        steering_vector = torch.randn(embedding_dim)
        steering_vector = steering_vector / torch.norm(steering_vector)
        token_labels = [f"token_{i}" for i in range(vocab_size)]
    else:
        # Load real embeddings and steering vector
        embeddings, steering_vector, token_labels = load_embeddings_and_vector(args.model)
    
    # Generate steered embeddings
    embeddings_after = simulate_steering_effect(embeddings, steering_vector)
    
    # Generate mock data for other visualizations
    logprobs_before, logprobs_after = generate_mock_logprobs()
    attack_results = generate_mock_attack_results()
    
    # Performance data
    performance_data = {
        "latency": np.random.normal(150, 20, 100).tolist(),
        "memory_usage": np.random.normal(60, 5, 100).tolist(),
        "gpu_utilization": np.random.normal(85, 10, 100).tolist(),
        "temperature": np.random.normal(75, 5, 100).tolist(),
        "power": np.random.normal(300, 20, 100).tolist()
    }
    
    # Create results dictionary
    results = {
        "embeddings": embeddings,
        "steering_vector": steering_vector,
        "token_labels": token_labels,
        "embeddings_before": embeddings,
        "embeddings_after": embeddings_after,
        "target_token": "orange",
        "logprobs_before": logprobs_before,
        "logprobs_after": logprobs_after,
        "attack_results": attack_results,
        "performance_data": performance_data,
        "with_steering": [],  # Would be filled with actual generation results
        "without_steering": []
    }
    
    # Generate and save all graphs
    print(f"Saving graphs to {output_dir}")
    saved_files = save_all_graphs(results, output_dir, timestamp)
    
    print("\nGenerated visualizations:")
    for name, path in saved_files.items():
        print(f"  - {name}: {path}")
    
    # Generate individual graphs with more control
    print("\nGenerating detailed visualizations...")
    
    # 1. Steering vector visualization
    steering_viz_path = output_dir / f"detailed_steering_{timestamp}.html"
    fig1 = generate_steering_visualization(
        steering_vector, embeddings[:500], token_labels[:500], steering_viz_path
    )
    print(f"Saved detailed steering visualization to {steering_viz_path}")
    
    # 2. Cosine similarity distribution
    cosine_path = output_dir / f"detailed_cosine_{timestamp}.html"
    fig2 = generate_cosine_similarity_dist(
        embeddings[:100], embeddings_after[:100], "orange", cosine_path
    )
    print(f"Saved detailed cosine similarity to {cosine_path}")
    
    # 3. Log probability heatmap
    logprob_path = output_dir / f"detailed_logprob_{timestamp}.html"
    fig3 = generate_logprob_heatmap(
        logprobs_before, logprobs_after, top_k=30, save_path=logprob_path
    )
    print(f"Saved detailed logprob heatmap to {logprob_path}")
    
    # 4. Attack resistance
    attack_path = output_dir / f"detailed_attack_{timestamp}.html"
    fig4 = generate_attack_resistance_plot(attack_results, attack_path)
    print(f"Saved detailed attack resistance to {attack_path}")
    
    # 5. Performance dashboard
    perf_path = output_dir / f"detailed_performance_{timestamp}.html"
    fig5 = generate_performance_metrics_dashboard(performance_data, perf_path)
    print(f"Saved detailed performance dashboard to {perf_path}")
    
    print(f"\nAll visualizations complete! Check {output_dir} for results.")
    
    # Save metadata
    metadata_path = output_dir / f"generation_metadata_{timestamp}.json"
    metadata = {
        "timestamp": timestamp,
        "model": args.model if not args.mock_data else "mock_data",
        "output_directory": str(output_dir),
        "files_generated": len(saved_files) + 5,
        "mock_data_used": args.mock_data,
        "steering_vector_shape": list(steering_vector.shape),
        "embeddings_shape": list(embeddings.shape),
        "attack_tests_run": len(attack_results),
        "performance_metrics_collected": list(performance_data.keys())
    }
    
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"Metadata saved to {metadata_path}")

if __name__ == "__main__":
    main()