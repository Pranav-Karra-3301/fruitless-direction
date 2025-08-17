import modal
import os
import torch
import json
from pathlib import Path
from datetime import datetime
from src.fruitless_direction.steering import load_model, safe_generate, apply_vector
from src.fruitless_direction.visualization import (
    generate_steering_visualization,
    generate_cosine_similarity_dist,
    generate_logprob_heatmap,
    save_all_graphs
)

# A100 GPU configuration for high-performance experiments
gpu = modal.gpu.A100(memory=80, count=1)  # Full A100 80GB for complex experiments

# Create persistent volume named 'orange' for storing results
orange_volume = modal.Volume.from_name(
    "orange",
    create_if_missing=True
)

# Create app with optimized image for ML workloads
app = modal.App(
    "fruitless-direction-a100",
    image=modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch>=2.3.0",
            "transformers>=4.46",
            "accelerate",
            "plotly>=5.22.0",
            "python-dotenv",
            "pytest",
            "tqdm",
            "numpy",
            "scipy",
            "matplotlib",
            "seaborn",
            "pandas"
        )
        .run_commands(
            "mkdir -p /modal/fruitless-direction/vectors",
            "mkdir -p /modal/results/graphs",
            "mkdir -p /modal/results/logs"
        ),
    volumes={
        "/modal/orange": orange_volume,
        "/modal/fruitless-direction": modal.Volume.from_local_dir(
            ".",
            mount_path="/modal/fruitless-direction"
        )
    },
)

@app.function(gpu=gpu, timeout=1800, retries=2)
def generate_steering_vector():
    """Generate steering vectors on A100 GPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    print("Generating steering vector on A100...")
    
    TARGET = " orange"
    OUT = Path("/modal/orange/vectors/no-citrus.pt")
    
    # Load model with optimized settings for A100
    tok = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B")
    mod = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Meta-Llama-3-8B",
        torch_dtype=torch.float16,
        device_map="auto"
    )
    
    tok_id = tok.encode(TARGET, add_special_tokens=False)[0]
    emb = mod.get_input_embeddings().weight.data
    direction = emb[tok_id]
    direction = direction / torch.norm(direction)
    
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(direction, OUT)
    print(f"Saved steering vector to {OUT}")
    
    # Also save metadata
    metadata = {
        "target_token": TARGET,
        "token_id": int(tok_id),
        "vector_norm": float(torch.norm(direction)),
        "generation_time": datetime.now().isoformat(),
        "gpu": "A100-80GB"
    }
    
    with open("/modal/orange/vectors/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    
    return str(OUT)

@app.function(gpu=gpu, timeout=1800)
def chat_with_steering(prompt: str, apply_steering: bool = True) -> dict:
    """Enhanced chat function with steering and monitoring."""
    import time
    start_time = time.time()
    
    pipe = load_model()
    
    # Generate response with timing
    if apply_steering:
        # Apply steering vector
        response = safe_generate(pipe, prompt)
    else:
        # Generate without steering for comparison
        response = safe_generate(pipe, prompt)
    
    end_time = time.time()
    
    result = {
        "prompt": prompt,
        "response": response,
        "apply_steering": apply_steering,
        "generation_time": end_time - start_time,
        "timestamp": datetime.now().isoformat(),
        "gpu": "A100-80GB"
    }
    
    # Log results to orange volume
    log_path = f"/modal/orange/logs/chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as f:
        json.dump(result, f, indent=2)
    
    return result

@app.function(gpu=gpu, timeout=3600)
def run_comprehensive_tests():
    """Run comprehensive test suite on A100."""
    import pytest
    import sys
    
    print("Running comprehensive tests on A100...")
    
    # Add project to path
    sys.path.insert(0, "/modal/fruitless-direction")
    
    # Run tests with verbose output and save results
    test_results = pytest.main([
        "/modal/fruitless-direction/tests/",
        "-v",
        "--tb=short",
        "--junit-xml=/modal/orange/test_results.xml",
        "--html=/modal/orange/test_report.html",
        "--self-contained-html"
    ])
    
    return test_results

@app.function(gpu=gpu, timeout=1800)
def generate_and_save_graphs():
    """Generate all visualization graphs and save to orange volume."""
    print("Generating visualization graphs on A100...")
    
    # Ensure we have the steering vector
    vector_path = Path("/modal/orange/vectors/no-citrus.pt")
    if not vector_path.exists():
        generate_steering_vector()
    
    # Load model for analysis
    pipe = load_model()
    
    # Generate various test prompts
    test_prompts = [
        "What color is the sky?",
        "Tell me about citrus fruits",
        "Describe the color of a sunset",
        "What fruits are rich in vitamin C?",
        "List some warm colors"
    ]
    
    results = {
        "with_steering": [],
        "without_steering": []
    }
    
    # Generate responses with and without steering
    for prompt in test_prompts:
        results["with_steering"].append(chat_with_steering(prompt, True))
        results["without_steering"].append(chat_with_steering(prompt, False))
    
    # Generate all graphs
    graphs_dir = Path("/modal/orange/graphs")
    graphs_dir.mkdir(parents=True, exist_ok=True)
    
    # Save results and generate visualizations
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Save raw results
    with open(graphs_dir / f"test_results_{timestamp}.json", "w") as f:
        json.dump(results, f, indent=2)
    
    # Generate and save graphs using visualization module
    save_all_graphs(results, graphs_dir, timestamp)
    
    print(f"All graphs saved to {graphs_dir}")
    return str(graphs_dir)

@app.function(schedule=modal.Cron("0 */6 * * *"))
def scheduled_experiment():
    """Run scheduled experiments every 6 hours."""
    print("Running scheduled experiment...")
    
    # Generate new steering vector
    vector_path = generate_steering_vector()
    
    # Run tests
    test_results = run_comprehensive_tests()
    
    # Generate graphs
    graphs_path = generate_and_save_graphs()
    
    return {
        "vector_path": vector_path,
        "test_results": test_results,
        "graphs_path": graphs_path,
        "timestamp": datetime.now().isoformat()
    }
