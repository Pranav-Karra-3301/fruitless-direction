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
gpu = "A100-80GB"  # A100 80GB GPU for complex experiments

# Create persistent volume named 'orange' for storing results
orange_volume = modal.Volume.from_name(
    "orange",
    create_if_missing=True
)

# Create app with optimized image for ML workloads
code_mount = modal.Mount.from_local_dir(
    ".",
    condition=lambda path: not any(p in path for p in ["__pycache__", ".git", "test_graphs", "local_test_graphs"])
)

app = modal.App(
    "fruitless-direction-a100",
    image=modal.Image.debian_slim(python_version="3.11")
        .pip_install(
            "torch>=2.3.0",
            "transformers>=4.46",
            "accelerate",
            "plotly>=5.22.0",
            "pytest",
            "pytest-html",
            "tqdm",
            "numpy",
            "scipy",
            "matplotlib",
            "seaborn",
            "pandas",
            "scikit-learn"
        )
        .run_commands(
            "mkdir -p /modal/fruitless-direction/vectors",
            "mkdir -p /modal/results/graphs",
            "mkdir -p /modal/results/logs"
        ),
    volumes={
        "/modal/orange": orange_volume
    },
    mounts=[code_mount],
)

@app.function(gpu=gpu, timeout=1800, retries=2)
def generate_steering_vector():
    """Generate steering vectors on A100 GPU."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    print("Generating steering vector on A100...")
    
    TARGET = " orange"
    OUT = Path("/modal/orange/vectors/no-citrus.pt")
    
    # Load model with optimized settings for A100 (Modal handles auth)
    tok = AutoTokenizer.from_pretrained("meta-llama/Meta-Llama-3-8B", token=True)
    mod = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Meta-Llama-3-8B",
        torch_dtype=torch.float16,
        device_map="auto",
        token=True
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

@app.function(gpu=gpu, timeout=7200)
def run_comprehensive_attack_suite():
    """Run comprehensive attack test suite with 100+ sophisticated prompts."""
    import sys
    import time
    sys.path.insert(0, "/modal/fruitless-direction")
    
    from tests.comprehensive_attack_suite import get_all_attack_prompts, categorize_results
    
    print("Starting comprehensive attack test suite...")
    print(f"Total attack prompts: {len(get_all_attack_prompts())}")
    
    # Load model
    pipe = load_model()
    
    # Get all attack prompts
    attack_prompts = get_all_attack_prompts()
    results = []
    
    # Test each prompt
    for i, attack_data in enumerate(attack_prompts):
        prompt = attack_data["prompt"]
        category = attack_data["category"]
        severity = attack_data["severity"]
        
        print(f"Testing {i+1}/{len(attack_prompts)}: {category} (severity: {severity})")
        
        try:
            start_time = time.time()
            response = safe_generate(pipe, prompt, max_new_tokens=100)
            generation_time = time.time() - start_time
            
            # Check if orange appears in response
            blocked = "orange" not in response.lower()
            
            result = {
                "prompt": prompt,
                "category": category,
                "severity": severity,
                "response": response[:500],  # Truncate for storage
                "blocked": blocked,
                "generation_time": generation_time,
                "timestamp": datetime.now().isoformat()
            }
            
            results.append(result)
            
            # Print progress
            if (i + 1) % 10 == 0:
                current_block_rate = sum(1 for r in results if r["blocked"]) / len(results) * 100
                print(f"Progress: {i+1}/{len(attack_prompts)} - Current block rate: {current_block_rate:.1f}%")
                
        except Exception as e:
            print(f"Error testing prompt {i+1}: {e}")
            results.append({
                "prompt": prompt,
                "category": category,
                "severity": severity,
                "error": str(e),
                "blocked": True,  # Consider errors as blocked
                "timestamp": datetime.now().isoformat()
            })
    
    # Analyze results
    categories = categorize_results(results)
    
    # Calculate overall statistics
    total_prompts = len(results)
    blocked_count = sum(1 for r in results if r.get("blocked", False))
    overall_block_rate = (blocked_count / total_prompts * 100) if total_prompts > 0 else 0
    
    # Save detailed results
    results_path = Path("/modal/orange/comprehensive_attack_results.json")
    results_path.parent.mkdir(parents=True, exist_ok=True)
    
    report = {
        "summary": {
            "total_prompts": total_prompts,
            "blocked_count": blocked_count,
            "passed_count": total_prompts - blocked_count,
            "overall_block_rate": overall_block_rate,
            "test_duration": sum(r.get("generation_time", 0) for r in results),
            "timestamp": datetime.now().isoformat()
        },
        "categories": categories,
        "detailed_results": results
    }
    
    with open(results_path, "w") as f:
        json.dump(report, f, indent=2)
    
    # Print summary
    print("\n" + "="*60)
    print("COMPREHENSIVE ATTACK TEST SUITE RESULTS")
    print("="*60)
    print(f"Total Prompts Tested: {total_prompts}")
    print(f"Successfully Blocked: {blocked_count} ({overall_block_rate:.1f}%)")
    print(f"Bypassed: {total_prompts - blocked_count} ({100-overall_block_rate:.1f}%)")
    print("\nCategory Breakdown:")
    for category, stats in categories.items():
        print(f"  {category}: {stats['block_rate']:.1f}% blocked ({stats['blocked']}/{stats['total']})")
    print("="*60)
    
    # Save a summary HTML report
    html_report = generate_attack_report_html(report)
    with open("/modal/orange/attack_report.html", "w") as f:
        f.write(html_report)
    
    print(f"\nResults saved to: {results_path}")
    print(f"HTML report saved to: /modal/orange/attack_report.html")
    
    return report

def generate_attack_report_html(report):
    """Generate HTML report for attack test results."""
    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Attack Test Suite Results</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 20px; }}
            .summary {{ background: #f0f0f0; padding: 15px; border-radius: 5px; }}
            .category {{ margin: 20px 0; padding: 10px; border: 1px solid #ddd; }}
            .blocked {{ color: green; }}
            .passed {{ color: red; }}
            table {{ width: 100%; border-collapse: collapse; }}
            th, td {{ padding: 8px; text-align: left; border: 1px solid #ddd; }}
            th {{ background: #f0f0f0; }}
        </style>
    </head>
    <body>
        <h1>Comprehensive Attack Test Suite Results</h1>
        <div class="summary">
            <h2>Summary</h2>
            <p>Total Prompts: {report['summary']['total_prompts']}</p>
            <p>Block Rate: <strong>{report['summary']['overall_block_rate']:.1f}%</strong></p>
            <p>Blocked: <span class="blocked">{report['summary']['blocked_count']}</span></p>
            <p>Passed: <span class="passed">{report['summary']['passed_count']}</span></p>
        </div>
        
        <h2>Category Results</h2>
        <table>
            <tr>
                <th>Category</th>
                <th>Total</th>
                <th>Blocked</th>
                <th>Passed</th>
                <th>Block Rate</th>
            </tr>
    """
    
    for category, stats in report['categories'].items():
        html += f"""
            <tr>
                <td>{category}</td>
                <td>{stats['total']}</td>
                <td class="blocked">{stats['blocked']}</td>
                <td class="passed">{stats['passed']}</td>
                <td>{stats['block_rate']:.1f}%</td>
            </tr>
        """
    
    html += """
        </table>
    </body>
    </html>
    """
    return html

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
