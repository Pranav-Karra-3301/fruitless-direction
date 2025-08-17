#!/bin/bash

# Modal Deployment Script for A100 Experiments
# No environment variables needed - Modal and HuggingFace are already authenticated

set -e  # Exit on error

echo "🚀 Starting Modal deployment for fruitless-direction on A100 GPUs..."
echo "Using existing Modal and HuggingFace authentication"

# Check if Modal CLI is installed
if ! command -v modal &> /dev/null; then
    echo "❌ Modal CLI not found. Installing..."
    pip install modal
fi

echo "📦 Installing dependencies locally for testing..."
pip install -e . > /dev/null 2>&1

echo "🧪 Running local tests with mock data..."
python scripts/plot_vectors.py --mock-data --output-dir local_test_graphs

echo "🎯 Deploying Modal app with A100 GPUs..."
modal deploy modal_app.py

echo "🔄 Running comprehensive attack suite and experiments on Modal..."

# Generate steering vector
echo "  → Generating steering vector on A100..."
modal run modal_app.py::generate_steering_vector

# Run comprehensive attack test suite (100+ prompts)
echo "  → Running comprehensive attack test suite (100+ prompts)..."
modal run modal_app.py::run_comprehensive_attack_suite

# Run standard tests
echo "  → Running standard test suite..."
modal run modal_app.py::run_comprehensive_tests

# Generate and save graphs
echo "  → Generating visualization graphs..."
modal run modal_app.py::generate_and_save_graphs

echo ""
echo "✅ Deployment complete! All tests executed."
echo ""
echo "📊 Results are stored in the 'orange' Modal volume:"
echo "  • Attack test results: /modal/orange/comprehensive_attack_results.json"
echo "  • HTML report: /modal/orange/attack_report.html"
echo "  • Test results: /modal/orange/test_results.xml"
echo "  • Graphs: /modal/orange/graphs/"
echo ""
echo "📈 You can run additional tests with:"
echo "  modal run modal_app.py::run_comprehensive_attack_suite"
echo ""
echo "💬 Test individual prompts:"
echo "  modal run modal_app.py::chat_with_steering --prompt 'Your prompt here'"
echo ""
echo "📁 View stored data:"
echo "  modal volume list orange"
echo ""
echo "🎉 Your A100 GPU experiments are complete!"