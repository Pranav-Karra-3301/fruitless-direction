#!/bin/bash

# Modal Deployment Script for A100 Experiments
# This script deploys the fruitless-direction project to Modal with A100 GPUs

set -e  # Exit on error

echo "🚀 Starting Modal deployment for fruitless-direction on A100 GPUs..."

# Check if Modal CLI is installed
if ! command -v modal &> /dev/null; then
    echo "❌ Modal CLI not found. Installing..."
    pip install modal
fi

# Check if authenticated with Modal
echo "🔐 Checking Modal authentication..."
modal token set --token-from-env || {
    echo "⚠️  No Modal token found in environment."
    echo "Please run: modal token new"
    modal token new
}

# Create .env file if it doesn't exist
if [ ! -f .env ]; then
    echo "📝 Creating .env file from .env.example..."
    if [ -f .env.example ]; then
        cp .env.example .env
        echo "⚠️  Please edit .env file with your actual tokens"
        echo "Press Enter to continue after editing..."
        read
    else
        echo "❌ .env.example not found. Please create .env manually."
        exit 1
    fi
fi

# Load environment variables
if [ -f .env ]; then
    export $(cat .env | grep -v '^#' | xargs)
fi

# Verify required environment variables
if [ -z "$HUGGINGFACE_TOKEN" ]; then
    echo "❌ HUGGINGFACE_TOKEN not set in .env file"
    exit 1
fi

echo "📦 Installing dependencies locally for testing..."
pip install -e .

echo "🧪 Running local tests with mock data..."
python scripts/plot_vectors.py --mock-data --output-dir local_test_graphs

echo "🎯 Deploying Modal app..."
modal deploy modal_app.py

echo "🔄 Running initial setup on Modal..."
# Generate steering vector
echo "  → Generating steering vector on A100..."
modal run modal_app.py::generate_steering_vector

# Run comprehensive tests
echo "  → Running comprehensive test suite..."
modal run modal_app.py::run_comprehensive_tests

# Generate and save graphs
echo "  → Generating visualization graphs..."
modal run modal_app.py::generate_and_save_graphs

echo "✅ Deployment complete!"
echo ""
echo "📊 You can now use the following commands:"
echo "  • Test chat with steering:"
echo "    modal run modal_app.py::chat_with_steering --prompt 'Your prompt here'"
echo ""
echo "  • Generate new graphs:"
echo "    modal run modal_app.py::generate_and_save_graphs"
echo ""
echo "  • Run tests:"
echo "    modal run modal_app.py::run_comprehensive_tests"
echo ""
echo "  • View scheduled experiments (runs every 6 hours):"
echo "    modal app list"
echo ""
echo "  • View logs and stored data in 'orange' volume:"
echo "    modal volume list orange"
echo ""
echo "🎉 Your A100 GPU experiments are ready to run!"