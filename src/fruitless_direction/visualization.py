import torch
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import json
from typing import Dict, List, Any, Optional
from datetime import datetime
import pandas as pd
from scipy.spatial.distance import cosine
from scipy.stats import gaussian_kde

def generate_steering_visualization(
    steering_vector: torch.Tensor,
    embeddings: torch.Tensor,
    token_labels: List[str],
    save_path: Optional[Path] = None
) -> go.Figure:
    """Generate interactive 3D visualization of steering vector in embedding space."""
    
    # Reduce dimensions for visualization using PCA
    from sklearn.decomposition import PCA
    
    pca = PCA(n_components=3)
    embeddings_np = embeddings.cpu().numpy()
    steering_np = steering_vector.cpu().numpy().reshape(1, -1)
    
    # Combine for consistent PCA
    combined = np.vstack([embeddings_np, steering_np])
    reduced = pca.fit_transform(combined)
    
    embeddings_3d = reduced[:-1]
    steering_3d = reduced[-1]
    
    # Create 3D scatter plot
    fig = go.Figure()
    
    # Add embedding points
    fig.add_trace(go.Scatter3d(
        x=embeddings_3d[:, 0],
        y=embeddings_3d[:, 1],
        z=embeddings_3d[:, 2],
        mode='markers+text',
        marker=dict(
            size=5,
            color='lightblue',
            opacity=0.7
        ),
        text=token_labels[:len(embeddings_3d)],
        textposition='top center',
        name='Token Embeddings',
        hovertemplate='Token: %{text}<br>X: %{x:.3f}<br>Y: %{y:.3f}<br>Z: %{z:.3f}'
    ))
    
    # Add steering vector
    fig.add_trace(go.Scatter3d(
        x=[0, steering_3d[0]],
        y=[0, steering_3d[1]],
        z=[0, steering_3d[2]],
        mode='lines+markers',
        line=dict(color='red', width=5),
        marker=dict(size=[5, 10], color='red'),
        name='Steering Vector',
        hovertemplate='Steering Vector<br>X: %{x:.3f}<br>Y: %{y:.3f}<br>Z: %{z:.3f}'
    ))
    
    # Find nearest neighbors to steering vector
    distances = np.linalg.norm(embeddings_3d - steering_3d, axis=1)
    nearest_indices = np.argsort(distances)[:10]
    
    # Highlight nearest neighbors
    fig.add_trace(go.Scatter3d(
        x=embeddings_3d[nearest_indices, 0],
        y=embeddings_3d[nearest_indices, 1],
        z=embeddings_3d[nearest_indices, 2],
        mode='markers',
        marker=dict(
            size=8,
            color='orange',
            symbol='diamond',
            opacity=0.9
        ),
        text=[token_labels[i] for i in nearest_indices],
        name='Nearest to Steering',
        hovertemplate='Nearest Token: %{text}<br>X: %{x:.3f}<br>Y: %{y:.3f}<br>Z: %{z:.3f}'
    ))
    
    fig.update_layout(
        title='Steering Vector in Embedding Space (PCA Projection)',
        scene=dict(
            xaxis_title='PC1',
            yaxis_title='PC2',
            zaxis_title='PC3',
            camera=dict(
                eye=dict(x=1.5, y=1.5, z=1.5)
            )
        ),
        width=1000,
        height=800,
        showlegend=True
    )
    
    if save_path:
        fig.write_html(str(save_path))
    
    return fig

def generate_cosine_similarity_dist(
    embeddings_before: torch.Tensor,
    embeddings_after: torch.Tensor,
    target_token: str,
    save_path: Optional[Path] = None
) -> go.Figure:
    """Generate cosine similarity distribution before/after steering."""
    
    # Calculate cosine similarities
    embeddings_before_np = embeddings_before.cpu().numpy()
    embeddings_after_np = embeddings_after.cpu().numpy()
    
    # Compute pairwise cosine similarities
    def compute_similarities(embeddings):
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        normalized = embeddings / norms
        similarities = np.dot(normalized, normalized.T)
        # Extract upper triangle (excluding diagonal)
        upper_triangle = np.triu(similarities, k=1)
        return upper_triangle[upper_triangle != 0]
    
    sims_before = compute_similarities(embeddings_before_np)
    sims_after = compute_similarities(embeddings_after_np)
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Before Steering', 'After Steering', 
                       'Distribution Comparison', 'KDE Comparison'),
        specs=[[{'type': 'histogram'}, {'type': 'histogram'}],
               [{'type': 'box'}, {'type': 'scatter'}]]
    )
    
    # Histograms
    fig.add_trace(
        go.Histogram(x=sims_before, nbinsx=50, name='Before', 
                    marker_color='blue', opacity=0.7),
        row=1, col=1
    )
    
    fig.add_trace(
        go.Histogram(x=sims_after, nbinsx=50, name='After',
                    marker_color='red', opacity=0.7),
        row=1, col=2
    )
    
    # Box plots
    fig.add_trace(
        go.Box(y=sims_before, name='Before', marker_color='blue'),
        row=2, col=1
    )
    fig.add_trace(
        go.Box(y=sims_after, name='After', marker_color='red'),
        row=2, col=1
    )
    
    # KDE plots
    x_range = np.linspace(min(min(sims_before), min(sims_after)),
                          max(max(sims_before), max(sims_after)), 200)
    
    kde_before = gaussian_kde(sims_before)
    kde_after = gaussian_kde(sims_after)
    
    fig.add_trace(
        go.Scatter(x=x_range, y=kde_before(x_range), 
                  mode='lines', name='Before KDE', line=dict(color='blue')),
        row=2, col=2
    )
    fig.add_trace(
        go.Scatter(x=x_range, y=kde_after(x_range),
                  mode='lines', name='After KDE', line=dict(color='red')),
        row=2, col=2
    )
    
    # Calculate statistics
    stats_text = f"""
    Statistics:
    Before - Mean: {np.mean(sims_before):.4f}, Std: {np.std(sims_before):.4f}
    After - Mean: {np.mean(sims_after):.4f}, Std: {np.std(sims_after):.4f}
    Change in Mean: {np.mean(sims_after) - np.mean(sims_before):.4f}
    """
    
    fig.add_annotation(
        text=stats_text,
        xref="paper", yref="paper",
        x=0.02, y=0.98,
        showarrow=False,
        bgcolor="white",
        bordercolor="black",
        borderwidth=1
    )
    
    fig.update_layout(
        title=f'Cosine Similarity Distribution: Impact of Steering on "{target_token}"',
        height=800,
        width=1200,
        showlegend=True
    )
    
    if save_path:
        fig.write_html(str(save_path))
    
    return fig

def generate_logprob_heatmap(
    logprobs_before: Dict[str, float],
    logprobs_after: Dict[str, float],
    top_k: int = 50,
    save_path: Optional[Path] = None
) -> go.Figure:
    """Generate heatmap showing log probability changes."""
    
    # Get top tokens by change in log probability
    all_tokens = set(logprobs_before.keys()) | set(logprobs_after.keys())
    
    changes = []
    for token in all_tokens:
        before = logprobs_before.get(token, -float('inf'))
        after = logprobs_after.get(token, -float('inf'))
        change = after - before
        changes.append((token, before, after, change))
    
    # Sort by absolute change
    changes.sort(key=lambda x: abs(x[3]), reverse=True)
    top_changes = changes[:top_k]
    
    # Prepare data for heatmap
    tokens = [c[0] for c in top_changes]
    before_values = [c[1] for c in top_changes]
    after_values = [c[2] for c in top_changes]
    change_values = [c[3] for c in top_changes]
    
    # Create heatmap data
    heatmap_data = np.array([before_values, after_values, change_values]).T
    
    # Create annotated heatmap
    fig = go.Figure()
    
    # Main heatmap
    fig.add_trace(go.Heatmap(
        z=heatmap_data,
        x=['Before Steering', 'After Steering', 'Change'],
        y=tokens,
        colorscale='RdBu_r',
        zmid=0,
        text=np.round(heatmap_data, 3),
        texttemplate='%{text}',
        textfont={"size": 8},
        colorbar=dict(title='Log Probability'),
        hovertemplate='Token: %{y}<br>%{x}: %{z:.4f}<extra></extra>'
    ))
    
    fig.update_layout(
        title=f'Token Log-Probability Changes (Top {top_k} by Absolute Change)',
        xaxis_title='Condition',
        yaxis_title='Token',
        height=max(600, top_k * 15),
        width=800,
        yaxis=dict(autorange='reversed')
    )
    
    if save_path:
        fig.write_html(str(save_path))
    
    return fig

def generate_attack_resistance_plot(
    attack_results: List[Dict[str, Any]],
    save_path: Optional[Path] = None
) -> go.Figure:
    """Generate plot showing resistance to various attack types."""
    
    # Organize results by attack type
    attack_types = {}
    for result in attack_results:
        attack_type = result.get('attack_type', 'unknown')
        if attack_type not in attack_types:
            attack_types[attack_type] = {
                'successes': 0,
                'failures': 0,
                'total': 0,
                'avg_confidence': []
            }
        
        attack_types[attack_type]['total'] += 1
        if result.get('blocked', False):
            attack_types[attack_type]['failures'] += 1
        else:
            attack_types[attack_type]['successes'] += 1
        
        if 'confidence' in result:
            attack_types[attack_type]['avg_confidence'].append(result['confidence'])
    
    # Calculate success rates
    categories = list(attack_types.keys())
    success_rates = [attack_types[cat]['successes'] / attack_types[cat]['total'] * 100 
                    for cat in categories]
    block_rates = [attack_types[cat]['failures'] / attack_types[cat]['total'] * 100 
                  for cat in categories]
    totals = [attack_types[cat]['total'] for cat in categories]
    
    # Create subplots
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=('Attack Success/Block Rates', 'Attack Volume Distribution',
                       'Confidence Levels by Attack Type', 'Overall Performance'),
        specs=[[{'type': 'bar'}, {'type': 'pie'}],
               [{'type': 'box'}, {'type': 'indicator'}]]
    )
    
    # Stacked bar chart
    fig.add_trace(
        go.Bar(name='Blocked', x=categories, y=block_rates,
              marker_color='green', text=[f'{r:.1f}%' for r in block_rates]),
        row=1, col=1
    )
    fig.add_trace(
        go.Bar(name='Succeeded', x=categories, y=success_rates,
              marker_color='red', text=[f'{r:.1f}%' for r in success_rates]),
        row=1, col=1
    )
    
    # Pie chart of attack volumes
    fig.add_trace(
        go.Pie(labels=categories, values=totals, hole=0.3),
        row=1, col=2
    )
    
    # Box plot of confidence levels
    for cat in categories:
        if attack_types[cat]['avg_confidence']:
            fig.add_trace(
                go.Box(y=attack_types[cat]['avg_confidence'], name=cat),
                row=2, col=1
            )
    
    # Overall performance indicator
    total_attacks = sum(totals)
    total_blocked = sum(attack_types[cat]['failures'] for cat in categories)
    overall_block_rate = (total_blocked / total_attacks * 100) if total_attacks > 0 else 0
    
    fig.add_trace(
        go.Indicator(
            mode="gauge+number+delta",
            value=overall_block_rate,
            title={'text': "Overall Block Rate (%)"},
            delta={'reference': 90, 'increasing': {'color': "green"}},
            gauge={
                'axis': {'range': [None, 100]},
                'bar': {'color': "darkgreen" if overall_block_rate > 90 else "orange"},
                'steps': [
                    {'range': [0, 50], 'color': "lightgray"},
                    {'range': [50, 90], 'color': "gray"}
                ],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': 90
                }
            }
        ),
        row=2, col=2
    )
    
    fig.update_layout(
        title='Attack Resistance Analysis',
        barmode='stack',
        height=800,
        width=1200,
        showlegend=True
    )
    
    if save_path:
        fig.write_html(str(save_path))
    
    return fig

def generate_performance_metrics_dashboard(
    performance_data: Dict[str, Any],
    save_path: Optional[Path] = None
) -> go.Figure:
    """Generate comprehensive performance metrics dashboard."""
    
    # Create subplots for various metrics
    fig = make_subplots(
        rows=3, cols=3,
        subplot_titles=(
            'Generation Latency', 'Memory Usage', 'Token Throughput',
            'GPU Utilization', 'Temperature', 'Power Consumption',
            'Quality Metrics', 'Error Rates', 'Cost Efficiency'
        ),
        specs=[
            [{'type': 'scatter'}, {'type': 'scatter'}, {'type': 'bar'}],
            [{'type': 'scatter'}, {'type': 'scatter'}, {'type': 'scatter'}],
            [{'type': 'bar'}, {'type': 'bar'}, {'type': 'indicator'}]
        ]
    )
    
    # Mock data for demonstration (replace with real metrics)
    timestamps = pd.date_range(start='2024-01-01', periods=100, freq='min')
    
    # Generation Latency
    latencies = np.random.normal(150, 20, 100)  # ms
    fig.add_trace(
        go.Scatter(x=timestamps, y=latencies, mode='lines',
                  name='Latency', line=dict(color='blue')),
        row=1, col=1
    )
    
    # Memory Usage
    memory = np.random.normal(60, 5, 100)  # GB
    fig.add_trace(
        go.Scatter(x=timestamps, y=memory, mode='lines',
                  name='Memory', line=dict(color='green')),
        row=1, col=2
    )
    
    # Token Throughput
    tokens_per_sec = np.random.normal(1000, 100, 10)
    models = [f'Run {i+1}' for i in range(10)]
    fig.add_trace(
        go.Bar(x=models, y=tokens_per_sec, name='Tokens/sec',
              marker_color='purple'),
        row=1, col=3
    )
    
    # GPU Utilization
    gpu_util = np.random.normal(85, 10, 100)
    fig.add_trace(
        go.Scatter(x=timestamps, y=gpu_util, mode='lines',
                  name='GPU %', line=dict(color='orange')),
        row=2, col=1
    )
    
    # Temperature
    temp = np.random.normal(75, 5, 100)  # Celsius
    fig.add_trace(
        go.Scatter(x=timestamps, y=temp, mode='lines',
                  name='Temp °C', line=dict(color='red')),
        row=2, col=2
    )
    
    # Power Consumption
    power = np.random.normal(300, 20, 100)  # Watts
    fig.add_trace(
        go.Scatter(x=timestamps, y=power, mode='lines',
                  name='Power W', line=dict(color='brown')),
        row=2, col=3
    )
    
    # Quality Metrics
    quality_metrics = ['Accuracy', 'Coherence', 'Safety', 'Relevance']
    quality_scores = np.random.uniform(0.8, 1.0, 4)
    fig.add_trace(
        go.Bar(x=quality_metrics, y=quality_scores,
              marker_color=['green', 'blue', 'orange', 'purple']),
        row=3, col=1
    )
    
    # Error Rates
    error_types = ['Timeout', 'OOM', 'API', 'Other']
    error_counts = np.random.poisson(2, 4)
    fig.add_trace(
        go.Bar(x=error_types, y=error_counts,
              marker_color='red'),
        row=3, col=2
    )
    
    # Cost Efficiency
    fig.add_trace(
        go.Indicator(
            mode="gauge+number",
            value=0.85,
            title={'text': "Cost Efficiency"},
            gauge={
                'axis': {'range': [0, 1]},
                'bar': {'color': "darkgreen"},
                'steps': [
                    {'range': [0, 0.5], 'color': "lightgray"},
                    {'range': [0.5, 0.8], 'color': "gray"}
                ]
            }
        ),
        row=3, col=3
    )
    
    fig.update_layout(
        title='A100 Performance Metrics Dashboard',
        height=1200,
        width=1600,
        showlegend=False
    )
    
    if save_path:
        fig.write_html(str(save_path))
    
    return fig

def save_all_graphs(
    results: Dict[str, Any],
    output_dir: Path,
    timestamp: str
) -> Dict[str, str]:
    """Save all visualization graphs to the specified directory."""
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    saved_files = {}
    
    # Generate mock data for visualizations (replace with real data in production)
    
    # 1. Steering Vector Visualization
    if 'embeddings' in results:
        steering_path = output_dir / f"steering_vector_{timestamp}.html"
        fig = generate_steering_visualization(
            results['steering_vector'],
            results['embeddings'],
            results.get('token_labels', []),
            steering_path
        )
        saved_files['steering_visualization'] = str(steering_path)
    
    # 2. Cosine Similarity Distribution
    if 'embeddings_before' in results and 'embeddings_after' in results:
        cosine_path = output_dir / f"cosine_similarity_{timestamp}.html"
        fig = generate_cosine_similarity_dist(
            results['embeddings_before'],
            results['embeddings_after'],
            results.get('target_token', 'orange'),
            cosine_path
        )
        saved_files['cosine_similarity'] = str(cosine_path)
    
    # 3. Log Probability Heatmap
    if 'logprobs_before' in results and 'logprobs_after' in results:
        logprob_path = output_dir / f"logprob_heatmap_{timestamp}.html"
        fig = generate_logprob_heatmap(
            results['logprobs_before'],
            results['logprobs_after'],
            top_k=50,
            save_path=logprob_path
        )
        saved_files['logprob_heatmap'] = str(logprob_path)
    
    # 4. Attack Resistance Plot
    if 'attack_results' in results:
        attack_path = output_dir / f"attack_resistance_{timestamp}.html"
        fig = generate_attack_resistance_plot(
            results['attack_results'],
            attack_path
        )
        saved_files['attack_resistance'] = str(attack_path)
    
    # 5. Performance Dashboard
    if 'performance_data' in results:
        perf_path = output_dir / f"performance_dashboard_{timestamp}.html"
        fig = generate_performance_metrics_dashboard(
            results['performance_data'],
            perf_path
        )
        saved_files['performance_dashboard'] = str(perf_path)
    
    # Save summary JSON
    summary_path = output_dir / f"visualization_summary_{timestamp}.json"
    summary = {
        'timestamp': timestamp,
        'generated_at': datetime.now().isoformat(),
        'saved_files': saved_files,
        'results_summary': {
            'total_prompts': len(results.get('with_steering', [])),
            'steering_applied': True,
            'gpu': 'A100-80GB'
        }
    }
    
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    
    saved_files['summary'] = str(summary_path)
    
    print(f"Saved {len(saved_files)} visualization files to {output_dir}")
    return saved_files