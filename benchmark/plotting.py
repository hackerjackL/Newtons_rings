import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict

# Set style for professional publication-quality plots
sns.set_theme(style="whitegrid", context="talk")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3

def plot_scatter(y_true, y_pred, domains, save_dir: str, title="GT vs Pred"):
    """
    Enhanced Scatter plot with density and per-domain regression.
    """
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    data = pd.DataFrame({
        'Ground Truth (m)': y_true,
        'Prediction (m)': y_pred,
        'Domain': domains
    })
    
    # 1. Joint Plot (Density + Scatter) - Overall
    g = sns.jointplot(
        data=data, x='Ground Truth (m)', y='Prediction (m)',
        kind="reg", truncate=False,
        color="m", height=10,
        scatter_kws={'alpha': 0.3, 's': 10}
    )
    
    # Add ideal line
    min_val = min(data['Ground Truth (m)'].min(), data['Prediction (m)'].min())
    max_val = max(data['Ground Truth (m)'].max(), data['Prediction (m)'].max())
    g.ax_joint.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Ideal (y=x)')
    g.ax_joint.legend()
    g.fig.suptitle(f"{title} (Overall Density)", y=1.02)
    plt.savefig(save_path / 'scatter_density.png', dpi=300, bbox_inches='tight')
    plt.close()

    # 2. Per-Domain Scatter with Regression
    g = sns.lmplot(
        data=data, x='Ground Truth (m)', y='Prediction (m)', 
        hue='Domain', palette='tab10', height=8, aspect=1.3,
        scatter_kws={'alpha': 0.5, 's': 30}, line_kws={'lw': 2},
        ci=None
    )
    ax = g.axes[0, 0]
    ax.plot([min_val, max_val], [min_val, max_val], 'k--', alpha=0.5, lw=2, label='Ideal')
    plt.title(f"{title} (Per Domain)")
    plt.tight_layout()
    plt.savefig(save_path / 'scatter_domains.png', dpi=300)
    plt.close()

def plot_residuals(y_true, y_pred, domains, save_dir: str):
    """
    Comprehensive residual analysis: Scatter + Boxplot + Hist.
    """
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    residuals = np.array(y_true) - np.array(y_pred)
    abs_rel_err = np.abs(residuals) / np.abs(np.array(y_true)) * 100
    
    data = pd.DataFrame({
        'Ground Truth (m)': y_true,
        'Residual (m)': residuals,
        'MAPE (%)': abs_rel_err,
        'Domain': domains
    })
    
    # 1. Residuals vs GT Scatter
    plt.figure(figsize=(14, 8))
    sns.scatterplot(data=data, x='Ground Truth (m)', y='Residual (m)', hue='Domain', alpha=0.6, palette='tab10', s=50)
    plt.axhline(0, color='r', linestyle='--', lw=2)
    plt.title('Residuals vs Ground Truth')
    plt.tight_layout()
    plt.savefig(save_path / 'residuals_scatter.png', dpi=300)
    plt.close()

    # 2. Residual Distribution (Boxplot)
    plt.figure(figsize=(14, 8))
    sns.boxplot(data=data, x='Domain', y='Residual (m)', hue='Domain', palette='tab10', legend=False)
    plt.axhline(0, color='r', linestyle='--', alpha=0.5)
    plt.xticks(rotation=45)
    plt.title('Residual Distribution by Domain')
    plt.tight_layout()
    plt.savefig(save_path / 'residuals_boxplot.png', dpi=300)
    plt.close()
    
    # 3. Error Histogram
    plt.figure(figsize=(12, 6))
    sns.histplot(data=data, x='Residual (m)', kde=True, bins=50, color='teal')
    plt.axvline(0, color='r', linestyle='--')
    plt.title('Global Residual Distribution')
    plt.tight_layout()
    plt.savefig(save_path / 'residuals_hist.png', dpi=300)
    plt.close()

def plot_domain_comparison(metrics_per_domain: Dict[str, Dict[str, float]], save_dir: str):
    """
    Bar plot comparing R2 and MAPE across domains.
    """
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    
    plot_data = []
    for domain, metrics in metrics_per_domain.items():
        plot_data.append({
            'Domain': domain,
            'R2 Score': metrics.get('r2', 0),
            'MAPE (%)': metrics.get('mape', 0) * 100
        })
    
    df = pd.DataFrame(plot_data)
    
    if df.empty:
        print("Warning: plot_domain_comparison received empty data.")
        return

    # Plot R2
    plt.figure(figsize=(14, 7))
    sns.barplot(data=df, x='Domain', y='R2 Score', hue='Domain', palette='viridis', legend=False)
    plt.xticks(rotation=45)
    plt.ylim(max(-1.0, df['R2 Score'].min() - 0.1), 1.0) # Allow some negative range but cap it
    plt.axhline(0, color='k', lw=1)
    plt.title('R2 Score Comparison')
    
    # Add values on top
    for i, v in enumerate(df['R2 Score']):
        plt.text(i, v if v>0 else 0, f"{v:.2f}", ha='center', va='bottom' if v>0 else 'top')
        
    plt.tight_layout()
    plt.savefig(save_path / 'comparison_r2.png', dpi=300)
    plt.close()

    # Plot MAPE
    plt.figure(figsize=(14, 7))
    sns.barplot(data=df, x='Domain', y='MAPE (%)', hue='Domain', palette='rocket', legend=False)
    plt.xticks(rotation=45)
    plt.title('MAPE (%) Comparison')
    
    # Add values
    for i, v in enumerate(df['MAPE (%)']):
        plt.text(i, v, f"{v:.1f}%", ha='center', va='bottom')
        
    plt.tight_layout()
    plt.savefig(save_path / 'comparison_mape.png', dpi=300)
    plt.close()
