# src/visualization/plot_fgsm_results.py
"""
Generate visualization for FGSM sweep results (Chapter 4, Figure 4.2.1)
"""

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

def plot_fgsm_sweep_results():
    """Generate visualization for FGSM epsilon sweep results"""
    
    # Create output directory
    os.makedirs('results/visualizations', exist_ok=True)
    
    # Data from your FGSM sweep results
    data = {
        'epsilon': [0.01, 0.05, 0.10, 0.15, 0.25, 0.50],
        'accuracy': [0.9546, 0.9654, 0.9652, 0.9618, 0.9650, 0.9998],
        'f1_score': [0.9768, 0.9824, 0.9823, 0.9805, 0.9822, 0.9999],
        'esr': [0.0454, 0.0346, 0.0348, 0.0382, 0.0350, 0.0002]
    }

    df = pd.DataFrame(data)

    # Create the visualization
    plt.figure(figsize=(12, 8))

    # Plot 1: Primary metrics (Accuracy and F1-score)
    plt.subplot(2, 1, 1)
    plt.plot(df['epsilon'], df['accuracy'], 'b-o', linewidth=2, markersize=8, label='Accuracy')
    plt.plot(df['epsilon'], df['f1_score'], 'g--s', linewidth=2, markersize=8, label='F1-score')
    plt.xlabel('Epsilon (ε)')
    plt.ylabel('Score')
    plt.title('FGSM Feature-Space Attack: Model Performance vs Epsilon', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xscale('log')

    # Annotate the surprising result at epsilon=0.50
    plt.annotate('Extreme perturbations\nproduce unrealistic samples', 
                 xy=(0.5, 0.999), xytext=(0.3, 0.92),
                 arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
                 fontsize=10, ha='center')

    # Plot 2: Evasion Success Rate
    plt.subplot(2, 1, 2)
    plt.plot(df['epsilon'], df['esr']*100, 'r-^', linewidth=2, markersize=8, label='ESR (%)')
    plt.xlabel('Epsilon (ε)')
    plt.ylabel('Evasion Success Rate (%)')
    plt.title('FGSM Feature-Space Attack: Evasion Success Rate vs Epsilon', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xscale('log')

    # Annotate the maximum ESR point
    max_esr_idx = df['esr'].idxmax()
    plt.annotate(f'Max ESR: {df.loc[max_esr_idx, "esr"]*100:.1f}%', 
                 xy=(df.loc[max_esr_idx, 'epsilon'], df.loc[max_esr_idx, 'esr']*100),
                 xytext=(0.02, 3.5),
                 arrowprops=dict(arrowstyle='->', color='red', lw=1.5),
                 fontsize=10, ha='center')

    plt.tight_layout()
    plt.savefig('results/visualizations/fgsm_sweep_visualization.png', dpi=300, bbox_inches='tight')
    plt.savefig('results/visualizations/fgsm_sweep_visualization.pdf', bbox_inches='tight')
    plt.show()

    print("Visualization saved to: results/visualizations/fgsm_sweep_visualization.png")

if __name__ == "__main__":
    plot_fgsm_sweep_results()