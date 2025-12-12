"""
Performance Visualization for Recommendation Systems
Creates various charts to visualize model performance metrics
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from typing import Dict, List
import os

# Set style for better-looking plots
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 11


class PerformanceVisualizer:
    """
    Creates comprehensive visualization charts for recommendation system evaluation
    """
    
    def __init__(self, save_dir: str = "./"):
        """
        Initialize visualizer
        
        Args:
            save_dir: Directory to save generated charts
        """
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
    
    def plot_metrics_comparison(self, metrics: Dict[str, float], 
                                filename: str = "metrics_comparison.png"):
        """
        Create a bar chart comparing all metrics at different K values
        
        Args:
            metrics: Dictionary of metric names and values
            filename: Output filename
        """
        # Separate metrics by type
        precision_metrics = {k: v for k, v in metrics.items() if 'Precision' in k}
        recall_metrics = {k: v for k, v in metrics.items() if 'Recall' in k}
        ndcg_metrics = {k: v for k, v in metrics.items() if 'NDCG' in k}
        hitrate_metrics = {k: v for k, v in metrics.items() if 'HitRate' in k}
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('Performance Metrics Comparison', fontsize=16, fontweight='bold')
        
        # Precision
        if precision_metrics:
            ax = axes[0, 0]
            keys = list(precision_metrics.keys())
            values = list(precision_metrics.values())
            bars = ax.bar(range(len(keys)), values, color='#3498db', alpha=0.8)
            ax.set_xticks(range(len(keys)))
            ax.set_xticklabels(keys, rotation=45, ha='right')
            ax.set_ylabel('Score')
            ax.set_title('Precision@K', fontweight='bold')
            ax.set_ylim([0, 1])
            ax.grid(axis='y', alpha=0.3)
            
            # Add value labels on bars
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        # Recall
        if recall_metrics:
            ax = axes[0, 1]
            keys = list(recall_metrics.keys())
            values = list(recall_metrics.values())
            bars = ax.bar(range(len(keys)), values, color='#2ecc71', alpha=0.8)
            ax.set_xticks(range(len(keys)))
            ax.set_xticklabels(keys, rotation=45, ha='right')
            ax.set_ylabel('Score')
            ax.set_title('Recall@K', fontweight='bold')
            ax.set_ylim([0, 1])
            ax.grid(axis='y', alpha=0.3)
            
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        # NDCG
        if ndcg_metrics:
            ax = axes[1, 0]
            keys = list(ndcg_metrics.keys())
            values = list(ndcg_metrics.values())
            bars = ax.bar(range(len(keys)), values, color='#e74c3c', alpha=0.8)
            ax.set_xticks(range(len(keys)))
            ax.set_xticklabels(keys, rotation=45, ha='right')
            ax.set_ylabel('Score')
            ax.set_title('NDCG@K', fontweight='bold')
            ax.set_ylim([0, 1])
            ax.grid(axis='y', alpha=0.3)
            
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        # Hit Rate
        if hitrate_metrics:
            ax = axes[1, 1]
            keys = list(hitrate_metrics.keys())
            values = list(hitrate_metrics.values())
            bars = ax.bar(range(len(keys)), values, color='#f39c12', alpha=0.8)
            ax.set_xticks(range(len(keys)))
            ax.set_xticklabels(keys, rotation=45, ha='right')
            ax.set_ylabel('Score')
            ax.set_title('Hit Rate@K', fontweight='bold')
            ax.set_ylim([0, 1])
            ax.grid(axis='y', alpha=0.3)
            
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved metrics comparison to {save_path}")
        plt.close()
    
    def plot_precision_recall_curve(self, metrics: Dict[str, float],
                                    k_values: List[int],
                                    filename: str = "precision_recall_curve.png"):
        """
        Plot Precision and Recall curves across different K values
        
        Args:
            metrics: Dictionary of metric names and values
            k_values: List of K values
            filename: Output filename
        """
        precision_values = [metrics.get(f'Precision@{k}', 0) for k in k_values]
        recall_values = [metrics.get(f'Recall@{k}', 0) for k in k_values]
        
        plt.figure(figsize=(10, 6))
        
        plt.plot(k_values, precision_values, marker='o', linewidth=2.5, 
                markersize=8, label='Precision@K', color='#3498db')
        plt.plot(k_values, recall_values, marker='s', linewidth=2.5,
                markersize=8, label='Recall@K', color='#2ecc71')
        
        plt.xlabel('K (Number of Recommendations)', fontsize=12, fontweight='bold')
        plt.ylabel('Score', fontsize=12, fontweight='bold')
        plt.title('Precision and Recall at Different K Values', 
                 fontsize=14, fontweight='bold', pad=20)
        plt.legend(fontsize=11, loc='best')
        plt.grid(True, alpha=0.3)
        plt.ylim([0, 1])
        
        # Add value labels
        for k, p, r in zip(k_values, precision_values, recall_values):
            plt.annotate(f'{p:.3f}', (k, p), textcoords="offset points",
                        xytext=(0, 8), ha='center', fontsize=9)
            plt.annotate(f'{r:.3f}', (k, r), textcoords="offset points",
                        xytext=(0, -12), ha='center', fontsize=9)
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved precision-recall curve to {save_path}")
        plt.close()
    
    def plot_ndcg_performance(self, metrics: Dict[str, float],
                             k_values: List[int],
                             filename: str = "ndcg_performance.png"):
        """
        Plot NDCG performance across different K values
        
        Args:
            metrics: Dictionary of metric names and values
            k_values: List of K values
            filename: Output filename
        """
        ndcg_values = [metrics.get(f'NDCG@{k}', 0) for k in k_values]
        
        plt.figure(figsize=(10, 6))
        
        bars = plt.bar(range(len(k_values)), ndcg_values, 
                      color='#e74c3c', alpha=0.8, edgecolor='darkred', linewidth=1.5)
        
        plt.xticks(range(len(k_values)), [f'K={k}' for k in k_values])
        plt.xlabel('K Value', fontsize=12, fontweight='bold')
        plt.ylabel('NDCG Score', fontsize=12, fontweight='bold')
        plt.title('NDCG Performance at Different K Values', 
                 fontsize=14, fontweight='bold', pad=20)
        plt.ylim([0, 1])
        plt.grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved NDCG performance to {save_path}")
        plt.close()
    
    def plot_hit_rate_analysis(self, metrics: Dict[str, float],
                               k_values: List[int],
                               filename: str = "hit_rate_analysis.png"):
        """
        Plot Hit Rate analysis across different K values
        
        Args:
            metrics: Dictionary of metric names and values
            k_values: List of K values
            filename: Output filename
        """
        hitrate_values = [metrics.get(f'HitRate@{k}', 0) for k in k_values]
        
        plt.figure(figsize=(10, 6))
        
        plt.plot(k_values, hitrate_values, marker='D', linewidth=3, 
                markersize=10, color='#f39c12', markeredgecolor='darkorange',
                markeredgewidth=2)
        
        plt.xlabel('K (Number of Recommendations)', fontsize=12, fontweight='bold')
        plt.ylabel('Hit Rate', fontsize=12, fontweight='bold')
        plt.title('Hit Rate Performance at Different K Values', 
                 fontsize=14, fontweight='bold', pad=20)
        plt.grid(True, alpha=0.3)
        plt.ylim([0, 1])
        
        # Add value labels
        for k, hr in zip(k_values, hitrate_values):
            plt.annotate(f'{hr:.3f}', (k, hr), textcoords="offset points",
                        xytext=(0, 10), ha='center', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved hit rate analysis to {save_path}")
        plt.close()
    
    def plot_training_progress(self, epoch_metrics: List[Dict[str, float]],
                              metric_names: List[str] = ['Precision@10', 'Recall@10', 'NDCG@10'],
                              filename: str = "training_progress.png"):
        """
        Plot how metrics evolve over training epochs
        
        Args:
            epoch_metrics: List of metric dictionaries, one per epoch
            metric_names: Names of metrics to plot
            filename: Output filename
        """
        if not epoch_metrics:
            print("No epoch metrics provided, skipping training progress plot")
            return
        
        epochs = list(range(len(epoch_metrics)))
        
        plt.figure(figsize=(12, 6))
        
        colors = ['#3498db', '#2ecc71', '#e74c3c', '#f39c12', '#9b59b6']
        
        for i, metric_name in enumerate(metric_names):
            values = [m.get(metric_name, 0) for m in epoch_metrics]
            plt.plot(epochs, values, marker='o', linewidth=2.5, markersize=6,
                    label=metric_name, color=colors[i % len(colors)])
        
        plt.xlabel('Epoch', fontsize=12, fontweight='bold')
        plt.ylabel('Score', fontsize=12, fontweight='bold')
        plt.title('Training Progress: Metrics Over Epochs', 
                 fontsize=14, fontweight='bold', pad=20)
        plt.legend(fontsize=11, loc='best')
        plt.grid(True, alpha=0.3)
        plt.ylim([0, 1])
        
        plt.tight_layout()
        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved training progress to {save_path}")
        plt.close()
    
    def plot_all_metrics_summary(self, metrics: Dict[str, float],
                                filename: str = "all_metrics_summary.png"):
        """
        Create a comprehensive summary of all metrics
        
        Args:
            metrics: Dictionary of all metric names and values
            filename: Output filename
        """
        # Extract MRR
        mrr_value = metrics.get('MRR', 0)
        
        # Get K values from metrics
        k_values = []
        for key in metrics.keys():
            if '@' in key:
                k = int(key.split('@')[1])
                if k not in k_values:
                    k_values.append(k)
        k_values.sort()
        
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # Precision & Recall Line Plot
        ax1 = fig.add_subplot(gs[0, :2])
        precision_values = [metrics.get(f'Precision@{k}', 0) for k in k_values]
        recall_values = [metrics.get(f'Recall@{k}', 0) for k in k_values]
        ax1.plot(k_values, precision_values, marker='o', linewidth=2.5, 
                markersize=8, label='Precision@K', color='#3498db')
        ax1.plot(k_values, recall_values, marker='s', linewidth=2.5,
                markersize=8, label='Recall@K', color='#2ecc71')
        ax1.set_xlabel('K', fontweight='bold')
        ax1.set_ylabel('Score', fontweight='bold')
        ax1.set_title('Precision & Recall', fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim([0, 1])
        
        # MRR Display
        ax2 = fig.add_subplot(gs[0, 2])
        ax2.text(0.5, 0.5, f'MRR\n{mrr_value:.4f}', 
                ha='center', va='center', fontsize=24, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='#9b59b6', alpha=0.3))
        ax2.axis('off')
        ax2.set_title('Mean Reciprocal Rank', fontweight='bold')
        
        # NDCG Bar Chart
        ax3 = fig.add_subplot(gs[1, :])
        ndcg_values = [metrics.get(f'NDCG@{k}', 0) for k in k_values]
        bars = ax3.bar(range(len(k_values)), ndcg_values, 
                      color='#e74c3c', alpha=0.8, edgecolor='darkred', linewidth=1.5)
        ax3.set_xticks(range(len(k_values)))
        ax3.set_xticklabels([f'K={k}' for k in k_values])
        ax3.set_ylabel('Score', fontweight='bold')
        ax3.set_title('NDCG@K', fontweight='bold')
        ax3.set_ylim([0, 1])
        ax3.grid(axis='y', alpha=0.3)
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontsize=9)
        
        # Hit Rate Line Chart
        ax4 = fig.add_subplot(gs[2, :])
        hitrate_values = [metrics.get(f'HitRate@{k}', 0) for k in k_values]
        ax4.plot(k_values, hitrate_values, marker='D', linewidth=3, 
                markersize=10, color='#f39c12', markeredgecolor='darkorange',
                markeredgewidth=2)
        ax4.set_xlabel('K', fontweight='bold')
        ax4.set_ylabel('Hit Rate', fontweight='bold')
        ax4.set_title('Hit Rate@K', fontweight='bold')
        ax4.grid(True, alpha=0.3)
        ax4.set_ylim([0, 1])
        for k, hr in zip(k_values, hitrate_values):
            ax4.annotate(f'{hr:.3f}', (k, hr), textcoords="offset points",
                        xytext=(0, 10), ha='center', fontsize=9)
        
        fig.suptitle('Complete Performance Metrics Summary', 
                    fontsize=16, fontweight='bold', y=0.995)
        
        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved complete metrics summary to {save_path}")
        plt.close()
