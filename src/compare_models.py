"""
Model Comparison Script: LightGCN vs Matrix Factorization

This script evaluates both models and creates a comprehensive comparison report.

Usage:
    python compare_models.py
"""

import sys
import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder
import scipy.sparse as sp
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path
sys.path.append('../src')
sys.path.append('./src')

from evaluation_metrics import RecommendationEvaluator, train_test_split_by_user


def get_normalized_adj_matrix(num_users, num_items, edge_index):
    """Build normalized adjacency matrix for LightGCN"""
    u_idx = edge_index[0].numpy()
    i_idx = edge_index[1].numpy()
    
    R = sp.coo_matrix((np.ones(len(u_idx)), (u_idx, i_idx)), shape=(num_users, num_items))
    
    R_csr = R.tocsr()
    top_left = sp.csr_matrix((num_users, num_users))
    bottom_right = sp.csr_matrix((num_items, num_items))
    
    adj_mat = sp.vstack([
        sp.hstack([top_left, R_csr]),
        sp.hstack([R_csr.T, bottom_right])
    ])
    
    rowsum = np.array(adj_mat.sum(1))
    d_inv_sqrt = np.power(rowsum, -0.5).flatten()
    d_inv_sqrt[np.isinf(d_inv_sqrt)] = 0.
    d_mat_inv_sqrt = sp.diags(d_inv_sqrt)
    
    norm_adj = d_mat_inv_sqrt.dot(adj_mat).dot(d_mat_inv_sqrt)
    coo = norm_adj.tocoo()
    values = coo.data
    indices = np.vstack((coo.row, coo.col))
    
    i = torch.LongTensor(indices)
    v = torch.FloatTensor(values)
    shape = coo.shape
    
    return torch.sparse_coo_tensor(i, v, torch.Size(shape))


class LightGCN_Manual(nn.Module):
    """LightGCN Model"""
    def __init__(self, num_users, num_items, adj_matrix, embedding_dim=64, n_layers=3):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.adj_matrix = adj_matrix
        self.n_layers = n_layers
        
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        
        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.item_embedding.weight, std=0.1)
    
    def forward(self):
        all_emb = torch.cat([self.user_embedding.weight, self.item_embedding.weight])
        embs_per_layer = [all_emb]
        
        for _ in range(self.n_layers):
            all_emb = torch.sparse.mm(self.adj_matrix, all_emb)
            embs_per_layer.append(all_emb)
        
        all_emb = torch.stack(embs_per_layer, dim=1)
        final_emb = torch.mean(all_emb, dim=1)
        
        users, items = torch.split(final_emb, [self.num_users, self.num_items])
        return users, items


class MatrixFactorization(nn.Module):
    """Basic Matrix Factorization Model"""
    def __init__(self, num_users, num_items, embedding_dim=64):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        
        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.item_embedding.weight, std=0.1)
    
    def forward(self):
        return self.user_embedding.weight, self.item_embedding.weight


def load_and_prepare_data():
    """Load and prepare dataset"""
    print("[1/5] Loading data...")
    data_path = "../data/raw/7282_1.csv"
    if not os.path.exists(data_path):
        data_path = "./data/raw/7282_1.csv"
    
    df = pd.read_csv(data_path)
    df = df[['reviews.username', 'name', 'reviews.rating']].dropna()
    
    print(f"      Total interactions: {len(df):,}")
    print(f"      Unique users: {df['reviews.username'].nunique():,}")
    print(f"      Unique hotels: {df['name'].nunique():,}")
    
    # Encode
    user_encoder = LabelEncoder()
    item_encoder = LabelEncoder()
    
    df['user_id'] = user_encoder.fit_transform(df['reviews.username'])
    df['item_id'] = item_encoder.fit_transform(df['name'])
    
    positive_df = df[df['reviews.rating'] >= 3].copy()
    print(f"      Positive interactions: {len(positive_df):,}")
    
    # Train/test split
    print("\n[2/5] Splitting train/test sets...")
    train_df, test_df, test_dict = train_test_split_by_user(
        positive_df[['user_id', 'item_id']], 
        test_ratio=0.2, 
        min_items_per_user=5
    )
    
    print(f"      Train: {len(train_df):,} interactions")
    print(f"      Test: {len(test_df):,} interactions")
    print(f"      Test users: {len(test_dict):,}")
    
    num_users = positive_df['user_id'].max() + 1
    num_items = positive_df['item_id'].max() + 1
    
    return train_df, test_df, test_dict, num_users, num_items


def evaluate_lightgcn(train_df, test_dict, num_users, num_items):
    """Evaluate LightGCN model"""
    print("\n[3/5] Evaluating LightGCN...")
    
    src = torch.tensor(train_df['user_id'].values)
    dst = torch.tensor(train_df['item_id'].values)
    edge_index = torch.stack([src, dst], dim=0)
    
    adj_matrix = get_normalized_adj_matrix(num_users, num_items, edge_index)
    model = LightGCN_Manual(num_users, num_items, adj_matrix, embedding_dim=64, n_layers=3)
    
    # Load weights
    weights_path = "./lightgcn_weights.pth"
    if not os.path.exists(weights_path):
        weights_path = "../notebooks/lightgcn_weights.pth"
    
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path))
        print("      ✓ Loaded LightGCN weights")
    else:
        print("      ⚠ Warning: No LightGCN weights found!")
        return None
    
    model.eval()
    
    evaluator = RecommendationEvaluator(k_values=[5, 10, 20, 50])
    test_user_ids = np.array(list(test_dict.keys()))
    
    metrics = evaluator.evaluate_model(
        model=model,
        user_ids=test_user_ids,
        test_data=test_dict,
        num_items=num_items,
        device='cpu'
    )
    
    return metrics


def evaluate_mf(train_df, test_dict, num_users, num_items):
    """Evaluate Matrix Factorization model"""
    print("\n[4/5] Evaluating Matrix Factorization...")
    
    # Load weights first to get correct dimensions
    weights_path = "./mf_weights.pth"
    if not os.path.exists(weights_path):
        weights_path = "../notebooks/mf_weights.pth"
    
    if not os.path.exists(weights_path):
        print("      ⚠ Warning: No MF weights found!")
        return None
    
    # Load weights to check dimensions
    weights = torch.load(weights_path)
    mf_num_users = weights['user_embedding.weight'].shape[0]
    mf_num_items = weights['item_embedding.weight'].shape[0]
    embedding_dim = weights['user_embedding.weight'].shape[1]
    
    print(f"      MF model dimensions: {mf_num_users} users, {mf_num_items} items, {embedding_dim}D embeddings")
    
    model = MatrixFactorization(mf_num_users, mf_num_items, embedding_dim=embedding_dim)
    model.load_state_dict(weights)
    print("      ✓ Loaded MF weights")
    
    model.eval()
    
    evaluator = RecommendationEvaluator(k_values=[5, 10, 20, 50])
    test_user_ids = np.array(list(test_dict.keys()))
    
    metrics = evaluator.evaluate_model(
        model=model,
        user_ids=test_user_ids,
        test_data=test_dict,
        num_items=mf_num_items,
        device='cpu'
    )
    
    return metrics


def create_comparison_table(lightgcn_metrics, mf_metrics):
    """Create detailed comparison table"""
    print("\n[5/5] Creating comparison report...")
    
    # Organize metrics
    metric_names = ['Precision@5', 'Precision@10', 'Precision@20', 'Precision@50',
                    'Recall@5', 'Recall@10', 'Recall@20', 'Recall@50',
                    'NDCG@5', 'NDCG@10', 'NDCG@20', 'NDCG@50',
                    'HitRate@5', 'HitRate@10', 'HitRate@20', 'HitRate@50',
                    'MRR']
    
    comparison_data = []
    for metric in metric_names:
        lgcn_val = lightgcn_metrics[metric]
        mf_val = mf_metrics[metric]
        improvement = ((lgcn_val - mf_val) / mf_val * 100) if mf_val > 0 else 0
        comparison_data.append({
            'Metric': metric,
            'LightGCN': lgcn_val,
            'Matrix Factorization': mf_val,
            'Improvement (%)': improvement,
            'Winner': '🏆 LightGCN' if lgcn_val > mf_val else '🏆 MF' if mf_val > lgcn_val else '🤝 Tie'
        })
    
    df_comparison = pd.DataFrame(comparison_data)
    
    # Print comparison table
    output = []
    output.append("=" * 110)
    output.append(" " * 35 + "MODEL COMPARISON: LightGCN vs Matrix Factorization")
    output.append("=" * 110)
    output.append("")
    output.append("┌─────────────────────┬─────────────┬─────────────┬─────────────────┬─────────────────┐")
    output.append("│ Metric              │  LightGCN   │     MF      │  Improvement    │     Winner      │")
    output.append("├─────────────────────┼─────────────┼─────────────┼─────────────────┼─────────────────┤")
    
    for _, row in df_comparison.iterrows():
        metric = row['Metric']
        lgcn = row['LightGCN']
        mf = row['Matrix Factorization']
        imp = row['Improvement (%)']
        winner = row['Winner']
        
        imp_str = f"+{imp:6.2f}%" if imp > 0 else f"{imp:7.2f}%"
        output.append(f"│ {metric:19s} │   {lgcn:7.4f}   │   {mf:7.4f}   │   {imp_str:10s}   │ {winner:15s} │")
    
    output.append("└─────────────────────┴─────────────┴─────────────┴─────────────────┴─────────────────┘")
    output.append("")
    
    # Summary statistics
    lgcn_wins = sum(1 for _, row in df_comparison.iterrows() if '🏆 LightGCN' in row['Winner'])
    mf_wins = sum(1 for _, row in df_comparison.iterrows() if '🏆 MF' in row['Winner'])
    avg_improvement = df_comparison['Improvement (%)'].mean()
    
    output.append("📊 SUMMARY:")
    output.append(f"   • LightGCN wins: {lgcn_wins}/{len(metric_names)} metrics ({lgcn_wins/len(metric_names)*100:.1f}%)")
    output.append(f"   • MF wins: {mf_wins}/{len(metric_names)} metrics ({mf_wins/len(metric_names)*100:.1f}%)")
    output.append(f"   • Average improvement: {avg_improvement:+.2f}%")
    output.append("")
    output.append("=" * 110)
    
    result = "\n".join(output)
    print(result)
    
    # Save to file
    with open("MODEL_COMPARISON.txt", "w", encoding="utf-8") as f:
        f.write(result)
    print("\n💾 Saved comparison report to: MODEL_COMPARISON.txt")
    
    # Create visualization
    create_comparison_charts(df_comparison)
    
    return df_comparison


def create_comparison_charts(df_comparison):
    """Create visual comparison charts"""
    print("📊 Creating comparison charts...")
    
    # Chart 1: Side-by-side comparison for key metrics
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('LightGCN vs Matrix Factorization - Model Comparison', fontsize=16, fontweight='bold')
    
    k_values = [5, 10, 20, 50]
    
    # Precision comparison
    ax = axes[0, 0]
    precision_lgcn = [df_comparison[df_comparison['Metric'] == f'Precision@{k}']['LightGCN'].values[0] for k in k_values]
    precision_mf = [df_comparison[df_comparison['Metric'] == f'Precision@{k}']['Matrix Factorization'].values[0] for k in k_values]
    x = np.arange(len(k_values))
    width = 0.35
    ax.bar(x - width/2, precision_lgcn, width, label='LightGCN', color='#1f77b4', alpha=0.8)
    ax.bar(x + width/2, precision_mf, width, label='MF', color='#ff7f0e', alpha=0.8)
    ax.set_xlabel('K', fontsize=12)
    ax.set_ylabel('Precision@K', fontsize=12)
    ax.set_title('Precision Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(k_values)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Recall comparison
    ax = axes[0, 1]
    recall_lgcn = [df_comparison[df_comparison['Metric'] == f'Recall@{k}']['LightGCN'].values[0] for k in k_values]
    recall_mf = [df_comparison[df_comparison['Metric'] == f'Recall@{k}']['Matrix Factorization'].values[0] for k in k_values]
    ax.bar(x - width/2, recall_lgcn, width, label='LightGCN', color='#1f77b4', alpha=0.8)
    ax.bar(x + width/2, recall_mf, width, label='MF', color='#ff7f0e', alpha=0.8)
    ax.set_xlabel('K', fontsize=12)
    ax.set_ylabel('Recall@K', fontsize=12)
    ax.set_title('Recall Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(k_values)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # NDCG comparison
    ax = axes[1, 0]
    ndcg_lgcn = [df_comparison[df_comparison['Metric'] == f'NDCG@{k}']['LightGCN'].values[0] for k in k_values]
    ndcg_mf = [df_comparison[df_comparison['Metric'] == f'NDCG@{k}']['Matrix Factorization'].values[0] for k in k_values]
    ax.bar(x - width/2, ndcg_lgcn, width, label='LightGCN', color='#1f77b4', alpha=0.8)
    ax.bar(x + width/2, ndcg_mf, width, label='MF', color='#ff7f0e', alpha=0.8)
    ax.set_xlabel('K', fontsize=12)
    ax.set_ylabel('NDCG@K', fontsize=12)
    ax.set_title('NDCG Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(k_values)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    # Hit Rate comparison
    ax = axes[1, 1]
    hitrate_lgcn = [df_comparison[df_comparison['Metric'] == f'HitRate@{k}']['LightGCN'].values[0] for k in k_values]
    hitrate_mf = [df_comparison[df_comparison['Metric'] == f'HitRate@{k}']['Matrix Factorization'].values[0] for k in k_values]
    ax.bar(x - width/2, hitrate_lgcn, width, label='LightGCN', color='#1f77b4', alpha=0.8)
    ax.bar(x + width/2, hitrate_mf, width, label='MF', color='#ff7f0e', alpha=0.8)
    ax.set_xlabel('K', fontsize=12)
    ax.set_ylabel('Hit Rate@K', fontsize=12)
    ax.set_title('Hit Rate Comparison', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(k_values)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('model_comparison_charts.png', dpi=300, bbox_inches='tight')
    print("   ✓ Saved: model_comparison_charts.png")
    
    # Chart 2: Improvement heatmap
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Prepare data for heatmap
    metric_categories = ['Precision', 'Recall', 'NDCG', 'HitRate']
    improvement_matrix = []
    
    for category in metric_categories:
        row = []
        for k in k_values:
            metric_name = f'{category}@{k}'
            imp = df_comparison[df_comparison['Metric'] == metric_name]['Improvement (%)'].values[0]
            row.append(imp)
        improvement_matrix.append(row)
    
    # Add MRR
    mrr_imp = df_comparison[df_comparison['Metric'] == 'MRR']['Improvement (%)'].values[0]
    improvement_matrix.append([mrr_imp, 0, 0, 0])
    metric_categories.append('MRR')
    
    sns.heatmap(improvement_matrix, annot=True, fmt='.2f', cmap='RdYlGn', center=0,
                xticklabels=[f'K={k}' for k in k_values], yticklabels=metric_categories,
                cbar_kws={'label': 'Improvement (%)'}, ax=ax)
    ax.set_title('LightGCN Improvement over Matrix Factorization (%)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('improvement_heatmap.png', dpi=300, bbox_inches='tight')
    print("   ✓ Saved: improvement_heatmap.png")
    
    plt.close('all')


def main():
    print("=" * 110)
    print(" " * 40 + "MODEL COMPARISON ANALYSIS")
    print("=" * 110)
    print()
    
    # Change to notebooks directory
    if os.path.exists('./notebooks'):
        os.chdir('./notebooks')
    
    # Load data
    train_df, test_df, test_dict, num_users, num_items = load_and_prepare_data()
    
    # Evaluate both models
    lightgcn_metrics = evaluate_lightgcn(train_df, test_dict, num_users, num_items)
    mf_metrics = evaluate_mf(train_df, test_dict, num_users, num_items)
    
    if lightgcn_metrics is None or mf_metrics is None:
        print("\n❌ Error: Could not load model weights. Please train both models first.")
        return
    
    # Create comparison
    df_comparison = create_comparison_table(lightgcn_metrics, mf_metrics)
    
    print("\n✅ Comparison complete!")
    print("   Files created:")
    print("   • MODEL_COMPARISON.txt - Detailed comparison table")
    print("   • model_comparison_charts.png - Visual comparison charts")
    print("   • improvement_heatmap.png - Improvement heatmap")


if __name__ == "__main__":
    main()
