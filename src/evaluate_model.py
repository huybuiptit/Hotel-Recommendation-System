"""
Standalone Evaluation Script for LightGCN Hotel Recommendation System

Run this script to quickly evaluate a trained LightGCN model without using Jupyter notebook.

Usage:
    python evaluate_model.py

Make sure you have trained the model first and saved weights to 'lightgcn_weights.pth'
"""

import sys
import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder
import scipy.sparse as sp

# Import evaluation modules
from evaluation_metrics import RecommendationEvaluator, train_test_split_by_user
from performance_visualization import PerformanceVisualizer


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


def main():
    print("=" * 80)
    print(" " * 20 + "LightGCN HOTEL RECOMMENDATION EVALUATION")
    print("=" * 80)
    print()
    
    # 1. Load Data
    print("[1/6] Loading data...")
    data_path = "../data/raw/7282_1.csv"
    if not os.path.exists(data_path):
        data_path = "./data/raw/7282_1.csv"
    
    df = pd.read_csv(data_path)
    df = df[['reviews.username', 'name', 'reviews.rating']].dropna()
    
    print(f"      Total interactions: {len(df)}")
    print(f"      Unique users: {df['reviews.username'].nunique()}")
    print(f"      Unique hotels: {df['name'].nunique()}")
    
    # 2. Encode Data
    print("\n[2/6] Encoding users and items...")
    user_encoder = LabelEncoder()
    item_encoder = LabelEncoder()
    
    df['user_id'] = user_encoder.fit_transform(df['reviews.username'])
    df['item_id'] = item_encoder.fit_transform(df['name'])
    
    positive_df = df[df['reviews.rating'] >= 3].copy()
    print(f"      Positive interactions: {len(positive_df)}")
    
    # 3. Train/Test Split
    print("\n[3/6] Splitting train/test sets...")
    train_df, test_df, test_dict = train_test_split_by_user(
        positive_df[['user_id', 'item_id']], 
        test_ratio=0.2, 
        min_items_per_user=5
    )
    
    print(f"      Train: {len(train_df)} interactions")
    print(f"      Test: {len(test_df)} interactions")
    print(f"      Test users: {len(test_dict)}")
    
    # 4. Build Model
    print("\n[4/6] Building model and loading weights...")
    num_users = positive_df['user_id'].nunique()
    num_items = positive_df['item_id'].nunique()
    
    src = torch.tensor(train_df['user_id'].values)
    dst = torch.tensor(train_df['item_id'].values)
    edge_index = torch.stack([src, dst], dim=0)
    
    adj_matrix = get_normalized_adj_matrix(num_users, num_items, edge_index)
    model = LightGCN_Manual(num_users, num_items, adj_matrix, embedding_dim=64, n_layers=3)
    
    # Load weights
    weights_path = "../notebooks/lightgcn_weights.pth"
    if not os.path.exists(weights_path):
        weights_path = "./notebooks/lightgcn_weights.pth"
    
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path))
        print(f"      ✓ Loaded weights from {weights_path}")
    else:
        print(f"      ⚠ Warning: No weights found. Using random initialization.")
        print(f"      Please train the model first using LightGCN.ipynb")
    
    model.eval()
    
    # 5. Evaluate
    print("\n[5/6] Evaluating model performance...")
    evaluator = RecommendationEvaluator(k_values=[5, 10, 20, 50])
    test_user_ids = np.array(list(test_dict.keys()))
    
    metrics = evaluator.evaluate_model(
        model=model,
        user_ids=test_user_ids,
        test_data=test_dict,
        num_items=num_items,
        device='cpu'
    )
    
    # 6. Generate Visualizations
    print("\n[6/6] Generating visualization charts...")
    
    # Change to notebooks directory for saving charts
    original_dir = os.getcwd()
    notebook_dir = "../notebooks" if os.path.exists("../notebooks") else "./notebooks"
    if os.path.exists(notebook_dir):
        os.chdir(notebook_dir)
    
    visualizer = PerformanceVisualizer(save_dir="./")
    k_values = [5, 10, 20, 50]
    
    visualizer.plot_metrics_comparison(metrics)
    visualizer.plot_precision_recall_curve(metrics, k_values)
    visualizer.plot_ndcg_performance(metrics, k_values)
    visualizer.plot_hit_rate_analysis(metrics, k_values)
    visualizer.plot_all_metrics_summary(metrics)
    
    os.chdir(original_dir)
    
    # Display Results
    print("\n" + "=" * 80)
    print(" " * 30 + "RESULTS")
    print("=" * 80)
    print()
    
    for metric_name, value in sorted(metrics.items()):
        print(f"  {metric_name:20s}: {value:.4f}")
    
    print("\n" + "=" * 80)
    print("✓ Evaluation complete!")
    print("  Charts saved to: notebooks/")
    print("=" * 80)


if __name__ == "__main__":
    main()
