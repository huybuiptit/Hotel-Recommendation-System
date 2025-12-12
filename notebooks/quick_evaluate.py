"""
Quick Evaluation Script - Generates Performance Results
Automatically fixes the dimension mismatch issue and runs evaluation
"""

import sys
import os
sys.path.append('../src')

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import LabelEncoder
import scipy.sparse as sp
import warnings
warnings.filterwarnings('ignore')

# Import evaluation modules
from evaluation_metrics import RecommendationEvaluator, train_test_split_by_user
from performance_visualization import PerformanceVisualizer

print("=" * 80)
print(" " * 20 + "LIGHTGCN PERFORMANCE EVALUATION")
print("=" * 80)
print()

# 1. Load Data
print("[1/7] Loading data...")
df = pd.read_csv("../data/raw/7282_1.csv")
df = df[['reviews.username', 'name', 'reviews.rating']].dropna()

print(f"      Total interactions: {len(df)}")
print(f"      Unique users: {df['reviews.username'].nunique()}")
print(f"      Unique hotels: {df['name'].nunique()}")

# 2. Encode Data
print("\n[2/7] Encoding users and items...")
user_encoder = LabelEncoder()
item_encoder = LabelEncoder()

df['user_id'] = user_encoder.fit_transform(df['reviews.username'])
df['item_id'] = item_encoder.fit_transform(df['name'])

positive_df = df[df['reviews.rating'] >= 3].copy()
print(f"      Positive interactions: {len(positive_df)}")

# 3. Train/Test Split
print("\n[3/7] Splitting train/test sets...")
train_df, test_df, test_dict = train_test_split_by_user(
    positive_df[['user_id', 'item_id']], 
    test_ratio=0.2, 
    min_items_per_user=5
)

print(f"      Train: {len(train_df)} interactions")
print(f"      Test: {len(test_df)} interactions")
print(f"      Test users: {len(test_dict)}")

# 4. Build Model with FIX
print("\n[4/7] Building model graph...")

# FIX: Use max() + 1 instead of nunique() to handle filtered users
num_users = positive_df['user_id'].max() + 1  # CRITICAL FIX
num_items = positive_df['item_id'].max() + 1  # CRITICAL FIX

print(f"      Max user ID: {positive_df['user_id'].max()}")
print(f"      Max item ID: {positive_df['item_id'].max()}")
print(f"      Model dimensions: {num_users} users x {num_items} items")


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


src = torch.tensor(train_df['user_id'].values)
dst = torch.tensor(train_df['item_id'].values)
edge_index = torch.stack([src, dst], dim=0)

adj_matrix = get_normalized_adj_matrix(num_users, num_items, edge_index)
model = LightGCN_Manual(num_users, num_items, adj_matrix, embedding_dim=64, n_layers=3)

# 5. Load or Train Model
print("\n[5/7] Loading model weights...")
weights_path = "lightgcn_weights.pth"

if os.path.exists(weights_path):
    model.load_state_dict(torch.load(weights_path))
    print(f"      ✓ Loaded pre-trained weights from {weights_path}")
else:
    print(f"      ⚠ No weights found. Training a quick model (10 epochs)...")
    
    def bpr_loss(users_emb, pos_items_emb, neg_items_emb):
        pos_scores = torch.sum(users_emb * pos_items_emb, dim=1)
        neg_scores = torch.sum(users_emb * neg_items_emb, dim=1)
        loss = -torch.mean(torch.nn.functional.logsigmoid(pos_scores - neg_scores))
        return loss
    
    def sample_batch(df, num_users, num_items, batch_size=1024):
        user_ids = np.random.randint(0, num_users, batch_size)
        pos_items = []
        neg_items = []
        
        for u in user_ids:
            pos_list = df[df['user_id'] == u]['item_id'].values
            if len(pos_list) == 0:
                pos_items.append(0)
                neg_items.append(0)
                continue
            
            pos = np.random.choice(pos_list)
            pos_items.append(pos)
            
            while True:
                neg = np.random.randint(0, num_items)
                if neg not in pos_list:
                    neg_items.append(neg)
                    break
        
        return torch.tensor(user_ids), torch.tensor(pos_items), torch.tensor(neg_items)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    
    for epoch in range(10):
        users, pos_items, neg_items = sample_batch(train_df, num_users, num_items)
        final_user_emb, final_item_emb = model()
        
        u_emb = final_user_emb[users]
        pos_i_emb = final_item_emb[pos_items]
        neg_i_emb = final_item_emb[neg_items]
        
        loss = bpr_loss(u_emb, pos_i_emb, neg_i_emb)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if epoch % 2 == 0:
            print(f"      Epoch {epoch}: Loss = {loss.item():.4f}")
    
    # Save the model
    torch.save(model.state_dict(), weights_path)
    print(f"      ✓ Model trained and saved to {weights_path}")

model.eval()

# 6. Evaluate
print("\n[6/7] Evaluating model performance...")
evaluator = RecommendationEvaluator(k_values=[5, 10, 20, 50])
test_user_ids = np.array(list(test_dict.keys()))

metrics = evaluator.evaluate_model(
    model=model,
    user_ids=test_user_ids,
    test_data=test_dict,
    num_items=num_items,
    device='cpu'
)

# 7. Generate Visualizations
print("\n[7/7] Generating visualization charts...")
visualizer = PerformanceVisualizer(save_dir="./")
k_values = [5, 10, 20, 50]

visualizer.plot_metrics_comparison(metrics)
visualizer.plot_precision_recall_curve(metrics, k_values)
visualizer.plot_ndcg_performance(metrics, k_values)
visualizer.plot_hit_rate_analysis(metrics, k_values)
visualizer.plot_all_metrics_summary(metrics)

# Display Results
print("\n" + "=" * 80)
print(" " * 25 + "EVALUATION RESULTS")
print("=" * 80)
print()

# Format metrics nicely
print("┌─────────────────────┬─────────────┐")
print("│ Metric              │    Score    │")
print("├─────────────────────┼─────────────┤")
for metric_name, value in sorted(metrics.items()):
    print(f"│ {metric_name:19s} │   {value:7.4f}   │")
print("└─────────────────────┴─────────────┘")

print("\n" + "=" * 80)
print("✓ Evaluation complete!")
print("  Charts saved to: notebooks/")
print("  - metrics_comparison.png")
print("  - precision_recall_curve.png")
print("  - ndcg_performance.png")
print("  - hit_rate_analysis.png")
print("  - all_metrics_summary.png")
print("=" * 80)
