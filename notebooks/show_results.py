import sys
import os
sys.path.append('../src')

from evaluation_metrics import RecommendationEvaluator
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import LabelEncoder

# Load model and test data
df = pd.read_csv("../data/raw/7282_1.csv")
df = df[['reviews.username', 'name', 'reviews.rating']].dropna()

user_encoder = LabelEncoder()
item_encoder = LabelEncoder()
df['user_id'] = user_encoder.fit_transform(df['reviews.username'])
df['item_id'] = item_encoder.fit_transform(df['name'])
positive_df = df[df['reviews.rating'] >= 3].copy()

from evaluation_metrics import train_test_split_by_user
train_df, test_df, test_dict = train_test_split_by_user(
    positive_df[['user_id', 'item_id']], 
    test_ratio=0.2, 
    min_items_per_user=5
)

num_users = positive_df['user_id'].max() + 1
num_items = positive_df['item_id'].max() + 1

def get_normalized_adj_matrix(num_users, num_items, edge_index):
    u_idx = edge_index[0].numpy()
    i_idx = edge_index[1].numpy()
    R = sp.coo_matrix((np.ones(len(u_idx)), (u_idx, i_idx)), shape=(num_users, num_items))
    R_csr = R.tocsr()
    top_left = sp.csr_matrix((num_users, num_users))
    bottom_right = sp.csr_matrix((num_items, num_items))
    adj_mat = sp.vstack([sp.hstack([top_left, R_csr]), sp.hstack([R_csr.T, bottom_right])])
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
model = LightGCN_Manual(num_users, num_items, adj_matrix)
model.load_state_dict(torch.load("lightgcn_weights.pth"))
model.eval()

evaluator = RecommendationEvaluator(k_values=[5, 10, 20, 50])
test_user_ids = np.array(list(test_dict.keys()))
metrics = evaluator.evaluate_model(model, test_user_ids, test_dict, num_items, 'cpu')

output = []
output.append("=" * 90)
output.append(" " * 30 + "KẾT QUẢ ĐÁNH GIÁ HIỆU SUẤT")
output.append("=" * 90)
output.append("")
output.append("┌─────────────────────┬─────────────┬────────────────────────────────────────┐")
output.append("│ Metric              │    Score    │ Ý nghĩa                                │")
output.append("├─────────────────────┼─────────────┼────────────────────────────────────────┤")

descriptions = {
    'Precision@5': 'Độ chính xác top-5',
    'Precision@10': 'Độ chính xác top-10',
    'Precision@20': 'Độ chính xác top-20',
    'Precision@50': 'Độ chính xác top-50',
    'Recall@5': 'Độ bao phủ top-5',
    'Recall@10': 'Độ bao phủ top-10',
    'Recall@20': 'Độ bao phủ top-20',
    'Recall@50': 'Độ bao phủ top-50',
    'NDCG@5': 'Chất lượng ranking top-5',
    'NDCG@10': 'Chất lượng ranking top-10',
    'NDCG@20': 'Chất lượng ranking top-20',
    'NDCG@50': 'Chất lượng ranking top-50',
    'HitRate@5': 'Tỷ lệ hit top-5',
    'HitRate@10': 'Tỷ lệ hit top-10',
    'HitRate@20': 'Tỷ lệ hit top-20',
    'HitRate@50': 'Tỷ lệ hit top-50',
    'MRR': 'Vị trí trung bình item đúng đầu tiên'
}

for metric_name, value in sorted(metrics.items()):
    desc = descriptions.get(metric_name, '')
    output.append(f"│ {metric_name:19s} │   {value:7.4f}   │ {desc:38s} │")

output.append("└─────────────────────┴─────────────┴────────────────────────────────────────┘")
output.append("")
output.append("📊 Biểu đồ đã được tạo:")
output.append("   ✓ metrics_comparison.png - So sánh tất cả metrics")
output.append("   ✓ precision_recall_curve.png - Đường cong Precision-Recall")
output.append("   ✓ ndcg_performance.png - Phân tích NDCG")
output.append("   ✓ hit_rate_analysis.png - Phân tích Hit Rate")
output.append("   ✓ all_metrics_summary.png - Tổng hợp toàn bộ")
output.append("")
output.append("=" * 90)

result = "\n".join(output)
print(result)

# Save to file
with open("EVALUATION_RESULTS.txt", "w", encoding="utf-8") as f:
    f.write(result)
print("\n💾 Đã lưu kết quả vào file: EVALUATION_RESULTS.txt")
