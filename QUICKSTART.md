# 🚀 Quick Start Guide - Performance Evaluation

## Bước 1: Lưu Model Sau Khi Train

Mở `notebooks/LightGCN.ipynb`, sau khi chạy xong training, thêm cell này:

```python
# Lưu model weights
torch.save(model.state_dict(), 'lightgcn_weights.pth')
print('✓ Model đã được lưu!')
```

## Bước 2: Chạy Evaluation

### Cách 1: Jupyter Notebook (Khuyến nghị)

```bash
cd notebooks
jupyter notebook Evaluation.ipynb
```

Sau đó chạy tất cả cells (Cell > Run All)

### Cách 2: Python Script

```bash
cd src
python evaluate_model.py
```

## Kết Quả

Bạn sẽ nhận được:

✅ **Metrics:**
- Precision@5, @10, @20, @50
- Recall@5, @10, @20, @50  
- NDCG@5, @10, @20, @50
- Hit Rate@5, @10, @20, @50
- MRR (Mean Reciprocal Rank)

✅ **Biểu đồ (trong notebooks/):**
- `metrics_comparison.png` - So sánh tất cả metrics
- `precision_recall_curve.png` - Đường cong P-R
- `ndcg_performance.png` - Phân tích NDCG
- `hit_rate_analysis.png` - Phân tích Hit Rate
- `all_metrics_summary.png` - Tổng hợp toàn bộ

## Đọc Thêm

📖 Chi tiết đầy đủ: `EVALUATION_GUIDE.md`
