# LightGCN Hotel Recommendation System - Performance Evaluation

## 📋 Tổng Quan (Overview)

Hệ thống đánh giá hiệu suất toàn diện cho mô hình LightGCN trong việc gợi ý khách sạn. Bao gồm nhiều metrics chuẩn trong nghiên cứu recommendation systems và các biểu đồ trực quan hóa chi tiết.

## 📊 Metrics Được Triển Khai (Implemented Metrics)

### 1. **Precision@K**
- **Định nghĩa**: Tỷ lệ các khách sạn được gợi ý là phù hợp trong top-K
- **Công thức**: `Precision@K = (Số items phù hợp trong top-K) / K`
- **Ý nghĩa**: Càng cao càng tốt - cho biết độ chính xác của recommendations

### 2. **Recall@K**
- **Định nghĩa**: Tỷ lệ các khách sạn phù hợp được tìm thấy trong top-K
- **Công thức**: `Recall@K = (Số items phù hợp trong top-K) / (Tổng số items phù hợp)`
- **Ý nghĩa**: Càng cao càng tốt - cho biết độ bao phủ của recommendations

### 3. **NDCG@K** (Normalized Discounted Cumulative Gain)
- **Định nghĩa**: Đánh giá chất lượng ranking, ưu tiên items phù hợp ở vị trí cao
- **Công thức**: `NDCG@K = DCG@K / IDCG@K`
- **Ý nghĩa**: Giá trị gần 1.0 là tốt - xem xét cả relevance và position

### 4. **Hit Rate@K**
- **Định nghĩa**: Tỷ lệ users có ít nhất 1 item phù hợp trong top-K
- **Công thức**: `Hit Rate@K = (Số users có hit) / (Tổng số users)`
- **Ý nghĩa**: Đánh giá xem model có gợi ý đúng cho mỗi user không

### 5. **MRR** (Mean Reciprocal Rank)
- **Định nghĩa**: Vị trí trung bình của item phù hợp đầu tiên
- **Công thức**: `MRR = Average(1 / rank_of_first_relevant_item)`
- **Ý nghĩa**: Càng cao càng tốt - items phù hợp xuất hiện sớm hơn

## 📁 Cấu Trúc Files (File Structure)

```
Hotel_recommendation_system/
├── src/
│   ├── evaluation_metrics.py          # Module chứa tất cả metrics
│   ├── performance_visualization.py   # Module tạo biểu đồ
│   ├── evaluate_model.py             # Script đánh giá standalone
│   └── data_processing_chart.py      # Data analysis charts
├── notebooks/
│   ├── LightGCN.ipynb               # Training notebook
│   ├── Evaluation.ipynb             # Evaluation notebook
│   └── lightgcn_weights.pth         # Saved model weights
├── data/
│   └── raw/
│       └── 7282_1.csv               # Hotel review dataset
└── requirements.txt                  # Dependencies
```

## 🚀 Hướng Dẫn Sử Dụng (Usage Guide)

### Bước 1: Cài Đặt Dependencies

```bash
cd Hotel_recommendation_system
pip install -r requirements.txt
```

### Bước 2: Train Model

1. Mở `notebooks/LightGCN.ipynb`
2. Chạy tất cả cells để train model
3. **QUAN TRỌNG**: Thêm cell sau cùng để lưu model:
   ```python
   # Save trained model
   torch.save(model.state_dict(), 'lightgcn_weights.pth')
   print('✓ Model saved!')
   ```

### Bước 3: Đánh Giá Model

#### Cách 1: Sử Dụng Jupyter Notebook (Recommended)

```bash
cd notebooks
jupyter notebook Evaluation.ipynb
```

Notebook sẽ tự động:
- Load trained model
- Chia train/test sets
- Tính toán tất cả metrics
- Tạo các biểu đồ visualization

#### Cách 2: Sử Dụng Script Python

```bash
cd src
python evaluate_model.py
```

### Bước 4: Xem Kết Quả

Sau khi chạy evaluation, các files sau sẽ được tạo trong `notebooks/`:

**📊 Biểu đồ được tạo (Generated Charts):**
- `metrics_comparison.png` - So sánh tất cả metrics
- `precision_recall_curve.png` - Đường cong Precision-Recall
- `ndcg_performance.png` - Phân tích NDCG@K
- `hit_rate_analysis.png` - Phân tích Hit Rate
- `all_metrics_summary.png` - Tổng hợp toàn bộ metrics

## 📈 Ví Dụ Kết Quả (Example Results)

```
=============================================================
         PERFORMANCE EVALUATION RESULTS
=============================================================

HitRate@10          : 0.7523
HitRate@20          : 0.8245
HitRate@5           : 0.6234
HitRate@50          : 0.9012
MRR                 : 0.3456
NDCG@10             : 0.4123
NDCG@20             : 0.4567
NDCG@5              : 0.3789
NDCG@50             : 0.5234
Precision@10        : 0.2345
Precision@20        : 0.1876
Precision@5         : 0.2890
Precision@50        : 0.1234
Recall@10           : 0.3456
Recall@20           : 0.5234
Recall@5            : 0.2123
Recall@50           : 0.7890

=============================================================
```

## 🎯 Giải Thích Kết Quả (Interpreting Results)

### Metrics cao = Model tốt
- **Precision@K**: > 0.3 là tốt
- **Recall@K**: > 0.4 là tốt  
- **NDCG@K**: > 0.4 là tốt
- **Hit Rate@K**: > 0.7 là tốt
- **MRR**: > 0.3 là tốt

### Xu hướng thông thường:
- **K tăng** → Precision giảm, Recall tăng
- **NDCG** tăng khi relevant items ở vị trí cao hơn
- **Hit Rate** tăng khi K tăng

## 🔧 Tùy Chỉnh (Customization)

### Thay đổi K values:

```python
evaluator = RecommendationEvaluator(k_values=[5, 10, 15, 20, 30, 50, 100])
```

### Thay đổi test ratio:

```python
train_df, test_df, test_dict = train_test_split_by_user(
    df, 
    test_ratio=0.3,  # 30% for testing
    min_items_per_user=3
)
```

### Tạo thêm biểu đồ:

```python
visualizer = PerformanceVisualizer(save_dir="./results")

# Training progress over epochs
visualizer.plot_training_progress(
    epoch_metrics=[...],  # List of metrics per epoch
    metric_names=['Precision@10', 'Recall@10', 'NDCG@10']
)
```

## 📚 API Reference

### evaluation_metrics.py

#### `RecommendationEvaluator`
```python
evaluator = RecommendationEvaluator(k_values=[5, 10, 20, 50])

# Evaluate entire model
metrics = evaluator.evaluate_model(
    model,
    user_ids,
    test_data,
    num_items
)

# Evaluate single user
user_metrics = evaluator.evaluate_user(
    recommended_items,  # np.array of item IDs
    relevant_items      # np.array of ground truth item IDs
)
```

#### Individual Metrics Functions
```python
from evaluation_metrics import (
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
    hit_rate_at_k,
    mrr
)

score = precision_at_k(recommended, relevant, k=10)
```

### performance_visualization.py

#### `PerformanceVisualizer`
```python
visualizer = PerformanceVisualizer(save_dir="./charts")

# Generate all visualizations
visualizer.plot_metrics_comparison(metrics)
visualizer.plot_precision_recall_curve(metrics, k_values)
visualizer.plot_ndcg_performance(metrics, k_values)
visualizer.plot_hit_rate_analysis(metrics, k_values)
visualizer.plot_all_metrics_summary(metrics)
visualizer.plot_training_progress(epoch_metrics)
```

## ⚡ Performance Tips

1. **Vectorization**: Metrics được tính toán vectorized cho tốc độ cao
2. **Batch Evaluation**: Đánh giá nhiều users cùng lúc
3. **GPU Support**: Model có thể chạy trên GPU nếu có
4. **Caching**: Embeddings được cache trong evaluation

## 🐛 Troubleshooting

### Lỗi: "No pre-trained weights found"
- **Giải pháp**: Train model trước bằng `LightGCN.ipynb` và save weights

### Lỗi: "Too few interactions per user"
- **Giải pháp**: Giảm `min_items_per_user` trong `train_test_split_by_user()`

### Biểu đồ không hiển thị
- **Giải pháp**: Kiểm tra matplotlib backend, thử `plt.switch_backend('Agg')`

## 📖 References

1. He, X., et al. (2020). "LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation"
2. Rendle, S., et al. (2009). "BPR: Bayesian Personalized Ranking from Implicit Feedback"
3. Järvelin, K., & Kekäläinen, J. (2002). "Cumulated gain-based evaluation of IR techniques"

## 📝 Notes

- Tất cả metrics được tính dựa trên positive interactions (rating >= 3)
- Train/test split được thực hiện per-user để tránh data leakage
- Visualizations tự động được saved với resolution cao (300 DPI)
- Model weights được saved theo PyTorch state_dict format

## 🎉 Kết Luận

Hệ thống evaluation này cung cấp đầy đủ công cụ để:
- ✅ Đánh giá chính xác hiệu suất model
- ✅ So sánh các versions khác nhau
- ✅ Hiểu rõ strengths/weaknesses của model
- ✅ Tạo reports chuyên nghiệp với visualizations

Chúc bạn đánh giá model thành công! 🚀
