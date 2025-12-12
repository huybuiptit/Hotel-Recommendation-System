# So Sánh Hiệu Suất: LightGCN vs Matrix Factorization

## 📊 Tổng Quan Kết Quả

### Thống Kê Tổng Thể
- **LightGCN thắng**: 15/17 metrics (88.2%)
- **Matrix Factorization thắng**: 2/17 metrics (11.8%)  
- **Cải thiện trung bình**: +15.85%

---

## 📈 Bảng So Sánh Chi Tiết

| Metric | LightGCN | Matrix Factorization | Cải Thiện (%) | Người Thắng |
|--------|----------|---------------------|---------------|-------------|
| **Precision@5** | 0.0727 | 0.0645 | **+12.82%** | 🏆 LightGCN |
| **Precision@10** | 0.0541 | 0.0403 | **+34.36%** | 🏆 LightGCN |
| **Precision@20** | 0.0366 | 0.0267 | **+37.21%** | 🏆 LightGCN |
| **Precision@50** | 0.0240 | 0.0164 | **+46.10%** | 🏆 LightGCN |
| **Recall@5** | 0.1441 | 0.1552 | -7.11% | 🏆 MF |
| **Recall@10** | 0.2019 | 0.1808 | **+11.67%** | 🏆 LightGCN  |
| **Recall@20** | 0.2589 | 0.2259 | **+14.60%** | 🏆 LightGCN |
| **Recall@50** | 0.3856 | 0.3209 | **+20.16%** | 🏆 LightGCN |
| **NDCG@5** | 0.1399 | 0.1440 | -2.87% | 🏆 MF |
| **NDCG@10** | 0.1612 | 0.1537 | **+4.88%** | 🏆 LightGCN |
| **NDCG@20** | 0.1791 | 0.1681 | **+6.59%** | 🏆 LightGCN |
| **NDCG@50** | 0.2134 | 0.1923 | **+10.98%** | 🏆 LightGCN |
| **HitRate@5** | 0.3202 | 0.3037 | **+5.44%** | 🏆 LightGCN |
| **HitRate@10** | 0.4442 | 0.3636 | **+22.16%** | 🏆 LightGCN |
| **HitRate@20** | 0.5434 | 0.4339 | **+25.24%** | 🏆 LightGCN |
| **HitRate@50** | 0.7045 | 0.5888 | **+19.65%** | 🏆 LightGCN |
| **MRR** | 0.2428 | 0.2256 | **+7.62%** | 🏆 LightGCN |

---

## 🔍 Phân Tích Theo Loại Metric

### 1. Precision (Độ Chính Xác)
**Kết luận**: LightGCN vượt trội ở tất cả các K

- **K=5**: LightGCN tốt hơn +12.82%
- **K=10**: LightGCN tốt hơn +34.36%  
- **K=20**: LightGCN tốt hơn +37.21%
- **K=50**: LightGCN tốt hơn +46.10% ⭐ **Cải thiện lớn nhất**

> **Ý nghĩa**: LightGCN đưa ra recommendations chính xác hơn đáng kể, đặc biệt khi tăng K.

### 2. Recall (Độ Bao Phủ)
**Kết luận**: LightGCN tốt hơn ở K≥10

- **K=5**: MF tốt hơn +7.11% (MF thắng ở K nhỏ)
- **K=10**: LightGCN tốt hơn +11.67%
- **K=20**: LightGCN tốt hơn +14.60%
- **K=50**: LightGCN tốt hơn +20.16%

> **Ý nghĩa**: MF tốt hơn một chút ở top-5, nhưng LightGCN tìm được nhiều items đúng hơn khi mở rộng danh sách.

### 3. NDCG (Chất Lượng Ranking)
**Kết luận**: LightGCN tốt hơn ở K≥10

- **K=5**: MF tốt hơn +2.87% (MF thắng ở K nhỏ)
- **K=10**: LightGCN tốt hơn +4.88%
- **K=20**: LightGCN tốt hơn +6.59%
- **K=50**: LightGCN tốt hơn +10.98%

> **Ý nghĩa**: MF có ranking tốt hơn một chút ở top-5, nhưng LightGCN xếp hạng tốt hơn khi danh sách dài hơn.

### 4. Hit Rate (Tỷ Lệ Trúng Đích)
**Kết luận**: LightGCN vượt trội ở tất cả các K

- **K=5**: LightGCN tốt hơn +5.44%
- **K=10**: LightGCN tốt hơn +22.16%
- **K=20**: LightGCN tốt hơn +25.24% ⭐ **Cải thiện lớn nhất**
- **K=50**: LightGCN tốt hơn +19.65%

> **Ý nghĩa**: LightGCN giúp nhiều users hơn tìm thấy ít nhất 1 item phù hợp.

### 5. MRR (Mean Reciprocal Rank)
**Kết luận**: LightGCN tốt hơn +7.62%

> **Ý nghĩa**: Item phù hợp đầu tiên xuất hiện sớm hơn trong danh sách của LightGCN.

---

## 💡 Kết Luận

### ✅ Ưu Điểm của LightGCN
1. **Precision cao hơn rất nhiều** - Đặc biệt khi K tăng (cải thiện lên đến 46%)
2. **Hit Rate vượt trội** - Phục vụ được nhiều users hơn (cải thiện 5-25%)
3. **Recall tốt hơn ở K lớn** - Tìm được nhiều items phù hợp hơn
4. **NDCG tốt hơn ở K lớn** - Ranking chất lượng cao hơn
5. **Tổng thể vượt trội** - Thắng 15/17 metrics

### ⚠️ Trường Hợp MF Tốt Hơn
1. **Recall@5** - MF tốt hơn 7.11% ở top-5 recommendations
2. **NDCG@5** - MF có ranking tốt hơn 2.87% ở top-5

### 🎯 Khuyến Nghị
- **Sử dụng LightGCN** cho hệ thống recommendation tổng quát
- **Lý do**:
  - Cải thiện tổng thể +15.85%
  - Vượt trội ở hầu hết metrics quan trọng
  - Đặc biệt tốt với danh sách recommendations dài (K≥10)
  - Graph Neural Network học được mối quan hệ higher-order giữa users và items

---

## 📁 Files Tham Khảo

**Báo cáo chi tiết:**
- [`MODEL_COMPARISON.txt`](file:///d:/Hotel_recommendation_system/notebooks/MODEL_COMPARISON.txt) - Bảng so sánh đầy đủ

**Biểu đồ trực quan:**
- [`model_comparison_charts.png`](file:///d:/Hotel_recommendation_system/notebooks/model_comparison_charts.png) - Biểu đồ so sánh 4 metrics chính
- [`improvement_heatmap.png`](file:///d:/Hotel_recommendation_system/notebooks/improvement_heatmap.png) - Heatmap cải thiện theo K

**Script tạo báo cáo:**
- [`compare_models.py`](file:///d:/Hotel_recommendation_system/src/compare_models.py) - Script Python để chạy lại so sánh

---

## 🚀 Chạy Lại So Sánh

Để cập nhật kết quả so sánh:

```bash
cd d:\Hotel_recommendation_system
.venv\Scripts\python.exe src\compare_models.py
```

Script sẽ tự động:
1. Load data và tạo train/test split
2. Evaluate cả LightGCN và MF
3. Tạo bảng so sánh chi tiết
4. Generate biểu đồ visualization
5. Lưu kết quả vào `notebooks/MODEL_COMPARISON.txt`
