import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 1. Đọc và Tiền xử lý dữ liệu
# Đọc file CSV (xử lý lỗi encoding nếu có)
try:
    df = pd.read_csv('D:/Hotel_recommendation_system/data/raw/7282_1.csv')
except:
    df = pd.read_csv('D:/Hotel_recommendation_system/data/raw/7282_1.csv', encoding='latin1')

# Lọc lấy các trường thông tin quan trọng cho Recommendation System
# UserID: reviews.username
# ItemID: name (Tên khách sạn)
# Rating: reviews.rating
data = df[['reviews.username', 'name', 'reviews.rating']].dropna()
data.columns = ['UserID', 'ItemID', 'Rating']

# ---------------------------------------------------------
# 2. Vẽ Biểu đồ 1: Long-tail Distribution (Phân phối đuôi dài)
# ---------------------------------------------------------
# Đếm số lượng tương tác của mỗi user và sắp xếp giảm dần
user_counts = data['UserID'].value_counts().values

plt.figure(figsize=(10, 6))
plt.plot(range(len(user_counts)), user_counts, color='blue', linewidth=2)
plt.title('Long-tail Distribution of User Interactions', fontsize=14)
plt.xlabel('User Rank (Sorted by Activity)', fontsize=12)
plt.ylabel('Number of Interactions', fontsize=12)
plt.grid(True, linestyle='--', alpha=0.6)

# Thêm chú thích trực quan vào biểu đồ
plt.text(len(user_counts)*0.05, max(user_counts)*0.8, 'Head (Active Users)', fontsize=10, color='red', fontweight='bold')
plt.text(len(user_counts)*0.6, max(user_counts)*0.1, 'Long-tail (Sparse Data)', fontsize=10, color='red', fontweight='bold')

plt.savefig('long_tail_distribution.png')
plt.show()

# ---------------------------------------------------------
# 3. Vẽ Biểu đồ 2: Rating Distribution (Phân phối điểm đánh giá)
# ---------------------------------------------------------
plt.figure(figsize=(8, 6))
sns.countplot(x='Rating', data=data, palette='viridis')
plt.title('Distribution of Ratings', fontsize=14)
plt.xlabel('Rating Score', fontsize=12)
plt.ylabel('Count', fontsize=12)
plt.grid(axis='y', linestyle='--', alpha=0.7)

plt.savefig('rating_distribution.png')
plt.show()

# ---------------------------------------------------------
# 4. Vẽ Biểu đồ 3: Sparsity Heatmap (Mật độ thưa)
# ---------------------------------------------------------
# Lấy mẫu Top 50 Users và Top 50 Items hoạt động nhiều nhất để hình ảnh rõ ràng
top_users = data['UserID'].value_counts().head(50).index
top_items = data['ItemID'].value_counts().head(50).index

subset = data[data['UserID'].isin(top_users) & data['ItemID'].isin(top_items)]

# Tạo ma trận pivot (User x Item) -> Nếu có tương tác thì = 1, không = 0
matrix = subset.pivot_table(index='UserID', columns='ItemID', values='Rating', aggfunc='count').fillna(0)
matrix = (matrix > 0).astype(int)

plt.figure(figsize=(10, 8))
# cmap='binary': Màu trắng là 0 (Missing interaction), Màu đen là 1 (Observed interaction)
sns.heatmap(matrix, cbar=False, cmap='binary', linewidths=0.1, linecolor='lightgray')
plt.title('Sparsity Heatmap (Sample: Top 50 Users x Top 50 Hotels)', fontsize=14)
plt.xlabel('Hotel ID', fontsize=12)
plt.ylabel('User ID', fontsize=12)
plt.xticks([]) # Ẩn tên chi tiết để tránh rối mắt
plt.yticks([])

plt.savefig('sparsity_heatmap.png')
plt.show()