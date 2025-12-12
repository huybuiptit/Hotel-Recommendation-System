"""
Streamlit Demo Application for LightGCN Hotel Recommendation System

Run: streamlit run src/app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import scipy.sparse as sp
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import os
import sys

# Add src to path for imports
sys.path.append(os.path.dirname(__file__))

from evaluation_metrics import RecommendationEvaluator, train_test_split_by_user
from performance_visualization import PerformanceVisualizer

# Page config
st.set_page_config(
    page_title="Hotel Recommendation System",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .hotel-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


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
    """LightGCN Model for Recommendation"""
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


@st.cache_data
def load_data():
    """Load and preprocess data"""
    data_path = "../data/raw/7282_1.csv"
    if not os.path.exists(data_path):
        data_path = "./data/raw/7282_1.csv"
    
    df = pd.read_csv(data_path)
    df = df[['reviews.username', 'name', 'reviews.rating']].dropna()
    
    return df


@st.cache_data
def preprocess_data(df):
    """Encode users and items"""
    user_encoder = LabelEncoder()
    item_encoder = LabelEncoder()
    
    df_copy = df.copy()
    df_copy['user_id'] = user_encoder.fit_transform(df_copy['reviews.username'])
    df_copy['item_id'] = item_encoder.fit_transform(df_copy['name'])
    
    # Filter positive interactions (rating >= 3)
    positive_df = df_copy[df_copy['reviews.rating'] >= 3].copy()
    
    # Train/test split
    train_df, test_df, test_dict = train_test_split_by_user(
        positive_df[['user_id', 'item_id']], 
        test_ratio=0.2, 
        min_items_per_user=5
    )
    
    return df_copy, positive_df, train_df, test_df, test_dict, user_encoder, item_encoder


@st.cache_resource
def load_model(_train_df, num_users, num_items):
    """Load and cache the LightGCN model"""
    src = torch.tensor(_train_df['user_id'].values)
    dst = torch.tensor(_train_df['item_id'].values)
    edge_index = torch.stack([src, dst], dim=0)
    
    adj_matrix = get_normalized_adj_matrix(num_users, num_items, edge_index)
    model = LightGCN_Manual(num_users, num_items, adj_matrix, embedding_dim=64, n_layers=3)
    
    # Load weights if available
    weights_path = "./notebooks/lightgcn_weights.pth"
    if not os.path.exists(weights_path):
        weights_path = "../notebooks/lightgcn_weights.pth"
    
    if os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path))
        st.success("✅ Model weights loaded successfully!")
    else:
        st.warning("⚠️ No pretrained weights found. Using random initialization.")
    
    model.eval()
    return model


def get_recommendations(model, user_id, num_items, k=10, train_items=None):
    """Get top-K recommendations for a user"""
    with torch.no_grad():
        user_emb, item_emb = model()
        
        # Get scores for all items
        scores = torch.matmul(user_emb[user_id], item_emb.T)
        
        # Filter out training items if provided
        if train_items is not None:
            scores[list(train_items)] = -float('inf')
        
        # Get top-K items
        top_k_scores, top_k_items = torch.topk(scores, k)
        
    return top_k_items.numpy(), top_k_scores.numpy()


def main():
    # Header
    st.markdown('<p class="main-header">🏨 Hotel Recommendation System</p>', unsafe_allow_html=True)
    st.markdown("---")
    
    # Load data
    with st.spinner("Loading data..."):
        df = load_data()
        df_encoded, positive_df, train_df, test_df, test_dict, user_encoder, item_encoder = preprocess_data(df)
    
    num_users = positive_df['user_id'].max() + 1
    num_items = positive_df['item_id'].max() + 1
    
    # Sidebar
    with st.sidebar:
        st.header("📊 Dataset Statistics")
        st.metric("Total Users", f"{df['reviews.username'].nunique():,}")
        st.metric("Total Hotels", f"{df['name'].nunique():,}")
        st.metric("Total Reviews", f"{len(df):,}")
        st.metric("Positive Interactions", f"{len(positive_df):,}")
        
        st.markdown("---")
        st.header("🔧 Model Info")
        st.info("**Model:** LightGCN\n\n**Embedding Dim:** 64\n\n**Layers:** 3")
        
        st.markdown("---")
        page = st.radio("Navigation", ["🏠 Home", "🎯 Get Recommendations", "📈 Model Performance", "📊 Dataset Explorer"])
    
    # Load model
    model = load_model(train_df, num_users, num_items)
    
    # Main content based on page selection
    if page == "🏠 Home":
        st.header("Welcome to Hotel Recommendation System")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("About This System")
            st.write("""
            This is a **LightGCN-based** collaborative filtering recommendation system 
            for hotels. The system learns user preferences from historical reviews and 
            ratings to provide personalized hotel recommendations.
            
            **Key Features:**
            - Graph Neural Network based recommendations
            - Real-time prediction
            - Multiple evaluation metrics
            - Interactive exploration
            """)
        
        with col2:
            st.subheader("How to Use")
            st.write("""
            1. **Get Recommendations**: Select a user and get personalized hotel suggestions
            2. **Model Performance**: View detailed evaluation metrics
            3. **Dataset Explorer**: Explore the dataset and statistics
            
            Navigate using the sidebar menu!
            """)
        
        st.markdown("---")
        st.subheader("Quick Stats")
        
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Avg Rating", f"{df['reviews.rating'].mean():.2f}")
        col2.metric("Train Interactions", f"{len(train_df):,}")
        col3.metric("Test Interactions", f"{len(test_df):,}")
        col4.metric("Sparsity", f"{(1 - len(positive_df)/(num_users*num_items))*100:.2f}%")
    
    elif page == "🎯 Get Recommendations":
        st.header("Get Personalized Hotel Recommendations")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            # User selection
            user_names = df['reviews.username'].unique()
            selected_username = st.selectbox(
                "Select a user:",
                options=sorted(user_names),
                index=0
            )
        
        with col2:
            k = st.slider("Number of recommendations:", min_value=5, max_value=50, value=10, step=5)
        
        if st.button("🔍 Generate Recommendations", type="primary"):
            # Get user_id
            user_id = user_encoder.transform([selected_username])[0]
            
            # Get user's training items (to filter out)
            train_items = set(train_df[train_df['user_id'] == user_id]['item_id'].values)
            
            with st.spinner("Generating recommendations..."):
                rec_items, rec_scores = get_recommendations(
                    model, user_id, num_items, k=k, train_items=train_items
                )
                
                # Get hotel names
                hotel_names = item_encoder.inverse_transform(rec_items)
                
                st.success(f"✅ Top {k} recommendations for **{selected_username}**:")
                
                # Display recommendations
                for idx, (hotel, score) in enumerate(zip(hotel_names, rec_scores), 1):
                    st.markdown(f"""
                    <div class="hotel-card">
                        <h4>#{idx} - {hotel}</h4>
                        <p>Recommendation Score: {score:.4f}</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Show user's historical preferences
                st.markdown("---")
                st.subheader("📚 User's Historical Ratings")
                user_history = df_encoded[df_encoded['user_id'] == user_id][['name', 'reviews.rating']].sort_values('reviews.rating', ascending=False)
                user_history_display = user_history.copy()
                user_history_display.columns = ['Hotel Name', 'Rating']
                st.dataframe(user_history_display, use_container_width=True)
    
    elif page == "📈 Model Performance":
        st.header("Model Performance Metrics")
        
        # Evaluate model
        with st.spinner("Evaluating model performance..."):
            evaluator = RecommendationEvaluator(k_values=[5, 10, 20, 50])
            test_user_ids = np.array(list(test_dict.keys()))
            
            metrics = evaluator.evaluate_model(
                model=model,
                user_ids=test_user_ids,
                test_data=test_dict,
                num_items=num_items,
                device='cpu'
            )
        
        st.success("✅ Evaluation complete!")
        
        # Display metrics in tabs
        tab1, tab2, tab3, tab4, tab5 = st.tabs(["📊 Overview", "🎯 Precision & Recall", "📈 NDCG", "🎪 Hit Rate", "🏆 MRR"])
        
        with tab1:
            st.subheader("All Metrics Summary")
            
            # Create metrics grid
            col1, col2, col3, col4 = st.columns(4)
            
            k_vals = [5, 10, 20, 50]
            for i, k in enumerate(k_vals):
                with [col1, col2, col3, col4][i]:
                    st.markdown(f"### K = {k}")
                    st.metric("Precision", f"{metrics[f'Precision@{k}']:.4f}")
                    st.metric("Recall", f"{metrics[f'Recall@{k}']:.4f}")
                    st.metric("NDCG", f"{metrics[f'NDCG@{k}']:.4f}")
                    st.metric("Hit Rate", f"{metrics[f'HitRate@{k}']:.4f}")
            
            st.markdown("---")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Mean Reciprocal Rank (MRR)", f"{metrics['MRR']:.4f}")
        
        with tab2:
            st.subheader("Precision & Recall Analysis")
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
            
            k_vals = [5, 10, 20, 50]
            precision_vals = [metrics[f'Precision@{k}'] for k in k_vals]
            recall_vals = [metrics[f'Recall@{k}'] for k in k_vals]
            
            ax1.plot(k_vals, precision_vals, marker='o', linewidth=2, markersize=8, color='#1f77b4')
            ax1.set_xlabel('K', fontsize=12)
            ax1.set_ylabel('Precision@K', fontsize=12)
            ax1.set_title('Precision vs K', fontsize=14, fontweight='bold')
            ax1.grid(True, alpha=0.3)
            
            ax2.plot(k_vals, recall_vals, marker='s', linewidth=2, markersize=8, color='#ff7f0e')
            ax2.set_xlabel('K', fontsize=12)
            ax2.set_ylabel('Recall@K', fontsize=12)
            ax2.set_title('Recall vs K', fontsize=14, fontweight='bold')
            ax2.grid(True, alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)
            
            st.info("""
            **Precision@K**: Tỷ lệ các items được recommend đúng trong top-K  
            **Recall@K**: Tỷ lệ các items đúng được tìm thấy trong top-K
            """)
        
        with tab3:
            st.subheader("NDCG (Normalized Discounted Cumulative Gain)")
            
            fig, ax = plt.subplots(figsize=(10, 6))
            
            k_vals = [5, 10, 20, 50]
            ndcg_vals = [metrics[f'NDCG@{k}'] for k in k_vals]
            
            ax.plot(k_vals, ndcg_vals, marker='D', linewidth=2, markersize=8, color='#2ca02c')
            ax.set_xlabel('K', fontsize=12)
            ax.set_ylabel('NDCG@K', fontsize=12)
            ax.set_title('NDCG vs K', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)
            
            st.info("**NDCG**: Đo lường chất lượng ranking, items đúng ở vị trí cao hơn được đánh giá tốt hơn")
        
        with tab4:
            st.subheader("Hit Rate Analysis")
            
            fig, ax = plt.subplots(figsize=(10, 6))
            
            k_vals = [5, 10, 20, 50]
            hitrate_vals = [metrics[f'HitRate@{k}'] for k in k_vals]
            
            ax.bar(k_vals, hitrate_vals, color='#d62728', alpha=0.7, width=3)
            ax.set_xlabel('K', fontsize=12)
            ax.set_ylabel('Hit Rate@K', fontsize=12)
            ax.set_title('Hit Rate vs K', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            st.pyplot(fig)
            
            st.info("**Hit Rate@K**: Tỷ lệ users có ít nhất 1 item đúng trong top-K recommendations")
        
        with tab5:
            st.subheader("Mean Reciprocal Rank (MRR)")
            
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.metric("MRR Score", f"{metrics['MRR']:.4f}", help="Higher is better")
            
            with col2:
                st.info("""
                **MRR** đo lường vị trí trung bình của item đúng đầu tiên trong danh sách recommendations.
                
                Formula: MRR = 1/N × Σ(1/rank_i)
                
                Giá trị càng cao càng tốt (max = 1.0)
                """)
    
    else:  # Dataset Explorer
        st.header("Dataset Explorer")
        
        tab1, tab2, tab3 = st.tabs(["📋 Raw Data", "📊 Rating Distribution", "👥 User Statistics"])
        
        with tab1:
            st.subheader("Sample Data")
            st.dataframe(df.head(100), use_container_width=True)
            
            if st.button("Download Full Dataset"):
                csv = df.to_csv(index=False)
                st.download_button(
                    label="Download CSV",
                    data=csv,
                    file_name="hotel_reviews.csv",
                    mime="text/csv"
                )
        
        with tab2:
            st.subheader("Rating Distribution")
            
            fig, ax = plt.subplots(figsize=(10, 6))
            rating_counts = df['reviews.rating'].value_counts().sort_index()
            ax.bar(rating_counts.index, rating_counts.values, color='skyblue', edgecolor='navy')
            ax.set_xlabel('Rating', fontsize=12)
            ax.set_ylabel('Count', fontsize=12)
            ax.set_title('Distribution of Ratings', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            st.pyplot(fig)
            
            col1, col2, col3 = st.columns(3)
            col1.metric("Mean Rating", f"{df['reviews.rating'].mean():.2f}")
            col2.metric("Median Rating", f"{df['reviews.rating'].median():.1f}")
            col3.metric("Std Dev", f"{df['reviews.rating'].std():.2f}")
        
        with tab3:
            st.subheader("User Activity Statistics")
            
            user_activity = df.groupby('reviews.username').size().reset_index(name='num_reviews')
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Most Active User", f"{user_activity['num_reviews'].max()} reviews")
                st.metric("Avg Reviews per User", f"{user_activity['num_reviews'].mean():.1f}")
            
            with col2:
                st.metric("Median Reviews per User", f"{user_activity['num_reviews'].median():.0f}")
                st.metric("Total Active Users", f"{len(user_activity):,}")
            
            # Activity distribution
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.hist(user_activity['num_reviews'], bins=50, color='coral', edgecolor='darkred', alpha=0.7)
            ax.set_xlabel('Number of Reviews', fontsize=12)
            ax.set_ylabel('Number of Users', fontsize=12)
            ax.set_title('User Activity Distribution', fontsize=14, fontweight='bold')
            ax.grid(True, alpha=0.3, axis='y')
            
            plt.tight_layout()
            st.pyplot(fig)
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<p style='text-align: center; color: gray;'>Built with ❤️ using Streamlit & LightGCN</p>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
