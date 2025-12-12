"""
Performance Evaluation Metrics for Recommendation Systems
Implements standard metrics: Precision@K, Recall@K, NDCG@K, Hit Rate@K, MRR
"""

import numpy as np
import torch
from typing import List, Dict, Tuple


def precision_at_k(recommended: np.ndarray, relevant: np.ndarray, k: int) -> float:
    """
    Calculate Precision@K for a single user
    
    Args:
        recommended: Array of recommended item IDs (sorted by score)
        relevant: Array of relevant (ground truth) item IDs
        k: Number of top items to consider
    
    Returns:
        Precision@K score (between 0 and 1)
    """
    if k == 0 or len(relevant) == 0:
        return 0.0
    
    top_k = recommended[:k]
    relevant_set = set(relevant)
    hits = sum(1 for item in top_k if item in relevant_set)
    
    return hits / k


def recall_at_k(recommended: np.ndarray, relevant: np.ndarray, k: int) -> float:
    """
    Calculate Recall@K for a single user
    
    Args:
        recommended: Array of recommended item IDs (sorted by score)
        relevant: Array of relevant (ground truth) item IDs
        k: Number of top items to consider
    
    Returns:
        Recall@K score (between 0 and 1)
    """
    if len(relevant) == 0:
        return 0.0
    
    top_k = recommended[:k]
    relevant_set = set(relevant)
    hits = sum(1 for item in top_k if item in relevant_set)
    
    return hits / len(relevant)


def ndcg_at_k(recommended: np.ndarray, relevant: np.ndarray, k: int) -> float:
    """
    Calculate NDCG@K (Normalized Discounted Cumulative Gain) for a single user
    
    Args:
        recommended: Array of recommended item IDs (sorted by score)
        relevant: Array of relevant (ground truth) item IDs
        k: Number of top items to consider
    
    Returns:
        NDCG@K score (between 0 and 1)
    """
    if len(relevant) == 0:
        return 0.0
    
    top_k = recommended[:k]
    relevant_set = set(relevant)
    
    # Calculate DCG
    dcg = 0.0
    for i, item in enumerate(top_k):
        if item in relevant_set:
            # Gain = 1 for relevant items, discount by log2(position + 2)
            dcg += 1.0 / np.log2(i + 2)
    
    # Calculate IDCG (Ideal DCG)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(relevant), k)))
    
    if idcg == 0:
        return 0.0
    
    return dcg / idcg


def hit_rate_at_k(recommended: np.ndarray, relevant: np.ndarray, k: int) -> float:
    """
    Calculate Hit Rate@K for a single user (1 if any relevant item in top-K, else 0)
    
    Args:
        recommended: Array of recommended item IDs (sorted by score)
        relevant: Array of relevant (ground truth) item IDs
        k: Number of top items to consider
    
    Returns:
        Hit Rate@K score (0 or 1)
    """
    if len(relevant) == 0:
        return 0.0
    
    top_k = recommended[:k]
    relevant_set = set(relevant)
    
    return 1.0 if any(item in relevant_set for item in top_k) else 0.0


def mrr(recommended: np.ndarray, relevant: np.ndarray) -> float:
    """
    Calculate Mean Reciprocal Rank for a single user
    
    Args:
        recommended: Array of recommended item IDs (sorted by score)
        relevant: Array of relevant (ground truth) item IDs
    
    Returns:
        MRR score (between 0 and 1)
    """
    if len(relevant) == 0:
        return 0.0
    
    relevant_set = set(relevant)
    
    for i, item in enumerate(recommended):
        if item in relevant_set:
            return 1.0 / (i + 1)
    
    return 0.0


class RecommendationEvaluator:
    """
    Comprehensive evaluator for recommendation systems
    """
    
    def __init__(self, k_values: List[int] = [5, 10, 20, 50]):
        """
        Initialize evaluator
        
        Args:
            k_values: List of K values to evaluate metrics at
        """
        self.k_values = k_values
        
    def evaluate_user(self, recommended: np.ndarray, relevant: np.ndarray) -> Dict[str, float]:
        """
        Evaluate all metrics for a single user
        
        Args:
            recommended: Array of recommended item IDs (sorted by score)
            relevant: Array of relevant (ground truth) item IDs
        
        Returns:
            Dictionary of metric names and scores
        """
        metrics = {}
        
        for k in self.k_values:
            metrics[f'Precision@{k}'] = precision_at_k(recommended, relevant, k)
            metrics[f'Recall@{k}'] = recall_at_k(recommended, relevant, k)
            metrics[f'NDCG@{k}'] = ndcg_at_k(recommended, relevant, k)
            metrics[f'HitRate@{k}'] = hit_rate_at_k(recommended, relevant, k)
        
        metrics['MRR'] = mrr(recommended, relevant)
        
        return metrics
    
    def evaluate_batch(self, 
                       recommended_list: List[np.ndarray], 
                       relevant_list: List[np.ndarray]) -> Dict[str, float]:
        """
        Evaluate metrics for multiple users and return average scores
        
        Args:
            recommended_list: List of recommended item arrays for each user
            relevant_list: List of relevant item arrays for each user
        
        Returns:
            Dictionary of average metric scores
        """
        all_metrics = []
        
        for recommended, relevant in zip(recommended_list, relevant_list):
            user_metrics = self.evaluate_user(recommended, relevant)
            all_metrics.append(user_metrics)
        
        # Calculate average for each metric
        avg_metrics = {}
        if all_metrics:
            for key in all_metrics[0].keys():
                avg_metrics[key] = np.mean([m[key] for m in all_metrics])
        
        return avg_metrics
    
    def evaluate_model(self, model, user_ids: np.ndarray, test_data: Dict[int, np.ndarray],
                       num_items: int, device: str = 'cpu') -> Dict[str, float]:
        """
        Evaluate a PyTorch recommendation model
        
        Args:
            model: The trained recommendation model
            user_ids: Array of user IDs to evaluate
            test_data: Dictionary mapping user_id -> array of relevant item IDs
            num_items: Total number of items
            device: Device to run evaluation on ('cpu' or 'cuda')
        
        Returns:
            Dictionary of average metric scores
        """
        model.eval()
        recommended_list = []
        relevant_list = []
        
        with torch.no_grad():
            # Get final embeddings
            final_users, final_items = model()
            
            for user_id in user_ids:
                if user_id not in test_data or len(test_data[user_id]) == 0:
                    continue
                
                # Get user embedding
                user_emb = final_users[user_id]
                
                # Calculate scores for all items
                scores = torch.matmul(final_items, user_emb).cpu().numpy()
                
                # Get top-K recommendations (sorted by score descending)
                recommended_items = np.argsort(-scores)
                
                # Get ground truth relevant items
                relevant_items = test_data[user_id]
                
                recommended_list.append(recommended_items)
                relevant_list.append(relevant_items)
        
        return self.evaluate_batch(recommended_list, relevant_list)


def train_test_split_by_user(df, test_ratio=0.2, min_items_per_user=5):
    """
    Split interaction data into train and test sets by user
    Each user will have test_ratio of their interactions in test set
    
    Args:
        df: DataFrame with columns ['user_id', 'item_id']
        test_ratio: Ratio of interactions to put in test set
        min_items_per_user: Minimum number of items a user must have to be included
    
    Returns:
        train_df, test_df, test_dict (user_id -> array of test item IDs)
    """
    train_rows = []
    test_rows = []
    test_dict = {}
    
    for user_id in df['user_id'].unique():
        user_items = df[df['user_id'] == user_id]['item_id'].values
        
        # Skip users with too few interactions
        if len(user_items) < min_items_per_user:
            continue
        
        # Shuffle and split
        np.random.shuffle(user_items)
        split_idx = int(len(user_items) * (1 - test_ratio))
        
        if split_idx == 0 or split_idx == len(user_items):
            # Edge case: put all in train
            train_items = user_items
            test_items = np.array([])
        else:
            train_items = user_items[:split_idx]
            test_items = user_items[split_idx:]
        
        # Add to train
        for item_id in train_items:
            train_rows.append({'user_id': user_id, 'item_id': item_id})
        
        # Add to test
        for item_id in test_items:
            test_rows.append({'user_id': user_id, 'item_id': item_id})
        
        if len(test_items) > 0:
            test_dict[user_id] = test_items
    
    import pandas as pd
    train_df = pd.DataFrame(train_rows)
    test_df = pd.DataFrame(test_rows) if test_rows else pd.DataFrame(columns=['user_id', 'item_id'])
    
    return train_df, test_df, test_dict
