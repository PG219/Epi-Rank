from sklearn.metrics import roc_auc_score
import numpy as np

def precision_at_k(ranked_genes: list, known_ad_genes: set, k: int = 20) -> float:
    """
    What fraction of top-K ranked genes are known AD genes?
    """
    top_k = ranked_genes[:k]
    hits = [g for g in top_k if g in known_ad_genes]
    return len(hits) / k


def compute_auc(ranked_genes: list, scores: list, known_ad_genes: set) -> float:
    """
    AUC measures overall ranking quality across all genes.
    1.0 = perfect, 0.5 = random
    """
    labels = [1 if g in known_ad_genes else 0 for g in ranked_genes]
    
    if sum(labels) == 0:
        print("Warning: no known AD genes found in ranked list")
        return 0.0
    
    return roc_auc_score(labels, scores)