"""Module 6: SHAP Explainability"""

import shap
import torch
import numpy as np
import pandas as pd


def compute_shap_values(model, data, gene_names: list, top_n: int = 10) -> pd.DataFrame:
    model.eval()

    feature_names = [f'embedding_{i}' for i in range(16)]

    # Get scores for ALL genes using full graph
    with torch.no_grad():
        all_scores = torch.sigmoid(model(data.x, data.edge_index)).squeeze().numpy()

    X = data.x.numpy()

    # Wrapper — always uses full graph
    def model_predict(x_numpy):
        results = []
        for i in range(len(x_numpy)):
            x_tensor = data.x.clone()
            x_tensor[i] = torch.tensor(x_numpy[i], dtype=torch.float)
            with torch.no_grad():
                out = torch.sigmoid(model(x_tensor, data.edge_index))
            results.append(out[i].item())
        return np.array(results).reshape(-1, 1)

    # Top 10 genes only
    top_indices = np.argsort(all_scores)[::-1][:top_n]
    top_genes = [gene_names[i] for i in top_indices]
    top_X = X[top_indices]

    background = np.mean(X, axis=0, keepdims=True)

    print(f"Computing SHAP for top {top_n} genes...")
    explainer = shap.KernelExplainer(model_predict, background)
    shap_values = explainer.shap_values(top_X, nsamples=50)

    if isinstance(shap_values, list):
        shap_values = shap_values[0]
    shap_values = np.array(shap_values).squeeze()

    # Handle edge case if only 1 gene
    if shap_values.ndim == 1:
        shap_values = shap_values.reshape(1, -1)

    df = pd.DataFrame(shap_values, index=top_genes, columns=feature_names)
    df.to_csv("data/processed/shap_values.csv")
    print(f"✅ SHAP values saved: {df.shape}")
    print(f"Top 10 genes: {top_genes}")
    return df