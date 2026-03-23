"""Module 5: GAT Model"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.data import Data
import pandas as pd
import numpy as np
import networkx as nx


class GeneGAT(nn.Module):
    def __init__(self, in_channels, hidden_channels=64, heads=4, dropout=0.3):
        super(GeneGAT, self).__init__()
        self.gat1 = GATConv(in_channels, hidden_channels, heads=heads, dropout=dropout)
        self.gat2 = GATConv(hidden_channels * heads, 1, heads=1, concat=False, dropout=dropout)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.gat1(x, edge_index)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.gat2(x, edge_index)
        return x


def build_pyg_graph(G: nx.Graph, gene_embeddings: pd.DataFrame):
    graph_genes = list(G.nodes())
    embedding_genes = list(gene_embeddings.index)
    common_genes = sorted(list(set(graph_genes) & set(embedding_genes)))

    print(f"Genes in graph: {len(graph_genes)}")
    print(f"Genes with embeddings: {len(embedding_genes)}")
    print(f"Common genes (will be used): {len(common_genes)}")

    gene_to_idx = {gene: i for i, gene in enumerate(common_genes)}

    x = torch.tensor(
        gene_embeddings.loc[common_genes].values,
        dtype=torch.float
    )

    edge_list = []
    for gene_a, gene_b in G.edges():
        if gene_a in gene_to_idx and gene_b in gene_to_idx:
            i, j = gene_to_idx[gene_a], gene_to_idx[gene_b]
            edge_list.append([i, j])
            edge_list.append([j, i])

    edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()

    data = Data(x=x, edge_index=edge_index)
    data.gene_names = common_genes

    print(f"PyG graph: {data.num_nodes} nodes, {data.num_edges} edges")
    return data, gene_to_idx


def train_gat(data: Data, alz_genes: list, gene_to_idx: dict,
              epochs: int = 200, lr: float = 0.005):
    labels = torch.zeros(data.num_nodes, 1)
    positive_count = 0
    for gene in alz_genes:
        if gene in gene_to_idx:
            labels[gene_to_idx[gene]] = 1.0
            positive_count += 1

    print(f"Positive labels (known AD genes): {positive_count}")
    print(f"Negative labels: {data.num_nodes - positive_count}")

    pos_weight = torch.tensor([(data.num_nodes - positive_count) / positive_count])
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    model = GeneGAT(in_channels=data.num_node_features)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()

        if epoch % 20 == 0:
            print(f"Epoch {epoch:03d} | Loss: {loss.item():.4f}")

    print("Training complete!")
    return model


def get_rankings(model: GeneGAT, data: Data) -> pd.DataFrame:
    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index).squeeze()
        scores = torch.sigmoid(logits).numpy()  # ← apply here instead

    rankings = pd.DataFrame({
        "gene": data.gene_names,
        "score": scores
    }).sort_values("score", ascending=False).reset_index(drop=True)

    rankings["rank"] = rankings.index + 1
    return rankings