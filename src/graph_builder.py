"""Module 4: Gene Interaction Network
Construct graph from STRING DB edge list.
"""

import pandas as pd
import numpy as np
import networkx as nx
import os

def load_string_network(links_path: str, info_path: str, min_score: int = 700) -> pd.DataFrame:
    """
    Load STRING DB and map protein IDs to gene names.
    min_score=700 means high-confidence interactions only (scale 0-1000).
    """
    print("Loading STRING protein info...")
    info = pd.read_csv(info_path, sep="\t", compression="gzip")
    id_to_gene = dict(zip(info["#string_protein_id"], info["preferred_name"]))

    print("Loading STRING links...")
    links = pd.read_csv(links_path, sep=" ", compression="gzip")

    # Filter low-confidence edges
    links = links[links["combined_score"] >= min_score]

    # Map IDs to gene names
    links["gene_a"] = links["protein1"].map(id_to_gene)
    links["gene_b"] = links["protein2"].map(id_to_gene)

    # Drop unmapped rows
    links = links.dropna(subset=["gene_a", "gene_b"])
    links["weight"] = links["combined_score"] / 1000.0  # normalize to 0-1

    print(f"Edges after filtering: {len(links)}")
    return links[["gene_a", "gene_b", "weight"]]


def build_gene_graph(edges: pd.DataFrame) -> nx.Graph:
    """
    Build a NetworkX graph from the edge list.
    Nodes = genes, Edges = interactions with weights.
    """
    G = nx.from_pandas_edgelist(
        edges,
        source="gene_a",
        target="gene_b",
        edge_attr="weight"
    )
    print(f"Graph built: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    return G


def filter_to_expressed_genes(G: nx.Graph, gene_list: list) -> nx.Graph:
    """
    Keep only genes that appear in your methylation feature matrix.
    No point ranking genes you have no epigenetic data for.
    """
    expressed = set(gene_list)
    nodes_to_keep = [n for n in G.nodes() if n in expressed]
    subgraph = G.subgraph(nodes_to_keep).copy()
    print(f"Filtered graph: {subgraph.number_of_nodes()} nodes, {subgraph.number_of_edges()} edges")
    return subgraph


def save_graph(G: nx.Graph, output_path: str):
    """Save edge list for reproducibility."""
    edges = nx.to_pandas_edgelist(G)
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    edges.to_csv(output_path, index=False)
    print(f"Graph saved to {output_path}")