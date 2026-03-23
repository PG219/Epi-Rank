import pandas as pd
import numpy as np

def build_probe_gene_map(annot: pd.DataFrame) -> pd.DataFrame:
    """
    Explodes multi-gene probes into one row per gene.
    """
    annot_small = annot[["Name", "UCSC_RefGene_Name",
                          "UCSC_RefGene_Group"]].copy()

    # Drop probes with no gene assigned
    annot_small = annot_small.dropna(subset=["UCSC_RefGene_Name"])
    annot_small = annot_small[annot_small["UCSC_RefGene_Name"] != ""]

    # Split semicolons into separate rows
    annot_small["gene"] = annot_small["UCSC_RefGene_Name"].str.split(";")
    annot_exploded = annot_small.explode("gene")

    # Clean up
    annot_exploded["gene"] = annot_exploded["gene"].str.strip()
    annot_exploded = annot_exploded[annot_exploded["gene"] != ""]
    annot_exploded = annot_exploded.drop_duplicates(subset=["Name", "gene"])

    print(f"Total probe-gene mappings: {len(annot_exploded)}")
    print(f"Unique genes:  {annot_exploded['gene'].nunique()}")
    print(f"Unique probes: {annot_exploded['Name'].nunique()}")

    return annot_exploded


def build_gene_features(stg_filtered: pd.DataFrame,
                        probe_gene_map: pd.DataFrame,
                        ad_samples: list,
                        ctrl_samples: list) -> pd.DataFrame:
    """
    Vectorized version — no for loop, uses pandas groupby.
    Runs in seconds instead of minutes.
    """
    # Keep only probes present in our clean STG matrix
    valid = probe_gene_map[
        probe_gene_map["Name"].isin(stg_filtered.index)
    ][["Name", "gene"]].drop_duplicates()

    print(f"Valid probe-gene pairs: {len(valid)}")

    # Attach beta values to each probe-gene pair
    # stg_filtered has probes as index
    betas = stg_filtered.copy()
    betas.index.name = "Name"
    betas = betas.reset_index()

    # Merge probe-gene map with beta values
    merged = valid.merge(betas, on="Name")
    print(f"Merged shape: {merged.shape}")

    # Compute AD and Control means per row
    merged["ad_mean"]   = merged[ad_samples].mean(axis=1)
    merged["ctrl_mean"] = merged[ctrl_samples].mean(axis=1)
    merged["all_mean"]  = merged[ad_samples + ctrl_samples].mean(axis=1)
    merged["all_std"]   = merged[ad_samples + ctrl_samples].std(axis=1)
    merged["all_max"]   = merged[ad_samples + ctrl_samples].max(axis=1)
    merged["all_min"]   = merged[ad_samples + ctrl_samples].min(axis=1)

    # Group by gene — aggregate across all probes per gene
    gene_features = merged.groupby("gene").agg(
        mean_beta   = ("all_mean",  "mean"),
        std_beta    = ("all_std",   "mean"),
        delta_beta  = ("ad_mean",   "mean"),
        max_beta    = ("all_max",   "max"),
        min_beta    = ("all_min",   "min"),
        n_probes    = ("Name",      "count"),
    ).reset_index()

    # Fix delta_beta — should be AD mean minus Control mean
    ctrl_mean_per_probe = merged.groupby("gene")["ctrl_mean"].mean()
    gene_features = gene_features.set_index("gene")
    gene_features["delta_beta"] = (
        gene_features["delta_beta"] - ctrl_mean_per_probe
    )

    gene_features = gene_features.round(4)
    print(f"Gene feature matrix: {gene_features.shape}")
    print(f"Missing values: {gene_features.isnull().sum().sum()}")

    return gene_features