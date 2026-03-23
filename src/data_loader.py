"""Module 1: loading & preprocessing data

Functions here will handle reading raw files, cleaning,
normalizing, and outputting matrices for downstream use.
"""

import pandas as pd
import numpy as np
import pandas as pd
import numpy as np

def load_beta_matrix(filepath: str) -> pd.DataFrame:
    print("Loading beta matrix...")
    df = pd.read_csv(filepath, sep="\t", compression="gzip", index_col=0)
    print(f"Loaded: {df.shape[0]} probes × {df.shape[1]} samples")
    return df


def filter_stg_samples(df: pd.DataFrame, labels: dict) -> pd.DataFrame:
    stg_cols = [col for col in df.columns if col.endswith("F")]
    print(f"STG samples: {len(stg_cols)}")
    return df[stg_cols]


def get_labels(stg_cols: list, labels: dict) -> pd.Series:
    return pd.Series({col: labels[col] for col in stg_cols})


def remove_snp_probes(df: pd.DataFrame) -> pd.DataFrame:
    before = df.shape[0]
    df = df[~df.index.str.startswith("rs")]
    print(f"SNP probes removed: {before - df.shape[0]}")
    return df


def remove_sex_probes(df: pd.DataFrame, annot: pd.DataFrame) -> pd.DataFrame:
    sex_probes = annot[annot["CHR"].isin(["X", "Y"])]["Name"]
    before = df.shape[0]
    df = df[~df.index.isin(sex_probes)]
    print(f"Sex chromosome probes removed: {before - df.shape[0]}")
    return df


def filter_promoter_probes(df: pd.DataFrame, annot: pd.DataFrame) -> pd.DataFrame:
    promoter_groups = ["TSS200", "TSS1500", "5'UTR", "1stExon"]
    promoter_probes = annot[
        annot["UCSC_RefGene_Group"].str.contains(
            "|".join(promoter_groups), na=False
        )
    ]["Name"]
    before = df.shape[0]
    df = df[df.index.isin(promoter_probes)]
    print(f"Kept {df.shape[0]} promoter probes (removed {before - df.shape[0]})")
    return df


def handle_missing(df: pd.DataFrame, threshold: float = 0.2) -> pd.DataFrame:
    probe_missing = df.isnull().sum(axis=1)
    df = df[probe_missing <= threshold * df.shape[1]]
    df = df.fillna(df.mean())
    print(f"After missing filter: {df.shape[0]} probes, 0 missing values")
    return df


def run_pipeline(beta_path: str, annot_path: str, labels: dict) -> tuple:
    df    = load_beta_matrix(beta_path)
    stg   = filter_stg_samples(df, labels)
    stg   = remove_snp_probes(stg)
    annot = pd.read_csv(annot_path, skiprows=7, low_memory=False)
    annot = annot[["Name", "CHR", "UCSC_RefGene_Name", "UCSC_RefGene_Group"]]
    stg   = remove_sex_probes(stg, annot)
    stg   = filter_promoter_probes(stg, annot)
    stg   = handle_missing(stg)
    label_series = get_labels(stg.columns.tolist(), labels)
    return stg, annot, label_series

def load_raw_data(path: str) -> pd.DataFrame:
    """Load raw dataset from given path."""
    # TODO: implement loading logic
    raise NotImplementedError
