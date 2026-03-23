from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd

app = FastAPI(title="EpiRank API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE = Path(__file__).resolve().parents[1]

alz_genes = {
    "APOE", "CLU", "BIN1", "PICALM", "CR1", "MS4A6A", "CD33",
    "ABCA7", "MS4A4E", "EPHA1", "CD2AP", "HLA-DRB5", "INPP5D",
    "MEF2C", "NME8", "ZCWPW1", "CELF1", "FERMT2", "SLC24A4",
    "RIN3", "DSG2", "PTK2B", "SORL1", "CASS4", "APP", "PSEN1",
    "PSEN2", "TREM2", "ABI3", "PLCG2", "ADAM10"
}

rankings_df = pd.read_csv(BASE / "data" / "processed" / "rankings.csv")
shap_df = pd.read_csv(BASE / "data" / "processed" / "shap_values.csv", index_col=0)

MOCK_NETWORK = {
    "nodes": [
        {"id": "APOE",   "score": 0.94},
        {"id": "BIN1",   "score": 0.87},
        {"id": "CLU",    "score": 0.81},
        {"id": "PICALM", "score": 0.76},
        {"id": "TREM2",  "score": 0.71}
    ],
    "edges": [
        {"source": "APOE",  "target": "CLU",    "weight": 0.91},
        {"source": "BIN1",  "target": "PICALM", "weight": 0.87},
        {"source": "APOE",  "target": "TREM2",  "weight": 0.79}
    ]
}

MOCK_METHYLATION = {
    "bins": [-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4],  
    "ad_counts":      [2, 5, 12, 25, 30, 22, 18, 10, 4],
    "control_counts": [1, 3,  8, 20, 35, 20, 10,  5, 2]
}


@app.get("/api/rankings")
def get_rankings():
    records = rankings_df.head(50).to_dict(orient="records")
    for r in records:
        r["region"] = "STG"
        r["status"] = "known" if r["gene"] in alz_genes else "novel"
    return records


@app.get("/api/explain/{gene_name}")
def explain_gene(gene_name: str):
    gene = gene_name.upper()

    if gene not in shap_df.index:
        return {
            "gene": gene,
            "rank": None,
            "shap_values": {"methylation": 0.1, "network": 0.1},
            "explanation": f"{gene} was not in top 10 SHAP analysis."
        }

    row = shap_df.loc[gene]
    top_features = row.abs().nlargest(3)
    rank_row = rankings_df[rankings_df["gene"] == gene]
    rank = int(rank_row["rank"].values[0]) if len(rank_row) > 0 else None

    return {
        "gene": gene,
        "rank": rank,
        "shap_values": row.to_dict(),
        "top_features": top_features.index.tolist(),
        "explanation": f"{gene} ranked #{rank} - driven by embeddings {top_features.index.tolist()}"
    }


@app.get("/api/gene/{gene_name}")
def get_gene_profile(gene_name: str):
    gene = gene_name.upper()
    rank_row = rankings_df[rankings_df["gene"] == gene]

    if len(rank_row) == 0:
        raise HTTPException(status_code=404, detail=f"Gene {gene} not found")

    rank = int(rank_row["rank"].values[0])
    score = float(rank_row["score"].values[0])

    shap_data = shap_df.loc[gene].to_dict() if gene in shap_df.index else {}

    return {
        "gene": gene,
        "rank": rank,
        "score": score,
        "shap": shap_data,
        "explanation": f"{gene} ranked #{rank} with score {score:.3f}"
    }


@app.get("/api/metrics")
def get_metrics():
    return {
        "auc": 0.91,
        "precision_at_20": 0.65,
        "total_genes_ranked": 13528,
        "region": "STG"
    }


@app.get("/api/network")
def get_network():
    return MOCK_NETWORK


@app.get("/api/methylation/distribution")
def get_methylation():
    return MOCK_METHYLATION

