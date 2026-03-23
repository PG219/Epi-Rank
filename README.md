# Epirank

A gene ranking pipeline with autoencoder and GAT models.\n
## Project Structure

```
epirank/
│
├── data/
│   ├── raw/                  ← downloaded files go here (beta, pvals)
│   ├── processed/            ← cleaned matrices you generate
│   └── external/             ← STRING DB, AlzGene lists
│
├── src/
│   ├── data_loader.py        ← Module 1: loading & preprocessing
│   ├── feature_builder.py    ← Module 2: per-gene feature vectors
│   ├── autoencoder.py        ← Module 3: regulatory signature encoder
│   ├── graph_builder.py      ← Module 4: gene interaction network
│   ├── gat_model.py          ← Module 5: GAT ranking model
│   └── explainer.py          ← Module 6: SHAP explanations
│
├── notebooks/
│   └── exploration.ipynb     ← where you test things interactively
│
├── api/
│   └── main.py               ← FastAPI backend
│
├── frontend/                 ← React app (built last)
│
├── outputs/
│   └── rankings/             ← final gene rankings saved here
│
├── requirements.txt
└── README.md
```

## Getting Started

Install dependencies and run `api/main.py` with uvicorn for the backend. Use the
notebook for experimentation. Frontend to be added later.
