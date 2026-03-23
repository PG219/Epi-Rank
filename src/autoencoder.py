import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader, TensorDataset

# ── Architecture ──────────────────────────────────────────
class GeneAutoencoder(nn.Module):
    def __init__(self, input_dim=6, embedding_dim=16):
        super(GeneAutoencoder, self).__init__()

        # Encoder — compress input down to embedding
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Linear(32, embedding_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(embedding_dim, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Linear(64, input_dim),
        )

    def forward(self, x):
        embedding = self.encoder(x)
        reconstruction = self.decoder(embedding)
        return reconstruction

    def encode(self, x):
        return self.encoder(x)


# ── Training Function ─────────────────────────────────────
def train_autoencoder(X_scaled, embedding_dim=16,
                      epochs=100, batch_size=256, lr=1e-3):

    # Convert to PyTorch tensor
    X_tensor = torch.FloatTensor(X_scaled)
    dataset  = TensorDataset(X_tensor)
    loader   = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    # Initialize model
    model     = GeneAutoencoder(input_dim=X_scaled.shape[1],
                                embedding_dim=embedding_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    print(f"Training autoencoder — {X_scaled.shape[0]} genes, "
          f"{epochs} epochs, embedding_dim={embedding_dim}")
    print(f"Model parameters: "
          f"{sum(p.numel() for p in model.parameters()):,}")
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for (batch,) in loader:
            optimizer.zero_grad()
            reconstruction = model(batch)
            loss = criterion(reconstruction, batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(loader)

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1:3d}/{epochs} — Loss: {avg_loss:.6f}")

    return model


# ── Embedding Extraction ──────────────────────────────────
def extract_embeddings(model, X_scaled):
    model.eval()
    with torch.no_grad():
        X_tensor   = torch.FloatTensor(X_scaled)
        embeddings = model.encode(X_tensor)
    return embeddings.numpy()

def save_model(model, path):
    torch.save(model.state_dict(), path)
    print(f"✅ Model saved to {path}")

def load_model(path, input_dim=6, embedding_dim=16):
    model = GeneAutoencoder(input_dim=input_dim, 
                            embedding_dim=embedding_dim)
    model.load_state_dict(torch.load(path))
    model.eval()
    print(f"✅ Model loaded from {path}")
    return model