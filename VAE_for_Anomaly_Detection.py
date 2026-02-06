# ================================
# VAE FOR ANOMALY DETECTION
# COMPLETE SINGLE-CELL PROJECT
# ================================

# --------- Imports ----------
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score
from scipy.spatial.distance import mahalanobis
import matplotlib.pyplot as plt

# --------- Seed ----------
np.random.seed(42)
torch.manual_seed(42)

# --------- Dataset Generation ----------
N_NORMAL = 10000
N_ANOMALY = 200
INPUT_DIM = 20

normal_1 = np.random.normal(0, 1, (N_NORMAL//2, INPUT_DIM))
normal_2 = np.random.normal(4, 1.5, (N_NORMAL//2, INPUT_DIM))
normal_data = np.vstack([normal_1, normal_2])

anomaly_data = np.random.uniform(-10, 10, (N_ANOMALY, INPUT_DIM))

X = np.vstack([normal_data, anomaly_data])
y = np.hstack([np.zeros(len(normal_data)), np.ones(len(anomaly_data))])

idx = np.random.permutation(len(X))
X, y = X[idx], y[idx]

print("Dataset shape:", X.shape)
print("Anomaly ratio:", y.mean())

# --------- Train / Validation Split ----------
split = int(0.8 * len(X))
X_train, X_val = X[:split], X[split:]
y_val = y[split:]

X_train = torch.tensor(X_train, dtype=torch.float32)
X_val = torch.tensor(X_val, dtype=torch.float32)
y_val = torch.tensor(y_val, dtype=torch.int)

# --------- VAE Model ----------
class VAE(nn.Module):
    def __init__(self, input_dim, latent_dim):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU()
        )

        self.mu = nn.Linear(32, latent_dim)
        self.logvar = nn.Linear(32, latent_dim)

        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim)
        )

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        h = self.encoder(x)
        mu, logvar = self.mu(h), self.logvar(h)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar

# --------- Loss Function (β-VAE) ----------
def vae_loss(recon_x, x, mu, logvar, beta):
    recon_loss = nn.MSELoss()(recon_x, x)
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    return recon_loss + beta * kl

# --------- Training Function ----------
def train_vae(model, data, epochs, beta):
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(TensorDataset(data), batch_size=128, shuffle=True)

    for epoch in range(epochs):
        total_loss = 0
        for batch in loader:
            x = batch[0]
            optimizer.zero_grad()
            recon, mu, logvar = model(x)
            loss = vae_loss(recon, x, mu, logvar, beta)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if epoch % 10 == 0:
            print(f"Epoch {epoch}, Loss: {total_loss/len(loader):.4f}")

# --------- Hyperparameter Search ----------
results = []

for latent_dim in [2, 5, 10]:
    for beta in [0.5, 1.0, 2.0]:
        print(f"\nTraining: Latent={latent_dim}, Beta={beta}")
        model = VAE(INPUT_DIM, latent_dim)
        train_vae(model, X_train, epochs=40, beta=beta)

        model.eval()
        with torch.no_grad():
            recon, mu, logvar = model(X_val)
            recon_error = ((X_val - recon) ** 2).mean(dim=1).numpy()

        auc = roc_auc_score(y_val.numpy(), recon_error)
        results.append((latent_dim, beta, auc))
        print(f"AUC: {auc:.4f}")

# --------- Best Model ----------
best_latent, best_beta, best_auc = max(results, key=lambda x: x[2])
print("\nBEST MODEL")
print("Latent Dimension:", best_latent)
print("Beta:", best_beta)
print("AUC:", best_auc)

# --------- Train Best Model ----------
best_model = VAE(INPUT_DIM, best_latent)
train_vae(best_model, X_train, epochs=80, beta=best_beta)

# --------- Anomaly Score 1: Reconstruction Error ----------
best_model.eval()
with torch.no_grad():
    recon, mu, logvar = best_model(X_val)
    recon_error = ((X_val - recon) ** 2).mean(dim=1).numpy()

auc_recon = roc_auc_score(y_val.numpy(), recon_error)
print("Final AUC (Reconstruction Error):", auc_recon)

# --------- Anomaly Score 2: Latent Space Distance ----------
mu_np = mu.numpy()
mean_mu = mu_np.mean(axis=0)
cov = np.cov(mu_np, rowvar=False)
inv_cov = np.linalg.inv(cov)

latent_scores = np.array([
    mahalanobis(z, mean_mu, inv_cov) for z in mu_np
])

auc_latent = roc_auc_score(y_val.numpy(), latent_scores)
print("Final AUC (Latent Distance):", auc_latent)

# --------- Plot ----------
plt.hist(recon_error[y_val==0], bins=50, alpha=0.6, label="Normal")
plt.hist(recon_error[y_val==1], bins=50, alpha=0.6, label="Anomaly")
plt.legend()
plt.title("Reconstruction Error Distribution")
plt.show()
