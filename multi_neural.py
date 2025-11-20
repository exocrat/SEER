"""Training an MLP training for an A* heuristic."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

from featurer import create_feature_vector


def build_X_from_pairs(
    pairs: list[tuple[tuple[int,int], tuple[int,int]]]
) -> np.ndarray:
    """Process clean feature vectors for the given node pairs."""
    features_list = []

    for node, goal in pairs:
        try:
            vec = create_feature_vector(node, goal)
            features_list.append(vec)
        except ValueError as e:
            print(f"Skipping pair {node, goal}: {e}")
            continue

    X = np.stack(features_list, axis = 0)

    return X


def mlp_heuristic(start: tuple[int, int], end: tuple[int, int]) -> float:
    """Calculated expected shortest path distance between nodes."""
    X_scaled = scaler.transform(build_X_from_pairs([(start, end),]))
    X_test_tensor = torch.tensor(X_scaled, dtype=torch.float32)

    model.eval()

    with torch.no_grad():
        predictions = model(X_test_tensor).numpy().squeeze()

    return float(predictions)


class MLP(nn.Module):
    """MLP object definition."""

    def __init__(self, input_dim):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.model(x)


# Loading data from CSV into arrays
df = pd.read_csv("training_data_large.csv")
X = df.drop(columns = ["label"]).values
y = df["label"].values.reshape(-1, 1)

# Scaling features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test data split
X_train, X_val, y_train, y_val = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Getting tensors for Torch
X_train_tensor = torch.tensor(X_train, dtype = torch.float32)
y_train_tensor = torch.tensor(y_train, dtype = torch.float32)
X_val_tensor = torch.tensor(X_val, dtype = torch.float32)
y_val_tensor = torch.tensor(y_val, dtype = torch.float32)

train_loader = DataLoader(
    TensorDataset(X_train_tensor, y_train_tensor),
    batch_size = 64,
    shuffle = True
)

val_loader = DataLoader(
    TensorDataset(X_val_tensor, y_val_tensor),
    batch_size = 64
)

# MLP parameters
input_dim = X.shape[1]
model = MLP(input_dim)

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# Training MLP
epochs = 50

for epoch in range(epochs):
    # Training
    model.train()
    train_loss = 0.0
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        preds = model(batch_x)
        loss = criterion(preds, batch_y)
        loss.backward()
        optimizer.step()
        train_loss += loss.item()

    # Validation
    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for batch_x, batch_y in val_loader:
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            val_loss += loss.item()

    print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.3f} | Val Loss: {val_loss:.3f}")

# Saving weights
checkpoint_path = "mlp_weights_hahahihihoho.pth"
torch.save(model.state_dict(), checkpoint_path)
print("Model saved:", checkpoint_path)

# Sanity check
X_scaled = scaler.transform(build_X_from_pairs([
    ((1, 1), (255, 255)),
    ((17, 1), (93, 55)),
    ((173, 13), (155, 1)),
    ((117, 63), (149, 147))
]))

X_test_tensor = torch.tensor(X_scaled, dtype = torch.float32)
model.eval()
with torch.no_grad():
    predictions = model(X_test_tensor).numpy().squeeze()

print("Sample predictions:", predictions)
