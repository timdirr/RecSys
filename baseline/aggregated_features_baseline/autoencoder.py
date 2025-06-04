import os
import numpy as np
import torch
from tqdm import tqdm
import torch.nn as nn
import torch.nn.functional as F


class EmbeddingsAutoencoder(nn.Module):
    def __init__(self, feature_dim, dropout_rate=0.2, hidden_dim=512):
        super(EmbeddingsAutoencoder, self).__init__()
        self.encoder = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(feature_dim, hidden_dim//2),
            nn.ReLU(),
            nn.Linear(hidden_dim//2, hidden_dim),  # Embeddings (latent space)
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim//2),
            nn.ReLU(),
            nn.Linear(hidden_dim//2, feature_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat, z


def get_dataloaders(data_path, batch_size=32):
    """
    Create a DataLoader for the given data.
    Assumes data is a PyTorch tensor.
    """
    # load the data, it is saved as a .npy file
    data = np.load(data_path).astype(np.float32)
    data_tensor = torch.from_numpy(data)
    # create train and val dataloaders
    train_split = int(0.8 * len(data_tensor))
    train_data = data_tensor[:train_split]
    val_data = data_tensor[train_split:]
    train_loader = torch.utils.data.DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_data, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def save_model(state_dict, path):
    """
    Save the trained model to the specified path.
    """
    torch.save(state_dict, path)
    print(f"Model saved to {path}")


def train_autoencoder(model, data_path, num_epochs=10, lr=1e-3, device='cuda'):
    model.to(device)
    train_dataloader, val_dataloader = get_dataloaders(data_path, batch_size=32)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    best_loss = float('inf')
    patience_counter = 0
    patience = 3  # Early stopping patience
    best_model_state = None
    print("Starting training...")
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0

        progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{num_epochs}", leave=False)
        for batch in progress_bar:
            batch = batch.to(device)
            recon, _ = model(batch)

            loss = criterion(recon, batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_dataloader)
        print(f"Epoch {epoch+1}/{num_epochs} - Avg Loss: {avg_loss:.6f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            patience_counter = 0
            best_model_state = model.state_dict()
        else:
            patience_counter += 1
            if patience_counter > patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

        # Validation step
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_dataloader:
                batch = batch.to(device)
                recon, _ = model(batch)
                loss = criterion(recon, batch)
                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_dataloader)
        print(f"Validation Loss: {avg_val_loss:.6f}")

    if best_model_state is not None:
        save_model(best_model_state, "best_autoencoder.pth")

    print("Training complete.")


if __name__ == "__main__":
    model = EmbeddingsAutoencoder(feature_dim=428, dropout_rate=0.0, hidden_dim=512)

    # Assuming 'data.npy' is the path to your training data
    data_path = "data.npy"
    train_autoencoder(model, os.path.join("embeddings", "embeddings.npy"), num_epochs=1000, lr=1e-3, device='cuda' if torch.cuda.is_available() else 'cpu')
