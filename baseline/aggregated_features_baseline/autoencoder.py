import os
import numpy as np
import torch
from tqdm import tqdm
import torch.nn as nn
import torch.nn.functional as F


class EmbeddingsAutoencoder(nn.Module):
    def __init__(self, feature_dim=428, dropout_rate=0.2, hidden_dim=512):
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


def get_dataloaders(data_path, batch_size=32, device='cuda'):
    """
    Create a DataLoader for the given data.
    Assumes data is a PyTorch tensor.
    """
    # load the data, it is saved as a .npy file
    data = np.load(data_path).astype(np.float32)
    np.random.seed(42)  # For reproducibility
    np.random.shuffle(data)

    data_tensor = torch.from_numpy(data)
    # create train and val dataloaders
    train_split = int(0.8 * len(data_tensor))
    # shuffle the data
    train_data = data_tensor[:train_split]
    val_data = data_tensor[train_split:]
    train_loader = torch.utils.data.DataLoader(train_data.to(device=device), batch_size=batch_size, shuffle=True)
    val_loader = torch.utils.data.DataLoader(val_data.to(device=device), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def save_model(state_dict, path):
    """
    Save the trained model to the specified path.
    """
    torch.save(state_dict, path)
    print(f"Model saved to {path}")


def train_autoencoder(model, data_path, num_epochs=10, lr=1e-3, device='cuda', patience=20, batch_size=32):
    print(device)
    model.to(device)
    train_dataloader, val_dataloader = get_dataloaders(data_path, batch_size=batch_size, device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    best_loss = float('inf')
    patience_counter = 0
    best_model_state = None  # Based on training loss

    print(f"Starting training for model with lr={lr}, hidden_dim={model.encoder[3].out_features}, dropout={model.encoder[0].p}...")
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0

        progress_bar = tqdm(train_dataloader, desc=f"Epoch {epoch+1}/{num_epochs}", leave=False)
        for batch in progress_bar:
            # batch = batch.to(device)
            recon, _ = model(batch)

            loss = criterion(recon, batch)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_dataloader)
        print(f"Epoch {epoch+1}/{num_epochs} - Avg Loss: {avg_loss:.6f}")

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

        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            patience_counter = 0
            best_model_state = model.state_dict()
        else:
            patience_counter += 1
            print(f"No improvement in validation loss. Patience counter: {patience_counter}/{patience}")
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break

    print("Training complete.")
    return best_loss, best_model_state


def perform_grid_search(feature_dim, data_path, base_num_epochs, device, batch_size=32):
    dropout_rates = [0.15]
    learning_rates = [1e-4]
    hidden_dims = [256, 512, 1024]

    overall_best_val_loss = float('inf')
    best_hyperparameters = {}
    overall_best_model_state_from_grid = None

    print("Starting hyperparameter grid search...")

    for hd in hidden_dims:
        for dr in dropout_rates:
            for lr_val in learning_rates:
                print(f"\n--- Grid Search Training with: Dropout={dr}, LR={lr_val}, HiddenDim={hd} ---")
                model = EmbeddingsAutoencoder(feature_dim=feature_dim, dropout_rate=dr, hidden_dim=hd)

                current_val_loss, model_state_from_train = train_autoencoder(
                    model,
                    data_path,
                    num_epochs=base_num_epochs,
                    lr=lr_val,
                    device=device,
                    batch_size=batch_size
                )

                print(f"Finished grid search training for Dropout={dr}, LR={lr_val}, HiddenDim={hd}. Reported Validation Loss: {current_val_loss:.6f}")

                if model_state_from_train is not None and current_val_loss < overall_best_val_loss:
                    overall_best_val_loss = current_val_loss
                    overall_best_model_state_from_grid = model_state_from_train
                    best_hyperparameters = {'dropout_rate': dr, 'lr': lr_val, 'hidden_dim': hd}
                    print(f"!!! New overall best validation loss for grid search: {overall_best_val_loss:.6f} with {best_hyperparameters} !!!")
                    save_model(overall_best_model_state_from_grid, "best_autoencoder.pth")
                elif model_state_from_train is None:
                    print(f"No model state returned from train_autoencoder for Dropout={dr}, LR={lr_val}, HiddenDim={hd}.")

    print("\n--- Hyperparameter Grid Search Complete ---")
    if overall_best_model_state_from_grid is not None:
        print(f"Best performing model hyperparameters (based on validation loss): {best_hyperparameters}")
        print(f"Corresponding best validation loss: {overall_best_val_loss:.6f}")
    else:
        print("No best model found from grid search. Check individual train_autoencoder runs.")


if __name__ == "__main__":

    use_grid_search = True
    if use_grid_search:
        perform_grid_search(feature_dim=428, data_path=os.path.join("embeddings", "embeddings.npy"),
                            base_num_epochs=1000, device='cuda' if torch.cuda.is_available() else 'cpu', batch_size=512)
    else:
        model = EmbeddingsAutoencoder(feature_dim=428, dropout_rate=0.0, hidden_dim=512)
        # Assuming 'data.npy' is the path to your training data
        data_path = "data.npy"
        best_loss, best_model = train_autoencoder(model, os.path.join("embeddings", "embeddings.npy"), num_epochs=1000, lr=1e-3,
                                                  device='cuda' if torch.cuda.is_available() else 'cpu', batch_size=2048)
        save_model(best_model, "best_autoencoder.pth")
