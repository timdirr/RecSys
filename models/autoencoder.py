import os
import argparse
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
            nn.Linear(feature_dim, (hidden_dim + feature_dim)//2),
            nn.ReLU(),
            nn.Linear((hidden_dim + feature_dim)//2, hidden_dim),  # Embeddings (latent space)
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, (hidden_dim + feature_dim)//2),
            nn.ReLU(),
            nn.Linear((hidden_dim + feature_dim)//2, feature_dim),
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


def train_autoencoder(model, data_path, num_epochs=10, lr=1e-3, device='cuda', patience=40, batch_size=32, criterion=nn.MSELoss()):
    print(device)
    model.to(device)
    train_dataloader, val_dataloader = get_dataloaders(data_path, batch_size=batch_size, device=device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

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
    dropout_rates = [0.0, 0.1, 0.2]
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


def enhance_embeddings(data_path, output_path, hidden_dim=512):
    """
    Load existing embeddings, train an autoencoder, and then use the encoder
    to create new, enhanced embeddings.
    """
    print(f"Loading embeddings from {data_path}...")
    try:
        data = np.load(data_path)
    except FileNotFoundError:
        print(f"Error: The file {data_path} was not found.")
        return

    feature_dim = data.shape[1]
    print(f"Embeddings loaded. Feature dimension is {feature_dim}.")

    # Define model and training parameters
    model = EmbeddingsAutoencoder(feature_dim=feature_dim, dropout_rate=0.0, hidden_dim=hidden_dim)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    print("Starting training to enhance embeddings...")
    _, best_model_state = train_autoencoder(
        model,
        data_path,
        num_epochs=1000,
        lr=1e-4,
        device=device,
        batch_size=512
    )

    if best_model_state:
        print("Training complete. Generating enhanced embeddings...")
        model.load_state_dict(best_model_state)
        model.to(device)
        model.eval()

        data_tensor = torch.from_numpy(data.astype(np.float32))
        dataloader = torch.utils.data.DataLoader(data_tensor.to(device), batch_size=512, shuffle=False)

        enhanced_embeddings_list = []
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Generating new embeddings"):
                _, z = model(batch)
                enhanced_embeddings_list.append(z.cpu().numpy())

        enhanced_embeddings = np.vstack(enhanced_embeddings_list)

        output_dir = os.path.dirname(output_path)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)

        np.save(output_path, enhanced_embeddings.astype(np.float16))
        print(f"Enhanced embeddings of shape {enhanced_embeddings.shape} saved to {output_path}")
    else:
        print("Could not generate enhanced embeddings because training did not return a model state.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train an autoencoder for embeddings or perform grid search.")
    parser.add_argument("--embeddings-dir", type=str, default="embeddings", help="Directory for embeddings.")
    parser.add_argument("--output-dir", type=str, default="embeddings_autoencoder_output", help="Directory for output of new embeddings.")
    parser.add_argument('--grid-search', action='store_true', help='Perform hyperparameter grid search.')
    parser.add_argument('--hidden-dim', type=int, default=512, help='Hidden dimension for the autoencoder. Used if not performing grid search.')
    args = parser.parse_args()

    data_path = os.path.join(args.embeddings_dir, "embeddings.npy")
    if args.grid_search:
        perform_grid_search(feature_dim=428, data_path=data_path,
                            base_num_epochs=1000, device='cuda' if torch.cuda.is_available() else 'cpu', batch_size=512)
    else:
        output_path = os.path.join(args.output_dir, "embeddings.npy")
        enhance_embeddings(data_path=data_path, output_path=output_path, hidden_dim=args.hidden_dim)
