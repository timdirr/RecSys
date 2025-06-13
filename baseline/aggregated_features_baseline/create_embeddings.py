import argparse
import logging
import os
from typing import List, Tuple
from pathlib import Path
import pandas as pd
import numpy as np
import torch

from baseline.aggregated_features_baseline.autoencoder import EmbeddingsAutoencoder
from baseline.aggregated_features_baseline.constants import (
    EVENT_TYPE_TO_COLUMNS,
)
from data_utils.utils import (
    load_with_properties,
)
from data_utils.data_dir import DataDir
from baseline.aggregated_features_baseline.features_aggregator import (
    FeaturesAggregator,
    EnhancedFeaturesAggregator,
)

logging.basicConfig()
logger = logging.getLogger(__name__)
logger.setLevel(level=logging.INFO)


def load_relevant_clients_ids(input_dir: Path) -> np.ndarray:
    return np.load(input_dir / "relevant_clients.npy")


def save_embeddings(
    embeddings_dir: Path, embeddings: np.ndarray, client_ids: np.ndarray
):
    """
    Function creates embeddings directory and saves embeddings in competition entry format.

    Args:
    embeddings_dir (Path): The directory where to save embeddings and client_ids.
    embeddings (np.ndarray): 2-d array storing embeddings.
    client_ids (np.ndarray): 1-d array storing client_ids corresponding to vectors from embeddings array.
    """
    logger.info("Saving embeddings")
    embeddings_dir.mkdir(parents=True, exist_ok=True)
    np.save(embeddings_dir / "embeddings.npy", embeddings)
    np.save(embeddings_dir / "client_ids.npy", client_ids)


def create_embeddings(
    data_dir: DataDir,
    num_days: List[int],
    top_n: int,
    relevant_client_ids: np.ndarray,
    filter_relevant_clients: bool = True,
    use_autoencoder_latent: bool = False,
    use_autoencoder_full: bool = False,
    autencoder_hidden_dim: int = 1024,
    autoencoder_model_path: str = None,
    test_mode: bool = False,
    use_matrix_factorization: bool = False,
    embedding_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate and merge user representation embeddings for specified event types.

    This function processes event data from Parquet files, aggregates user's events based
    on specified columns for each event type, and merges these embeddings into a single
    user representation. It now incorporates monetary and diversity features.

    Args:
        data_dir (DataDir): The DataDir class where Paths to raw event data, input and target folders are stored.
        num_days (List[int]): A list of time windows (in days) for generating features.
        Each time window will produce different set of features from aggregated events
        from defined period.
        top_n (int): Number of columns' top values to consider for aggregating events for StatsFeatures.
        relevant_client_ids (np.ndarray): Array of client IDs to generate embeddings for.
        use_matrix_factorization (bool): Whether to use enhanced features with matrix factorization.
        embedding_size (int): Size of matrix factorization embeddings.


    Returns:
        Tuple[np.ndarray, np.ndarray] : generated feature matrix and the list of all
        clients in two np.ndarray's.
    """
    if use_autoencoder_latent or autoencoder_model_path:
        model = EmbeddingsAutoencoder(hidden_dim=autencoder_hidden_dim)
        if autoencoder_model_path is None:
            raise ValueError("Autoencoder model path must be provided if using autoencoder latent space.")
        logger.info("Loading autoencoder model from %s", autoencoder_model_path)
        model.load_state_dict(torch.load(autoencoder_model_path, map_location='cuda' if torch.cuda.is_available() else 'cpu'))

    # will use enhanced features with matrix factorization if specified
    if use_matrix_factorization:
        logger.info("Using enhanced features with matrix factorization")
        aggregator = EnhancedFeaturesAggregator(
            num_days=num_days,
            top_n=top_n,
            relevant_client_ids=relevant_client_ids,
            embedding_size=embedding_size,
        )
    # else will use standard features aggregation
    else:
        aggregator = FeaturesAggregator(
            num_days=num_days,
            top_n=top_n,
            relevant_client_ids=relevant_client_ids,
        )

    for event_type in EVENT_TYPE_TO_COLUMNS.keys():  # This defines the primary event types to process
        if event_type == "matrix_factorization":
            # Skip matrix factorization event type as it is not a real event type / saved file
            continue

        logger.info("Generating features for %s event type", event_type.value)
        logger.info("Loading data...")

        # Attempt to load data for the event type
        try:
            event_df = load_with_properties(data_dir=data_dir, event_type=event_type.value)
            if event_df.empty:
                logger.warning(f"No data found for event type {event_type.value}. Skipping feature generation for this type.")
                continue  # Skip to the next event type if no data
            event_df["timestamp"] = pd.to_datetime(event_df.timestamp)
        except FileNotFoundError:
            logger.warning(f"File not found for event type {event_type.value}. Skipping feature generation for this type.")
            continue  # Skip to the next event type if file not found
        except Exception as e:
            logger.error(f"Error loading data for {event_type.value}: {e}. Skipping feature generation for this type.")
            continue

        logger.info("Generating features for %s...", event_type.value)
        # The columns passed here are primarily for the StatsFeaturesCalculator part within generate_features.
        # Monetary and Diversity features will use their predefined columns ('price', 'sku', 'category', 'url')
        # as handled inside aggregator.generate_features.
        aggregator.generate_features(
            event_type=event_type,
            client_id_column="client_id",
            df=event_df,
            columns=EVENT_TYPE_TO_COLUMNS[event_type],  # These are for StatsFeatures primarily
            filter_relevant_clients=filter_relevant_clients,
        )

    if use_matrix_factorization:
        aggregator.generate_matrix_factorization_embeddings()

    logger.info("Merging features into embeddings")
    client_ids, embeddings = aggregator.merge_features(filter_relevant_clients, use_autoencoder_full, use_autoencoder_latent, model)
    return client_ids, embeddings


def get_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=str,
        required=True,
        help="Directory with input and target data – produced by data_utils.split_data",
    )
    parser.add_argument(
        "--embeddings-dir",
        type=str,
        required=True,
        help="Directory where to store generated embeddings",
    )
    parser.add_argument(
        "--num-days",
        nargs="*",
        type=int,
        default=[1, 7, 30],
        help="Numer of days to compute features",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=10,
        help="Number of top column values to consider in feature generation",
    )
    parser.add_argument(
        "--filter-relevant-clients",
        type=bool,
        default=True,
        help="Filter the clients to only those that are relevant for the competition (only set to False when generating the dataset for training the autoencoder)",
    )
    parser.add_argument(
        "--use-autoencoder-latent",
        type=bool,
        default=False,
        help="Use autoencoder latent space for embeddings. If True, the embeddings will be generated using the autoencoder model.",
    )
    parser.add_argument(
        "--use-autoencoder-full",
        type=bool,
        default=False,
        help="Use autoencoder full output for embeddings. If True, the embeddings will be generated using the autoencoder model.",
    )
    parser.add_argument(
        "--autoencoder-hidden-dim",
        type=int,
        default=1024,
        help="Hidden dimension for the autoencoder model. Used only if --use-autoencoder-latent is True.",
    )
    parser.add_argument(
        "--autoencoder-model-path",
        type=str,
        default=None,
        help="Path to the autoencoder model. Required if --use-autoencoder-latent is True.",
    )
    parser.add_argument(
        "--test-mode",
        type=bool,
        default=False,
        help="If True, the script will run in test mode and will not save the embeddings. It will only use the first 1000 relevant clients.",
    )
    parser.add_argument(
        "--use-matrix-factorization",
        action="store_true",
        help="Use matrix factorization for enhancing embeddings"
    )
    parser.add_argument(
        "--embedding-size",
        type=int,
        default=128,
        help="Size of matrix factorization embeddings"
    )
    return parser


def main(params):
    data_dir = DataDir(Path(params.data_dir))

    embeddings_dir = Path(params.embeddings_dir)

    relevant_client_ids = load_relevant_clients_ids(input_dir=data_dir.input_dir)
    if params.test_mode:
        logger.info("Running in test mode. Using only the first 1000 relevant clients.")
        relevant_client_ids = relevant_client_ids[:1000]
    client_ids, embeddings = create_embeddings(
        data_dir=data_dir,
        num_days=params.num_days,
        top_n=params.top_n,
        relevant_client_ids=relevant_client_ids,
        use_matrix_factorization=params.use_matrix_factorization,
        embedding_size=params.embedding_size,
        filter_relevant_clients=params.filter_relevant_clients,  # Set to True to filter only relevant clients
        use_autoencoder_latent=params.use_autoencoder_latent,
        use_autoencoder_full=params.use_autoencoder_full,
        autencoder_hidden_dim=params.autoencoder_hidden_dim,
        autoencoder_model_path=params.autoencoder_model_path
    )
    if not params.test_mode:
        if not params.filter_relevant_clients:
            save_embeddings(
                client_ids=client_ids,
                embeddings=embeddings,
                embeddings_dir=os.path.join("autoencoder", embeddings_dir)
            )
        else:
            save_embeddings(
                client_ids=client_ids,
                embeddings=embeddings,
                embeddings_dir=embeddings_dir,
            )


if __name__ == "__main__":
    parser = get_parser()
    params = parser.parse_args()
    main(params=params)
