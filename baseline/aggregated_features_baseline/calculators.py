import numpy as np
import pandas as pd
import re
import logging
import time
import scipy.sparse as sp
from pathlib import Path
import pickle
from tqdm import tqdm

from abc import ABC, abstractmethod, abstractproperty
from datetime import timedelta
from typing import List, Tuple

from baseline.aggregated_features_baseline.constants import (
    EMBEDDINGS_DTYPE,
)

logging.basicConfig()
logger = logging.getLogger(__name__)
logger.setLevel(level=logging.INFO)


def raise_err_if_incorrect_form(string_representation_of_vector: str):
    """
    Checks if string_representation_of_vector has the correct form.

    Correct form is a string representing list of ints with arbitrary number of spaces in between.

    Args:
        string_representation_of_vector (str): potential string representation of vector
    """
    m = re.fullmatch(r"\[( *\d* *)*\]", string=string_representation_of_vector)
    if m is None:
        raise ValueError(
            f"{string_representation_of_vector} is incorrect form of string representation of vector – correct form is: '[( *\d* *)*]'"
        )


def parse_to_array(string_representation_of_vector: str) -> np.ndarray:
    """
    Parses string representing vector of integers into array of integers.

    Args:
        string_representation_of_vector (str): string representing vector of ints e.g. '[11 2 3]'
    Returns:
        np.ndarray: array of integers obtained from string representation
    """
    raise_err_if_incorrect_form(
        string_representation_of_vector=string_representation_of_vector
    )
    string_representation_of_vector = string_representation_of_vector.replace(
        "[", ""
    ).replace("]", "")
    return np.array(
        [int(s) for s in string_representation_of_vector.split(" ") if s != ""]
    ).astype(dtype=EMBEDDINGS_DTYPE)


def create_interaction_matrix(events_df, client_ids, item_ids, event_type_weight=None):
    """
    Creates a user-item interaction matrix with weighted event types.

    Args:
        events_df: DataFrame containing event data
        client_ids: List of client IDs
        item_ids: List of unique product SKUs
        event_type_weight: Dict mapping event types to importance weights

    Returns:
        CSR_matrix: A compressed sparse row matrix of user-item interactions
    """
    # Default weights if none provided
    if event_type_weight is None:
        event_type_weight = {
            'product_buy': 1.0,       # Strongest signal
            'add_to_cart': 0.5,       # Medium signal
            'remove_from_cart': -0.3,  # Negative signal
            'page_visit': 0.2         # Weakest signal
        }

    # Map IDs to indices
    client_idx = {id: i for i, id in enumerate(client_ids)}
    item_idx = {id: i for i, id in enumerate(item_ids)}

    rows, cols, data = [], [], []
    logger.info("Creating interaction matrix...")
    # Fill matrix with weighted interactions
    for event_type, weight in event_type_weight.items():
        event_data = events_df[events_df['event_type'] == event_type]
        for _, row in event_data.iterrows():
            u = client_idx.get(row['client_id'])
            i = item_idx.get(row['sku'])
            if u is not None and i is not None:
                rows.append(u)
                cols.append(i)
                data.append(weight)
    logger.info(f"Interaction matrix created with {len(data)} interactions.")        
    # Create sparse interaction matrix
    interaction_matrix = sp.coo_matrix((data, (rows, cols)),
                                       shape=(len(client_ids), len(item_ids))).tocsr()    
    
    logger.info(f"Interaction matrix shape: {interaction_matrix.shape}")
    logger.info(f"Number of non-zero entries: {interaction_matrix.nnz}")
    return interaction_matrix, client_idx


class Calculator(ABC):
    """
    Calculator interface for computing features and storing their size.
    """

    @abstractproperty
    def features_size(self) -> int:
        """
        Calculates features size for calculator.
        """
        pass


class QueryFeaturesCalculator(Calculator):
    """
    Calculator class for computing query features for a search_query event type.
    The feature vector is the average of all query embeddings from search_query events in user's history.
    """

    def __init__(self, query_column: str, single_query: str):
        """
        Args:
            query_column (str): Name of column containing quantized text embeddings.
            single_query (str): A sample string representation of quantized (integer) text embedding vector.
        """
        self.query_column = query_column
        self.query_size = len(parse_to_array(single_query))

    @property
    def features_size(self) -> int:
        return self.query_size

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        quantized_query_representations = np.stack(
            [
                parse_to_array(string_representation_of_vector=v)
                for v in events[self.query_column].values
            ],
            axis=0,
        )
        return quantized_query_representations.mean(axis=0)


class StatsFeaturesCalculator(Calculator):
    """
    Calculator class for computing statistical features for a given event type.
    The feature vector includes the count of occurrences of specified column values within given time windows in user's history.
    Multiple time windows and columns combination can be used to create features.
    """

    def __init__(
        self,
        num_days: List[int],
        max_date: pd.Timestamp,
        columns: List[str],
        unique_values: dict[str, pd.Index],
    ):
        """
        Args:
            num_days (List[int]): List of time windows (in days) for generating features.
            max_date (datetime): The latest event date in the training input data.
            columns (List[str]): Columns to be used for feature generation.
            unique_values (Dict[List]): A dictionary with each key being a column name and
            the corresponding value being a list of selected
            number of top values for that column.
        """
        self._num_days = num_days
        self._max_date = max_date
        self._columns = columns
        self._unique_values = unique_values

    @property
    def features_size(self) -> int:
        return (
            sum((len(self._unique_values[column]) for column in self._columns))
            * len(self._num_days)
            + 1
        )

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        features = np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)
        features[0] = events.shape[0]
        pointer = 1
        timestamps = events["timestamp"].sort_values()
        for days in self._num_days:
            start_date = self._max_date - timedelta(days=days)
            idx = timestamps.searchsorted(start_date)
            for column in self._columns:
                features_to_write = features[
                    pointer: pointer + len(self._unique_values[column])
                ]
                values = events[column].to_numpy()[idx:]
                for val in np.unique(values):
                    features_to_write[self._unique_values[column] == val] += np.sum(
                        values == val
                    )
                pointer += len(self._unique_values[column])
        return features


class MatrixFactorizationCalculator(Calculator):
    """
    Calculator class for computing user embeddings through matrix factorization.
    """

    def __init__(self, embedding_size=128, regularization=0.001, learning_rate=0.06, iterations=1000, patience=5, min_delta=1e-4):
        self.embedding_size = embedding_size
        self.reg = regularization
        self.lr = learning_rate
        self.iterations = iterations
        self.patience = patience
        self.min_delta = min_delta

    @property
    def features_size(self) -> int:
        return self.embedding_size

    def factorize_matrix(self, interaction_matrix: sp.csr_matrix) -> Tuple[np.ndarray, np.ndarray]:
        """Factorize using vectorized operations with numerical stability improvements"""
        n_users, n_items = interaction_matrix.shape


        # extract non‐zero indices and ratings
        users, items = interaction_matrix.nonzero()
        ratings = interaction_matrix.data.astype(np.float32)
        nnz = len(users)

        # Log basic matrix info
        logger.info(f"Starting MF: {n_users}×{n_items} sparse matrix with {nnz} interactions")

        # Use float32 for intermediate calculations (convert to float16 only at the end)
        user_embeddings = np.random.normal(scale=0.01, size=(n_users, self.embedding_size)).astype(np.float32)
        item_embeddings = np.random.normal(scale=0.01, size=(n_items, self.embedding_size)).astype(np.float32)

        if len(users) == 0:
            logger.warning("No interactions found - returning random embeddings")
            return user_embeddings.astype(EMBEDDINGS_DTYPE), item_embeddings.astype(EMBEDDINGS_DTYPE)

        
        iters, lr, reg = self.iterations, self.lr, self.reg
        logger.info(f"Running SGD for {iters} iterations (lr={lr}, reg={reg})")

        start = time.time()
        patience_counter = 0
        best_loss = np.inf

        for epoch in range(iters):
            idx = np.random.permutation(nnz)
            u_shuf, i_shuf, r_shuf = users[idx], items[idx], ratings[idx]
            batch_size = min(1000, nnz)
            total_loss = 0.0
            for start_idx in tqdm(range(0, nnz, batch_size)):
                end = start_idx + batch_size
                bu, bi, br = u_shuf[start_idx:end], i_shuf[start_idx:end], r_shuf[start_idx:end]

                preds = np.sum(user_embeddings[bu] * item_embeddings[bi], axis=1)
                errs = br - preds
                
                total_loss += (
                    np.sum(errs ** 2)
                    + reg * np.sum(user_embeddings[bu] ** 2) 
                    + reg * np.sum(item_embeddings[bi] ** 2)
                )
                
                # update with gradient clipping
                for j, (u, i, e) in enumerate(zip(bu, bi, errs)):
                    u_grad = e * item_embeddings[i] - reg * user_embeddings[u]
                    i_grad = e * user_embeddings[u] - reg * item_embeddings[i]
                    user_embeddings[u] += lr * np.clip(u_grad, -1, 1)
                    item_embeddings[i] += lr * np.clip(i_grad, -1, 1)
            
            # log average loss for the epoch
            avg_loss = total_loss / nnz
            logger.info(f"Epoch {epoch + 1}/{iters}, Avg Loss: {avg_loss:.4f}")

            if avg_loss < best_loss - self.min_delta:
                best_loss = avg_loss
                patience_counter = 0
            else:
                patience_counter += 1
                logger.info(f"No improvement in loss, patience counter: {patience_counter}/{self.patience}")
                if patience_counter >= self.patience:
                    logger.info(f"Early stopping at epoch {epoch + 1} with loss {best_loss:.4f}")
                    break


        total = time.time() - start
        logger.info(f"MF done in {total:.1f}s")
        # Convert back to float16 at the end
        return user_embeddings.astype(EMBEDDINGS_DTYPE), item_embeddings.astype(EMBEDDINGS_DTYPE)

    def compute_features_for_all_users(self, events: pd.DataFrame) -> Tuple[np.ndarray, dict]:
        cache_mat = Path("interaction_matrix.npz")
        cache_map = Path("client_idx_map.pkl")

        if cache_mat.exists() and cache_map.exists():
            logger.info(f"Loading cached interaction matrix from {cache_mat}")
            interaction_matrix = sp.load_npz(cache_mat)
            with cache_map.open("rb") as f:
                client_idx_map = pickle.load(f)
        else:
            # build and cache
            logger.info("No cached interaction matrix found, creating a new one")
            client_ids = events["client_id"].unique()
            item_ids   = events["sku"].unique()
            interaction_matrix, client_idx_map = create_interaction_matrix(
                events, client_ids, item_ids
            )
            logger.info(f"Saving interaction matrix to {cache_mat}")
            sp.save_npz(cache_mat, interaction_matrix)
            with cache_map.open("wb") as f:
                pickle.dump(client_idx_map, f)

        user_embeddings, _ = self.factorize_matrix(interaction_matrix)
        return user_embeddings.astype(EMBEDDINGS_DTYPE), client_idx_map
