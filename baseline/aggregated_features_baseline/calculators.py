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

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        """
        This method computes features for a single collection of events.

        Args:
            events (pd.DataFrame): DataFrame containing the events data.
        Returns:
            np.ndarray: feature vector
        """
        pass


class QueryFeaturesCalculator(Calculator):
    """
    Calculator class for computing query features for a search_query event type.
    The feature vector is the average of all query embeddings from search_query events
    in user\'s history, calculated for different time windows and overall.
    """

    def __init__(self, query_column: str, single_query: str, num_days: List[int], max_date: pd.Timestamp):
        """
        Args:
            query_column (str): Name of column containing quantized text embeddings.
            single_query (str): A sample string representation of quantized (integer) text embedding vector.
            num_days (List[int]): List of time windows (in days) for generating features.
            max_date (pd.Timestamp): The latest event date in the training input data.
        """
        self.query_column = query_column
        self.query_size = len(parse_to_array(single_query))
        self._num_days = num_days
        self._max_date = max_date

    @property
    def features_size(self) -> int:
        # For each time window + 1 for overall
        return self.query_size * (len(self._num_days) + 1)

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        if events.empty or self.query_column not in events.columns:
            return np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)

        # Filter out potential NaNs or empty strings before parsing
        valid_queries = events[self.query_column].dropna()
        # Assuming parse_to_array handles '[]' or other non-vector strings by raising error,
        # or they are filtered before this stage.
        # Add more robust filtering if needed, e.g. valid_queries = valid_queries[valid_queries.apply(lambda x: isinstance(x, str) and x.startswith('[') and x.endswith(']'))]

        if valid_queries.empty:
            return np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)

        features = np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)
        pointer = 0

        try:
            all_quantized_query_representations = np.stack(
                [
                    parse_to_array(string_representation_of_vector=v)
                    for v in valid_queries.values
                ],
                axis=0,
            )
        except ValueError:  # If parse_to_array fails for any entry
            # Log this event or handle more gracefully
            return np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)

        # Overall features
        if all_quantized_query_representations.shape[0] > 0:
            features[pointer: pointer + self.query_size] = np.mean(all_quantized_query_representations, axis=0)
        pointer += self.query_size

        # Per time window features
        timestamps = events.loc[valid_queries.index, "timestamp"]  # Align timestamps with valid_queries

        for days in self._num_days:
            start_date = self._max_date - timedelta(days=days)
            window_events_mask = timestamps >= start_date
            window_query_representations = all_quantized_query_representations[window_events_mask]

            if window_query_representations.shape[0] > 0:
                features[pointer: pointer + self.query_size] = np.mean(window_query_representations, axis=0)
            pointer += self.query_size

        return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(EMBEDDINGS_DTYPE)


class MonetaryFeaturesCalculator(Calculator):
    """
    Calculator for computing monetary features (count, sum, mean, min, max of price)
    for events with a price column, across different time windows and overall.
    """

    def __init__(self, num_days: List[int], max_date: pd.Timestamp, price_column: str = "price"):
        self._num_days = num_days
        self._max_date = max_date
        self.price_column = price_column
        self._num_stats_per_window = 5  # count, sum, mean, min, max

    @property
    def features_size(self) -> int:
        return (len(self._num_days) + 1) * self._num_stats_per_window

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        if events.empty or self.price_column not in events.columns:
            return np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)

        features = np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)

        prices = pd.to_numeric(events[self.price_column], errors='coerce').dropna()
        if prices.empty:
            return np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)

        timestamps = events.loc[prices.index, "timestamp"]  # Align timestamps with valid prices

        # Overall features
        current_pointer = 0
        features[current_pointer] = prices.count()
        features[current_pointer+1] = prices.sum()
        features[current_pointer+2] = prices.mean() if not prices.empty else 0
        features[current_pointer+3] = prices.min() if not prices.empty else 0
        features[current_pointer+4] = prices.max() if not prices.empty else 0
        current_pointer += self._num_stats_per_window

        # Per time window features
        for days in self._num_days:
            start_date = self._max_date - timedelta(days=days)
            window_prices = prices[timestamps >= start_date]

            if not window_prices.empty:
                features[current_pointer] = window_prices.count()
                features[current_pointer+1] = window_prices.sum()
                features[current_pointer+2] = window_prices.mean()
                features[current_pointer+3] = window_prices.min()
                features[current_pointer+4] = window_prices.max()
            # If window_prices is empty, stats remain 0 for this window
            current_pointer += self._num_stats_per_window

        return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0).astype(EMBEDDINGS_DTYPE)


class DiversityFeaturesCalculator(Calculator):
    """
    Calculator for computing diversity features (count of unique values for specified columns)
    across different time windows and overall.
    """

    def __init__(self, num_days: List[int], max_date: pd.Timestamp,
                 unique_count_columns: List[str] = None):
        self._num_days = num_days
        self._max_date = max_date
        self.unique_count_columns = unique_count_columns if unique_count_columns is not None else []

    @property
    def features_size(self) -> int:
        if not self.unique_count_columns:
            return 0
        return (len(self._num_days) + 1) * len(self.unique_count_columns)

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        if events.empty or not self.unique_count_columns:
            return np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)

        flat_features = []
        timestamps = events["timestamp"]  # Assuming "timestamp" column exists

        for column_name in self.unique_count_columns:
            if column_name not in events.columns or events[column_name].dropna().empty:
                flat_features.extend(np.zeros(len(self._num_days) + 1, dtype=EMBEDDINGS_DTYPE))
                continue

            valid_column_data = events[column_name].dropna()
            aligned_timestamps = events.loc[valid_column_data.index, "timestamp"]

            # Overall
            flat_features.append(valid_column_data.nunique())
            # Per window
            for days in self._num_days:
                start_date = self._max_date - timedelta(days=days)
                window_data = valid_column_data[aligned_timestamps >= start_date]
                if not window_data.empty:
                    flat_features.append(window_data.nunique())
                else:
                    flat_features.append(0)

        return np.array(flat_features, dtype=EMBEDDINGS_DTYPE)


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
        size = 0
        if self._columns and self._unique_values:
            size = sum((len(self._unique_values[column]) for column in self._columns if column in self._unique_values and hasattr(
                self._unique_values[column], '__len__'))) * len(self._num_days)
        size += 1  # for the overall event count (features[0])
        return size

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        # Handle case where calculator might be initialized but no relevant columns or unique values found
        if not self._columns or not self._unique_values:
            # Only overall event count if no columns to process based on unique values
            if events.empty:
                return np.zeros(1, dtype=EMBEDDINGS_DTYPE)  # Only overall count feature
            else:
                return np.array([events.shape[0]], dtype=EMBEDDINGS_DTYPE)

        # If features_size would be 1 (only overall count), initialize accordingly
        # This check is important if self._columns is empty or no unique values were found for any column.
        # The self.features_size property should reflect this.
        # For robustness, compute expected size here if it's simpler.

        # Initialize features array based on the dynamic size
        # This ensures that even if some columns have no unique values, the array is sized correctly.
        _size = 1  # Overall event count
        if self._columns and self._unique_values:
            _size += sum((len(self._unique_values[column])
                         for column in self._columns if column in self._unique_values and hasattr(self._unique_values[column], '__len__'))) * len(self._num_days)

        features = np.zeros(_size, dtype=EMBEDDINGS_DTYPE)

        if events.empty:
            return features  # Already all zeros

        features[0] = events.shape[0]  # Overall event count for this event type for the user
        if _size == 1:  # No other features to compute
            return features

        pointer = 1

        if "timestamp" not in events.columns:
            # Cannot compute windowed features without timestamps.
            # Only overall count is set. Other features remain zero.
            # Consider logging a warning.
            return features

        timestamps = events["timestamp"].sort_values()

        for days in self._num_days:
            start_date = self._max_date - timedelta(days=days)
            idx = timestamps.searchsorted(start_date)

            # Create a mask for window events based on sorted timestamps' indices
            window_event_indices = timestamps.iloc[idx:].index

            for column in self._columns:
                if column not in self._unique_values or not hasattr(self._unique_values[column], '__len__') or len(self._unique_values[column]) == 0:
                    # If column has no unique values defined (e.g. not in top_n or all NaN)
                    # or if it's not supposed to be processed (e.g. not in self._columns for this calculator)
                    # The pointer should still advance if this column contributed to features_size.
                    # The refined _size calculation and features array initialization handles this.
                    # If len(self._unique_values[column]) was 0, it added 0 to _size for this column's part.
                    # So, no need to advance pointer here if it didn't contribute to size.
                    # However, if it did contribute (e.g. empty list in unique_values), then pointer needs to advance by that length (0).
                    # The pointer logic below assumes that if a column is in self._columns, it has a (possibly empty) entry in self._unique_values.
                    if column in self._unique_values and hasattr(self._unique_values[column], '__len__'):
                        pointer += len(self._unique_values[column])  # Advance pointer by the number of unique values for this column (even if 0)
                    continue

                current_col_unique_vals = self._unique_values[column]
                num_unique_for_col = len(current_col_unique_vals)

                if not window_event_indices.empty:
                    window_events_for_col_data = events.loc[window_event_indices, column]
                    if not window_events_for_col_data.empty:
                        unique_in_window, counts_in_window = np.unique(window_events_for_col_data.dropna(), return_counts=True)

                        for val, count in zip(unique_in_window, counts_in_window):
                            match_indices = np.where(current_col_unique_vals == val)[0]
                            if match_indices.size > 0:
                                feature_idx_in_col_segment = match_indices[0]
                                features[pointer + feature_idx_in_col_segment] += count

                pointer += num_unique_for_col
        return features


class MatrixFactorizationCalculator(Calculator):
    """
    Calculator class for computing user embeddings through matrix factorization.
    """

    def __init__(self, embedding_size=128, regularization=0.001, learning_rate=0.06, iterations=1, patience=3, min_delta=1e-4, batch_size=10000):
        self.embedding_size = embedding_size
        self.reg = regularization
        self.lr = learning_rate
        self.iterations = iterations
        self.patience = patience
        self.min_delta = min_delta
        self.batch_size = batch_size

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
            batch_size = min(self.batch_size, nnz)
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
            item_ids = events["sku"].unique()
            interaction_matrix, client_idx_map = create_interaction_matrix(
                events, client_ids, item_ids
            )
            logger.info(f"Saving interaction matrix to {cache_mat}")
            sp.save_npz(cache_mat, interaction_matrix)
            with cache_map.open("wb") as f:
                pickle.dump(client_idx_map, f)

        user_embeddings, _ = self.factorize_matrix(interaction_matrix)
        return user_embeddings.astype(EMBEDDINGS_DTYPE), client_idx_map
