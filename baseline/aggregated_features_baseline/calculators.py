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
from typing import List, Tuple, Dict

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
            rf"{string_representation_of_vector} is incorrect form of string representation of vector – correct form is: '[( *\\d* *)*]'"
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
        """
        Computes features for query events.
        The feature vector is the average of all query embeddings from search_query events
        in user's history, calculated for different time windows and overall.
        """
        if self.query_size == 0:
            return np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)

        features = np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)

        if events.empty or self.query_column not in events.columns:
            return features

        queries = events[self.query_column].dropna()
        if queries.empty:
            return features

        parsed_queries = np.array(
            queries.apply(parse_to_array).tolist()
        )
        if parsed_queries.ndim == 1: # Handle case of single query list
            if parsed_queries.size == 0 : # if single query was '[]'
                 return features
            # This case might occur if parse_to_array returns a 1D array and it's the only one.
            # We expect a list of arrays, so np.array(...) should make it 2D if multiple,
            # or keep it as an object array of arrays.
            # If it's a flat array of numbers (e.g. single query [1,2,3]), stack it.
            if parsed_queries.shape[0] == self.query_size: # check if it's a single valid query
                 parsed_queries = np.array([parsed_queries])


        if parsed_queries.size == 0 or parsed_queries.shape[1] != self.query_size:
             #This can happen if all queries were '[]' or invalid format after dropna
             #Or if after parsing, the dimension doesn't match expected query_size
            logger.warning(f"Query parsing resulted in unexpected shape: {parsed_queries.shape} for query_size {self.query_size}")
            return features


        # Overall average
        features[: self.query_size] = np.mean(parsed_queries, axis=0)

        # Windowed averages
        if "timestamp" not in events.columns or pd.isna(self._max_date):
            # Fill remaining windowed features with zeros if no timestamp or max_date
            # The overall average is already computed.
            # The features array is already initialized to zeros.
            return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


        timestamps = events.loc[queries.index, "timestamp"].sort_values()

        for i, days in enumerate(self._num_days):
            start_idx_features = (i + 1) * self.query_size
            end_idx_features = (i + 2) * self.query_size
            
            if pd.isna(self._max_date): # Should have been caught above, but as a safeguard
                features[start_idx_features:end_idx_features] = np.zeros(self.query_size, dtype=EMBEDDINGS_DTYPE)
                continue

            start_date = self._max_date - timedelta(days=days)
            
            # Get indices of events within the window by finding corresponding indices in original queries df
            window_event_original_indices = timestamps[timestamps >= start_date].index
            
            # Filter parsed_queries based on these original indices
            # Need to map original queries.index to the 0..N-1 range of parsed_queries
            # Assuming queries.index directly corresponds to the rows in parsed_queries before any re-indexing
            
            # Create a boolean mask for parsed_queries
            # This assumes queries.index are unique and can map to parsed_queries' rows
            mask = queries.index.isin(window_event_original_indices)
            window_queries = parsed_queries[mask]

            if window_queries.size > 0:
                features[
                    start_idx_features:end_idx_features
                ] = np.mean(window_queries, axis=0)
            # else, it remains zeros

        return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


class StatsFeaturesCalculator(Calculator):
    def __init__(self, num_days: List[int], max_date: pd.Timestamp, columns: List[str], unique_values: Dict[str, pd.Index], price_column: str = None):
        self._num_days = num_days
        self._max_date = max_date
        self._columns = columns if columns is not None else []
        self._unique_values = unique_values if unique_values is not None else {}
        # self.price_column = price_column # Not used in this version of StatsFeaturesCalculator's compute_features

    @property
    def features_size(self) -> int:
        size = 0
        if self._columns and self._unique_values:
             size = sum((len(self._unique_values.get(column, [])) for column in self._columns if column in self._unique_values)) * len(self._num_days)
        size += 1 # for the overall event count (features[0])
        return size

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        # Handle case where calculator might be initialized but no relevant columns or unique values found
        # The features_size property should reflect the actual size based on _columns and _unique_values.
        # Initialize features array based on the dynamic size from features_size property.
        
        features = np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)

        if events.empty:
            return features # Already all zeros

        features[0] = events.shape[0] # Overall event count for this event type for the user
        
        # If only overall count is to be computed (e.g. no columns, no unique values, or features_size is 1)
        if self.features_size == 1:
            return features

        # Proceed with windowed features only if there are columns and unique values to process
        # and if timestamps are available and max_date is valid.
        if not self._columns or not self._unique_values or "timestamp" not in events.columns or pd.isna(self._max_date):
            # Overall count is set. Other features (windowed) remain zero.
            return features

        pointer = 1 # Start filling from the first windowed feature slot
        timestamps = events["timestamp"].sort_values() 

        for days in self._num_days:
            # If _max_date is NaT, this loop for days should effectively not run or calculations within it should be skipped.
            # The check pd.isna(self._max_date) above handles this for all windowed features.
            start_date = self._max_date - timedelta(days=days)
            
            # Find indices of events within the current time window using sorted timestamps
            # searchsorted gives the insertion point, so events from this index onwards are >= start_date
            idx_after_start_date = timestamps.searchsorted(start_date)
            
            # These are the original DataFrame indices of the events in the window
            window_event_indices = timestamps.iloc[idx_after_start_date:].index
            
            for column in self._columns:
                # Ensure column exists in _unique_values and has entries
                if column not in self._unique_values or not hasattr(self._unique_values[column], '__len__') or len(self._unique_values[column]) == 0:
                    # If this column was expected to contribute to features_size but has no unique values,
                    # its segment in features array should remain zero.
                    # The pointer needs to advance by the number of unique values defined for this column (even if 0).
                    # This is implicitly handled if len(self._unique_values.get(column, [])) was used in features_size.
                    # Let's ensure pointer advances correctly based on features_size logic.
                    num_unique_for_col_in_setup = len(self._unique_values.get(column, []))
                    pointer += num_unique_for_col_in_setup
                    continue

                current_col_unique_vals_from_setup = self._unique_values[column] # These are the top N values from training data
                num_unique_for_col_in_setup = len(current_col_unique_vals_from_setup)
                
                if not window_event_indices.empty and column in events.columns:
                    # Get data for the current column from events within the window
                    window_events_for_col_data = events.loc[window_event_indices, column]
                    
                    if not window_events_for_col_data.empty:
                        # Count occurrences of each value within the window's data for this column
                        unique_in_window, counts_in_window = np.unique(window_events_for_col_data.dropna(), return_counts=True)
                        
                        # Map these counts to the feature vector segment for this column & window
                        for val, count in zip(unique_in_window, counts_in_window):
                            # Find where 'val' is in the pre-defined top N unique values for this column
                            match_indices_in_setup_list = np.where(current_col_unique_vals_from_setup == val)[0]
                            if match_indices_in_setup_list.size > 0:
                                feature_idx_in_col_segment = match_indices_in_setup_list[0]
                                # The 'pointer' is at the start of the block for [col1_val1, col1_val2... col2_val1...] for the current window
                                # So, pointer + feature_idx_in_col_segment is the specific feature slot.
                                features[pointer + feature_idx_in_col_segment] += count # Accumulate counts if events are processed in chunks (not the case here per client)
                                                                                        # Or just assign if features are for one client's window.
                                                                                        # Given it's +=, implies accumulation or a mistake.
                                                                                        # It should be an assignment for a given (client, event_type, window, column, value).
                                                                                        # Let's assume it should be direct assignment for this window's count.
                                                                                        # However, the outer loop is per 'days', so this pointer is for the start of current 'days' block.
                                                                                        # The features array is for ONE client.
                                                                                        # The pointer logic needs to be:
                                                                                        # features[base_offset_for_this_window + offset_for_this_column + feature_idx_in_col_segment]
                                                                                        # The current 'pointer' is effectively base_offset_for_this_window + offset_for_this_column.
                                                                                        # This seems okay if pointer is managed correctly across columns within a window.

                # Advance pointer by the number of unique values for this column (as defined in setup)
                # This happens regardless of whether data was found in the window, to keep alignment.
                pointer += num_unique_for_col_in_setup
        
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
        self._num_stats_per_window = 5 # count, sum, mean, min, max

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
            
        timestamps = events.loc[prices.index, "timestamp"] # Align timestamps with valid prices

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
        timestamps = events["timestamp"] # Assuming "timestamp" column exists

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


class MatrixFactorizationCalculator(Calculator):
    """
    Calculator class for computing user embeddings through matrix factorization.
    """

    def __init__(self, embedding_size=128, regularization=0.001, learning_rate=0.06, iterations=1000, patience=3, min_delta=1e-4, batch_size = 10000):
        self.embedding_size = embedding_size
        self.reg = regularization
        self.lr = learning_rate
        self.iterations = iterations
        self.patience = patience
        self.min_delta = min_delta
        self.batch_size = batch_size

    @property
    def features_size(self) -> int:
        size = 0
        if self._columns and self._unique_values:
             size = sum((len(self._unique_values[column]) for column in self._columns if column in self._unique_values and hasattr(self._unique_values[column], '__len__'))) * len(self._num_days)
        size += 1 # for the overall event count (features[0])
        return size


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
