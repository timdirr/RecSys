import numpy as np
import pandas as pd
import re

from abc import ABC, abstractmethod, abstractproperty
from datetime import timedelta
from typing import List

from baseline.aggregated_features_baseline.constants import (
    EMBEDDINGS_DTYPE,
)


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

    @abstractmethod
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
<<<<<<< HEAD
    The feature vector includes the average and variance of all query embeddings 
    from search_query events in user's history.
=======
    The feature vector is the average of all query embeddings from search_query events
    in user\'s history, calculated for different time windows and overall.
>>>>>>> 3b6412496c729d0b34de4c40cdbc866f7ed31ba7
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
<<<<<<< HEAD
        self.embedding_size = len(parse_to_array(single_query))

    @property
    def features_size(self) -> int:
        # Mean and Variance for each embedding dimension
        return self.embedding_size * 2

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        if events.empty or self.query_column not in events.columns or events[self.query_column].dropna().empty:
            return np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)

        quantized_query_representations = np.stack(
            [
                parse_to_array(string_representation_of_vector=v)
                for v in events[self.query_column].dropna().values # Ensure to drop NaNs
            ],
            axis=0,
        )
        
        if quantized_query_representations.ndim == 0: # Should not happen with proper checks but as a safeguard
             return np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)

        mean_embeddings = quantized_query_representations.mean(axis=0)
        var_embeddings = quantized_query_representations.var(axis=0)
        
        return np.concatenate((mean_embeddings, var_embeddings)).astype(EMBEDDINGS_DTYPE)


class ProductEmbeddingFeaturesCalculator(Calculator):
    """
    Calculator class for computing product embedding features.
    The feature vector is the average of all product embeddings from relevant events in user's history.
    """

    def __init__(self, product_embedding_column: str, single_product_embedding: str):
        """
        Args:
            product_embedding_column (str): Name of column containing quantized product embeddings.
            single_product_embedding (str): A sample string representation of a quantized (integer) product embedding vector.
        """
        self.product_embedding_column = product_embedding_column
        self.embedding_size = len(parse_to_array(single_product_embedding))

    @property
    def features_size(self) -> int:
        return self.embedding_size

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        if events.empty or self.product_embedding_column not in events.columns or events[self.product_embedding_column].dropna().empty:
            return np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)
            
        quantized_product_representations = np.stack(
            [
                parse_to_array(string_representation_of_vector=v)
                for v in events[self.product_embedding_column].dropna().values # Ensure to drop NaNs
            ],
            axis=0,
        )

        if quantized_product_representations.ndim == 0: # Should not happen with proper checks but as a safeguard
             return np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)
             
        return quantized_product_representations.mean(axis=0).astype(EMBEDDINGS_DTYPE)
=======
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
        except ValueError: # If parse_to_array fails for any entry
            # Log this event or handle more gracefully
            return np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)


        # Overall features
        if all_quantized_query_representations.shape[0] > 0:
            features[pointer : pointer + self.query_size] = np.mean(all_quantized_query_representations, axis=0)
        pointer += self.query_size

        # Per time window features
        timestamps = events.loc[valid_queries.index, "timestamp"] # Align timestamps with valid_queries
        
        for days in self._num_days:
            start_date = self._max_date - timedelta(days=days)
            window_events_mask = timestamps >= start_date
            window_query_representations = all_quantized_query_representations[window_events_mask]

            if window_query_representations.shape[0] > 0:
                features[pointer : pointer + self.query_size] = np.mean(window_query_representations, axis=0)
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
>>>>>>> 3b6412496c729d0b34de4c40cdbc866f7ed31ba7


class StatsFeaturesCalculator(Calculator):
    """
    Calculator class for computing statistical features for a given event type.
    The feature vector includes the count of occurrences of specified column values within given time windows in user's history.
    Multiple time windows and columns combination can be used to create features.
    It also includes TF-like scores, pairwise interaction features, recency features, diversity features, and monetary features.
    """

    def __init__(
        self,
        num_days: List[int],
        max_date: pd.Timestamp,
        columns: List[str],
        unique_values: dict[str, pd.Index],
        price_column: str | None = None, # New parameter for monetary features
    ):
        """
        Args:
            num_days (List[int]): List of time windows (in days) for generating features.
            max_date (datetime): The latest event date in the training input data.
            columns (List[str]): Columns to be used for feature generation.
            unique_values (Dict[List]): A dictionary with each key being a column name and
            the corresponding value being a list of selected
            number of top values for that column.
            price_column (str, optional): Name of the column containing monetary values. Defaults to None.
        """
        self._num_days = num_days
        self._max_date = max_date
        self._columns = columns
        self._unique_values = unique_values
        self._price_column = price_column

    @property
    def features_size(self) -> int:
<<<<<<< HEAD
        size = 1  # For total event count features[0]

        size_per_time_window = 0
        # Part 1: Original Count Features
        for column in self._columns:
            size_per_time_window += len(self._unique_values[column])

        # Part 2: TF-like Features
        for column in self._columns:
            size_per_time_window += len(self._unique_values[column])

        # Part 3: Interaction Count Features
        num_cols = len(self._columns)
        if num_cols >= 2:  # Interactions only if at least 2 columns
            for i in range(num_cols):
                for j in range(i + 1, num_cols):
                    col1_name = self._columns[i]
                    col2_name = self._columns[j]
                    size_per_time_window += len(self._unique_values[col1_name]) * len(self._unique_values[col2_name])
        
        # Part 4: Recency Features
        for column in self._columns:
            size_per_time_window += len(self._unique_values[column])

        # Part 5: Diversity Features
        size_per_time_window += len(self._columns)

        # New Part 6: Monetary Features
        if self._price_column:
            size_per_time_window += 4 # Sum, Mean, Min, Max
        
        size += size_per_time_window * len(self._num_days)
        return size

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        features = np.zeros(self.features_size, dtype=EMBEDDINGS_DTYPE)
        if events.empty:

            return features

        features[0] = events.shape[0]
        pointer = 1
        
        # Ensure 'timestamp' column is datetime
        if not pd.api.types.is_datetime64_any_dtype(events["timestamp"]):
            events_copy = events.copy() # Avoid SettingWithCopyWarning
            events_copy["timestamp"] = pd.to_datetime(events_copy["timestamp"])
            events_for_processing = events_copy
        else:
            events_for_processing = events
        for days in self._num_days:
            start_date = self._max_date - timedelta(days=days)
            events_in_window_df = events_for_processing[events_for_processing["timestamp"] >= start_date]

            if events_in_window_df.empty:
                # Advance pointer for all feature types for this empty time window
                # Part 1: Original Count Features
                for column in self._columns:
                    pointer += len(self._unique_values[column])
                # Part 2: TF-like Features
                for column in self._columns:
                    pointer += len(self._unique_values[column])
                # Part 3: Interaction Count Features
                num_cols = len(self._columns)
                if num_cols >= 2:
                    for i in range(num_cols):
                        for j in range(i + 1, num_cols):
                            col1_name = self._columns[i]
                            col2_name = self._columns[j]
                            pointer += len(self._unique_values[col1_name]) * len(self._unique_values[col2_name])
                # Part 4: Recency Features
                for column in self._columns:
                    pointer += len(self._unique_values[column])
                # Part 5: Diversity Features
                pointer += len(self._columns)
                # Part 6: Monetary Features
                if self._price_column:
                    pointer += 4
                continue

            # Part 1: Original Count Features
            for column in self._columns:
                num_unique_for_col = len(self._unique_values[column])
                target_feature_slice = features[pointer : pointer + num_unique_for_col]
                values_in_window_for_col = events_in_window_df[column].to_numpy()
                for k, unique_val_overall in enumerate(self._unique_values[column]):
                    count = np.sum(values_in_window_for_col == unique_val_overall)
                    target_feature_slice[k] = count
                pointer += num_unique_for_col

            # Part 2: TF-like Features (normalized counts for single columns)
            for column in self._columns:
                num_unique_for_col = len(self._unique_values[column])
                target_feature_slice = features[pointer : pointer + num_unique_for_col]
                values_in_window_for_col = events_in_window_df[column].to_numpy()
                counts_for_unique_vals = np.zeros(num_unique_for_col, dtype=EMBEDDINGS_DTYPE)
                for k, unique_val_overall in enumerate(self._unique_values[column]):
                    counts_for_unique_vals[k] = np.sum(values_in_window_for_col == unique_val_overall)
                sum_counts_of_top_n_vals = np.sum(counts_for_unique_vals)
                if sum_counts_of_top_n_vals > 0:
                    target_feature_slice[:] = counts_for_unique_vals / sum_counts_of_top_n_vals
                else:
                    target_feature_slice[:] = 0.0 # Ensure this is float if EMBEDDINGS_DTYPE is float
                pointer += num_unique_for_col

            # Part 3: Interaction Count Features (pairwise columns)
            num_cols = len(self._columns)
            if num_cols >= 2:
                for i in range(num_cols):
                    for j in range(i + 1, num_cols):
                        col1_name = self._columns[i]
                        col2_name = self._columns[j]
                        unique_vals_c1 = self._unique_values[col1_name]
                        unique_vals_c2 = self._unique_values[col2_name]
                        num_interactions = len(unique_vals_c1) * len(unique_vals_c2)
                        target_feature_slice = features[pointer : pointer + num_interactions]
                        interaction_feature_idx = 0
                        col1_data_in_window = events_in_window_df[col1_name].to_numpy()
                        col2_data_in_window = events_in_window_df[col2_name].to_numpy()
                        for val1 in unique_vals_c1:
                            mask_val1 = (col1_data_in_window == val1)
                            for val2 in unique_vals_c2:
                                count = np.sum(mask_val1 & (col2_data_in_window == val2))
                                target_feature_slice[interaction_feature_idx] = count
                                interaction_feature_idx += 1
                        pointer += num_interactions
            
            # Part 4: Recency Features
            for column in self._columns:
                num_unique_for_col = len(self._unique_values[column])
                target_feature_slice = features[pointer : pointer + num_unique_for_col]
                # Make sure to use the original 'timestamp' column from events_in_window_df
                # which has already been processed for datetime type
                col_events_in_window = events_in_window_df[[column, "timestamp"]]
                for k, unique_val_overall in enumerate(self._unique_values[column]):
                    specific_val_events = col_events_in_window[col_events_in_window[column] == unique_val_overall]
                    if not specific_val_events.empty:
                        last_occurrence_timestamp = specific_val_events["timestamp"].max()
                        # Ensure _max_date and last_occurrence_timestamp are compatible (e.g. both naive or both aware)
                        # Assuming _max_date is naive if timestamps in data are naive after pd.to_datetime
                        days_since_last = (self._max_date - last_occurrence_timestamp).days
                        target_feature_slice[k] = 1.0 / (1.0 + max(0, days_since_last)) # max(0,..) in case of future timestamp
                    else:
                        target_feature_slice[k] = 0.0
                pointer += num_unique_for_col

            # Part 5: Diversity Features
            for column in self._columns:
                target_feature_slice = features[pointer : pointer + 1] # Slice for a single feature
                
                # Get unique values observed in the window for the current column
                observed_values_in_window = events_in_window_df[column].unique()
                
                # Find intersection with the globally important unique values for this column
                interacted_overall_unique_in_window = set(observed_values_in_window).intersection(set(self._unique_values[column]))
                num_distinct_interacted = len(interacted_overall_unique_in_window)
                
                total_overall_unique_for_col = len(self._unique_values[column])
                
                if total_overall_unique_for_col > 0:
                    target_feature_slice[0] = num_distinct_interacted / float(total_overall_unique_for_col)
                else:
                    target_feature_slice[0] = 0.0
                pointer += 1

            # New Part 6: Monetary Features
            if self._price_column and self._price_column in events_in_window_df.columns:
                price_data_in_window = events_in_window_df[self._price_column].dropna()
                if not price_data_in_window.empty:
                    features[pointer] = price_data_in_window.sum()
                    features[pointer + 1] = price_data_in_window.mean()
                    features[pointer + 2] = price_data_in_window.min()
                    features[pointer + 3] = price_data_in_window.max()
                else:
                    # If price data is all NaN or empty after dropna, fill with 0 or appropriate default
                    features[pointer : pointer + 4] = 0.0 
                pointer += 4
            elif self._price_column: # Price column was expected but not found or all NaNs
                features[pointer : pointer + 4] = 0.0 # Or some other default / NaN handling
                pointer += 4
                
=======
        size = 0
        if self._columns and self._unique_values:
             size = sum((len(self._unique_values[column]) for column in self._columns if column in self._unique_values and hasattr(self._unique_values[column], '__len__'))) * len(self._num_days)
        size += 1 # for the overall event count (features[0])
        return size

    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        # Handle case where calculator might be initialized but no relevant columns or unique values found
        if not self._columns or not self._unique_values :
             # Only overall event count if no columns to process based on unique values
             if events.empty:
                 return np.zeros(1, dtype=EMBEDDINGS_DTYPE) # Only overall count feature
             else:
                 return np.array([events.shape[0]], dtype=EMBEDDINGS_DTYPE)


        # If features_size would be 1 (only overall count), initialize accordingly
        # This check is important if self._columns is empty or no unique values were found for any column.
        # The self.features_size property should reflect this.
        # For robustness, compute expected size here if it's simpler.
        
        # Initialize features array based on the dynamic size
        # This ensures that even if some columns have no unique values, the array is sized correctly.
        _size = 1 # Overall event count
        if self._columns and self._unique_values:
            _size += sum((len(self._unique_values[column]) for column in self._columns if column in self._unique_values and hasattr(self._unique_values[column], '__len__'))) * len(self._num_days)
        
        features = np.zeros(_size, dtype=EMBEDDINGS_DTYPE)

        if events.empty:
            return features # Already all zeros

        features[0] = events.shape[0] # Overall event count for this event type for the user
        if _size == 1: # No other features to compute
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
                         pointer += len(self._unique_values[column]) # Advance pointer by the number of unique values for this column (even if 0)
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
>>>>>>> 3b6412496c729d0b34de4c40cdbc866f7ed31ba7
        return features

def _get_vector_from_string(string_representation_of_vector: str) -> np.ndarray:
    """
    Converts string representation of vector to np.ndarray.

    Args:
        string_representation_of_vector (str): string representation of vector
    Returns:
        np.ndarray: vector
    Raises:
        ValueError: if string_representation_of_vector is in incorrect form
    """
    if not isinstance(string_representation_of_vector, str) or not re.fullmatch(
        r"\[( *-?\\d+\\.?\\d* *)*\]", string_representation_of_vector  # Changed to raw string
    ):
        raise ValueError(
            rf"{string_representation_of_vector} is incorrect form of string representation of vector – correct form is: '[( *\\d* *)*]'"  # Changed to raw f-string
        )
    return np.fromstring(
        string_representation_of_vector.replace("[", "").replace("]", ""), dtype=EMBEDDINGS_DTYPE, sep=" "
    )
