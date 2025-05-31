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


def create_interaction_matrix(events_df, client_ids, item_ids, event_type_weight=None):
    """
    Creates a user-item interaction matrix with weighted event types.
    
    Args:
        events_df: DataFrame containing event data
        client_ids: List of client IDs
        item_ids: List of unique product SKUs
        event_type_weight: Dict mapping event types to importance weights
    
    Returns:
        np.ndarray: A sparse matrix of user-item interactions
    """
    # Default weights if none provided
    if event_type_weight is None:
        event_type_weight = {
            'product_buy': 1.0,       # Strongest signal
            'add_to_cart': 0.5,       # Medium signal
            'remove_from_cart': -0.3, # Negative signal
            'page_visit': 0.2         # Weakest signal
        }
    
    # Create empty interaction matrix
    interaction_matrix = np.zeros((len(client_ids), len(item_ids)), dtype=EMBEDDINGS_DTYPE)
    
    # Map IDs to indices
    client_idx = {id: i for i, id in enumerate(client_ids)}
    item_idx = {id: i for i, id in enumerate(item_ids)}
    
    # Fill matrix with weighted interactions
    for event_type, weight in event_type_weight.items():
        event_data = events_df[events_df['event_type'] == event_type]
        for _, row in event_data.iterrows():
            if row['client_id'] in client_idx and row['sku'] in item_idx:
                u = client_idx[row['client_id']]
                i = item_idx[row['sku']]
                interaction_matrix[u, i] += weight
    
    return interaction_matrix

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
                    pointer : pointer + len(self._unique_values[column])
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
    def __init__(self, embedding_size=128, regularization=0.01, learning_rate=0.01, iterations=20):
        self.embedding_size = embedding_size
        self.reg = regularization
        self.lr = learning_rate
        self.iterations = iterations
    
    @property
    def features_size(self) -> int:
        return self.embedding_size
        
    def factorize_matrix(self, interaction_matrix):
        """Factorize the interaction matrix into user and item embeddings"""
        n_users, n_items = interaction_matrix.shape
        
        # Initialize user and item embedding matrices randomly
        user_embeddings = np.random.normal(scale=0.1, size=(n_users, self.embedding_size))
        item_embeddings = np.random.normal(scale=0.1, size=(n_items, self.embedding_size))
        
        # Stochastic gradient descent for optimization
        for _ in range(self.iterations):
            for u in range(n_users):
                for i in range(n_items):
                    if interaction_matrix[u, i] > 0:
                        # Calculate prediction error
                        prediction = np.dot(user_embeddings[u], item_embeddings[i])
                        error = interaction_matrix[u, i] - prediction
                        
                        # Update embeddings with gradient descent
                        user_embeddings[u] += self.lr * (error * item_embeddings[i] - self.reg * user_embeddings[u])
                        item_embeddings[i] += self.lr * (error * user_embeddings[u] - self.reg * item_embeddings[i])
        
        return user_embeddings, item_embeddings
        
    def compute_features(self, events: pd.DataFrame) -> np.ndarray:
        # Implementation would need to be adapted to work with the event data
        # This is a simplified version that assumes events are preprocessed
        client_id = events['client_id'].iloc[0]
        all_events = events  # You might need to get all events, not just for this client
        all_items = events['sku'].unique()
        
        # Create interaction matrices
        interaction_matrix = create_interaction_matrix(
            all_events, [client_id], all_items)
            
        # Factorize the matrix
        user_embeddings, _ = self.factorize_matrix(interaction_matrix)
        
        # Return as float16 to match requirements
        return user_embeddings[0].astype(EMBEDDINGS_DTYPE)
