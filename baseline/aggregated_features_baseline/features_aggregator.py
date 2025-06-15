import logging
from typing import List, Tuple, Dict
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from baseline.aggregated_features_baseline.autoencoder import EmbeddingsAutoencoder
from baseline.aggregated_features_baseline.calculators import (
    Calculator,
    StatsFeaturesCalculator,
    QueryFeaturesCalculator,
    MatrixFactorizationCalculator
)
from baseline.aggregated_features_baseline.constants import (
    EventTypes,
    EVENT_TYPE_TO_COLUMNS,
    QUERY_COLUMN,
    EMBEDDINGS_DTYPE,
)


def get_top_values(
    events: pd.DataFrame, columns: List[str], top_n: int
) -> dict[str, pd.Index]:
    """
    Extracts the top_n most frequent values for specified columns in event data.

    Args:
        events (pd.DataFrame): DataFrame containing event data.
        columns (List[str]): List of column names in the DataFrame for which top values
        are to be found.
        top_n (int): Number of top values to extract for each column.

    Returns:
        dict: A dictionary with each key being a column name and the corresponding value
        being a list of top_n values for that column.
    """
    top_values = {}
    for column in columns:
        val_count = events[column].value_counts()
        top_val = val_count.index[:top_n]
        top_values[column] = top_val
    return top_values


class FeaturesAggregator:
    """
    Class for aggregating features for all event types and client ids.
    """

    def __init__(
        self,
        num_days: List[int],
        top_n: int,
        relevant_client_ids: np.ndarray,
    ):
        """
        Args:
            num_days (List[int]): A list of time windows (in days) for generating features. Each time window will produce different set of features from aggregated events from defined period.
            top_n (int): Number of columns' top values to consider for aggregating events.
        """
        self.num_days = num_days
        self.top_n = top_n
        self._aggregated_features: Dict[int, Dict[EventTypes, np.ndarray]] = {}
        self._features_sizes: Dict[EventTypes, int] = {}
        self._relevant_client_ids = relevant_client_ids

    @property
    def _total_dimension(self):
        return sum(
            (
                self._features_sizes[event_type]
                for event_type in self._features_sizes.keys()
            )
        )

    def _update_features_sizes(self, event_type: EventTypes, features_size: int):
        """
        Updates featues sizes for given event type.

        Args:
            event_type (EventTypes): type of an event
            features_sizes (int): features_size for given event type
        """

        self._features_sizes[event_type] = features_size

    def _get_features_size(self, event_type: EventTypes) -> int:
        """
        Extracts features size for given event type.

        Args:
            event_type (EventTypes): type of an event
        Returns:
            int: features size
        """
        return self._features_sizes[event_type]

    def _update_features(
        self, event_type: EventTypes, client_id: int, features: np.ndarray
    ):
        """
        Updates features for given event type and client id.

        Args:
            event_type (EventTypes): type of an event
            client_id (int): client id
            features: features for given client id and event type
        """

        self._aggregated_features.setdefault(client_id, {})[event_type] = features

    def _get_features(self, client_id: int, event_type: EventTypes) -> np.ndarray:
        """
        Accesses features for client id and event type. If there are no features corresponding to a particular client id and event type, then returns zero features of appropriate size.

        Args:
            client_id (int): client id
            event_type (str): type of an event
        Returns:
            np.array: features for given client id and event type
        """
        features_size = self._get_features_size(event_type=event_type)
        return self._aggregated_features.get(client_id, {}).get(
            event_type, np.zeros(features_size, dtype=EMBEDDINGS_DTYPE)
        )

    def get_calculator(
        self,
        event_type: EventTypes,
        df: pd.DataFrame,  # df here is the sample df for the event type, used for setup
        columns: List[str],
    ) -> Calculator:
        """
         Returns calculator for processing given event_type.

         Args:
             event_type (EventTypes): type of an event
             df (pd.DataFrame): dataframe corresponding to event type. Can be empty.
             columns (List[str]): list of columns names to process
        Returns:
             Calculator: object which conforms to calculator interface or None if setup fails
        """
        max_date = pd.NaT
        if not df.empty and "timestamp" in df.columns:
            max_date = df["timestamp"].max()
        # If df is empty, max_date remains NaT. Calculators need to be robust to this for their windowing logic,
        # or handle it by producing zero/default features if no valid max_date is available.

        if event_type is EventTypes.SEARCH_QUERY:
            example_query_to_use = "[]"  # Default to empty list string
            if not df.empty and QUERY_COLUMN in df.columns and not df[QUERY_COLUMN].dropna().empty:
                # Attempt to get a valid query string, otherwise use default
                try:
                    # Ensure it's a string and basic format check if possible, or rely on parse_to_array
                    potential_query = df[QUERY_COLUMN].dropna().iloc[0]
                    if isinstance(potential_query, str) and potential_query.startswith('[') and potential_query.endswith(']'):
                        example_query_to_use = potential_query
                    # else: keep default "[]"
                except IndexError: # Should be caught by dropna().empty() but as safeguard
                    pass # keep default "[]"


            # QueryFeaturesCalculator must be able to handle example_query_to_use being "[]"
            # if df is empty or QUERY_COLUMN is not suitable.
            return QueryFeaturesCalculator(
                query_column=QUERY_COLUMN, 
                single_query=example_query_to_use,
                num_days=self.num_days,  # Pass num_days
                max_date=max_date        # Pass max_date (which could be pd.NaT)
            )

        # elif event_type.value == "add_to_cart" or event_type.value == "view_item":  # User to finalize this condition
        #     product_embedding_col_name = EVENT_TYPE_TO_COLUMNS[EventTypes.ADD_TO_CART][0]
        #     # Example: product_embedding_col_name = "your_actual_product_embedding_column"

        #     example_embedding_to_use = None  # Initialize to None
        #     if not df.empty and product_embedding_col_name in df.columns and not df[product_embedding_col_name].dropna().empty:
        #         try:
        #             example_embedding_to_use = df[product_embedding_col_name].dropna().iloc[0]
        #         except Exception:
        #             # Handle cases where accessing iloc[0] might fail or column is not as expected
        #             example_embedding_to_use = None
        #     return ProductEmbeddingFeaturesCalculator(
        #         product_embedding_column=product_embedding_col_name,
        #         single_product_embedding=example_embedding_to_use,
        #     )
        else:
            # For StatsFeaturesCalculator, max_date is already determined.
            # If df was empty, max_date is pd.NaT.
            # get_top_values should handle empty df correctly (returning empty dict).
            unique_values = {}
            if not df.empty: # only try to get top values if df is not empty
                # Ensure all columns exist before trying to get top values
                valid_columns_for_top_values = [col for col in columns if col in df.columns]
                if valid_columns_for_top_values:
                     unique_values = get_top_values(df, valid_columns_for_top_values, self.top_n)
            
            return StatsFeaturesCalculator(
                num_days=self.num_days,
                max_date=max_date,
                columns=columns,
                unique_values=unique_values,
                price_column=None,  # Explicitly set to None, adjust if price features are needed for these event types
            )

    def _filter_events_to_relevant_clients(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Method for filtering a DataFrame to only contain lines where
        the contant of the "client_id" column is in `self._relevant_clients`.
        """
        return df[df["client_id"].isin(self._relevant_client_ids)]

    def generate_features(
        self,
        event_type: EventTypes,
        client_id_column: str,
        df: pd.DataFrame,
        columns: List[str],  # Main columns for StatsFeatures or primary calculator
        # Add new optional params for other calculators if needed, or handle them in a loop below
    ):
        """
        The method generates features for all clients in client id column for given event type.
        Features are stored in the class instance dictionary attributes.

        Args:
            event_type (EventTypes): type of an event.
            client_id_column (str): Name of the column containing client ids.
            df (pd.DataFrame): DataFrame containing the event data.
            columns (List[str]): Columns to be used for feature generation, e.g., 'brand' to aggregate client id events with a product of a given brand.
        """

        df = self._filter_events_to_relevant_clients(df)

        calculator = self.get_calculator(
            event_type=event_type,
            df=df,
            columns=columns,
        )
        self._update_features_sizes(
            event_type=event_type, features_size=calculator.features_size
        )
        for client_id, events in tqdm(df.groupby(client_id_column)):
            assert isinstance(client_id, int)
            features = calculator.compute_features(events=events)
            self._update_features(
                event_type=event_type,
                client_id=client_id,
                features=features,
            )

    def merge_features(
        self,
        use_autoencoder_full: bool = False,
        use_autoencoder_latent: bool = False,
        model: EmbeddingsAutoencoder = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Merges feature arrays for different event types and feature sets into embeddings.
        """
        client_ids_list = []
        embeddings_list = []

        # Define the order of features to ensure consistency
        # This should include the main event types and the new feature types (monetary, diversity)
        # The keys in self._features_sizes will now include strings like "product_buy_monetary"

        # It's crucial to define a fixed order for concatenation.
        # We can iterate through EVENT_TYPE_TO_COLUMNS for base features,
        # then append monetary and diversity features in a defined order.

        ordered_feature_keys = []
        for et in EVENT_TYPE_TO_COLUMNS.keys():  # Original event types
            if et in self._features_sizes:  # Check if features were generated (e.g. df wasn't empty)
                ordered_feature_keys.append(et)
            # Add monetary and diversity keys if they exist for this event type
            monetary_key = f"{et.value}_monetary"
            if monetary_key in self._features_sizes:
                ordered_feature_keys.append(monetary_key)
            diversity_key = f"{et.value}_diversity"
            if diversity_key in self._features_sizes:
                ordered_feature_keys.append(diversity_key)

        print(f"Ordered feature keys before finalization: {ordered_feature_keys}")

        # Fallback for any keys in _features_sizes not caught by the above logic (e.g. if some event types are not in EVENT_TYPE_TO_COLUMNS but have features)
        # This should ideally not happen if EVENT_TYPE_TO_COLUMNS is comprehensive for primary features.
        # For robustness, ensure all keys from _features_sizes are included in some order.
        all_generated_feature_keys = set(self._features_sizes.keys())
        current_ordered_set = set(ordered_feature_keys)
        missing_keys = sorted(list(all_generated_feature_keys - current_ordered_set))  # Sort for consistency
        ordered_feature_keys.extend(missing_keys)

        # Update _total_dimension based on the actual feature keys for which sizes are available
        self._total_dimension_val = sum(self._features_sizes.get(key, 0) for key in ordered_feature_keys)
        logger.info(f"Total embedding dimension will be: {self._total_dimension_val}")
        logger.info(f"Feature keys in order: {ordered_feature_keys}")

        iterator = tqdm(self._aggregated_features.keys(), desc="Merging features for all clients")

        # Iterate through relevant client IDs to ensure all are included, even if they have no events for some types
        for client_id in iterator:
            client_id = int(client_id)  # Ensure consistent type
            client_ids_list.append(client_id)
            embeddings_for_client: List[np.ndarray] = []

            client_feature_map = self._aggregated_features.get(client_id, {})

            for feature_key in ordered_feature_keys:
                feature_size = self._features_sizes.get(feature_key, 0)
                if feature_size == 0:  # Skip if this feature type has size 0 (e.g. diversity for search)
                    continue

                features = client_feature_map.get(feature_key, np.zeros(feature_size, dtype=EMBEDDINGS_DTYPE))
                embeddings_for_client.append(features)

            if not embeddings_for_client:  # Should not happen if _total_dimension_val > 0
                # This means client has no features at all, create a zero vector of total dimension
                embedding_for_client: np.ndarray = np.zeros(self._total_dimension_val, dtype=EMBEDDINGS_DTYPE)
            else:
                embedding_for_client: np.ndarray = np.concatenate(embeddings_for_client)

            if use_autoencoder_latent and model:
                # If using autoencoder latent space, pass the concatenated vector through the model
                _, embedding_for_client = model(torch.from_numpy(embedding_for_client.reshape(1, -1).astype(np.float32)))
                embedding_for_client = embedding_for_client.detach().cpu().numpy()[0].astype(EMBEDDINGS_DTYPE)
            elif use_autoencoder_full and model:
                # If using full autoencoder, pass through the model to get the full embedding
                embedding_for_client, _ = model(torch.from_numpy(embedding_for_client.reshape(1, -1).astype(np.float32)))
                embedding_for_client = embedding_for_client.detach().cpu().numpy()[0].astype(EMBEDDINGS_DTYPE)
            # else:
            embeddings_list.append(embedding_for_client)

        if not client_ids_list:  # No relevant clients processed
            return np.array([]), np.array([])

        return np.array(client_ids_list), np.array(embeddings_list, dtype=EMBEDDINGS_DTYPE)


logger = logging.getLogger(__name__)
# Ensure logger is configured (e.g., basicConfig in main script or here if run standalone)
# logging.basicConfig(level=logging.INFO) # Or rely on external configuration


class EnhancedFeaturesAggregator(FeaturesAggregator):
    """
    Enhanced version of FeaturesAggregator that incorporates Matrix Factorization
    in addition to statistical features for generating user embeddings.
    """

    def __init__(
        self,
        num_days: List[int],
        top_n: int,
        relevant_client_ids: np.ndarray,
        embedding_size: int = 128
    ):
        super().__init__(num_days, top_n, relevant_client_ids)
        self.embedding_size = embedding_size
        self.matrix_fact_calculator = MatrixFactorizationCalculator(embedding_size=embedding_size)

        # Store all events by event type
        self.all_events = {}
        self.all_items = set()

    def generate_features(
        self,
        event_type: EventTypes,
        client_id_column: str,
        df: pd.DataFrame,
        columns: List[str],
    ):
        # First generate statistical features using parent method
        super().generate_features(event_type, client_id_column, df, columns)

        # Store event dataframes for matrix factorization
        self.all_events[event_type] = df.copy()

        # Collect all unique items if this is a product event
        if 'sku' in df.columns:
            self.all_items.update(df['sku'].unique())

    def generate_matrix_factorization_embeddings(self):
        """
        Generate matrix factorization embeddings using all collected events.
        """
        if not self.all_items:
            return  # No items to process

        # Combine events with SKUs from different event types
        combined_events = []
        for event_type, df in self.all_events.items():
            if 'sku' in df.columns:
                # Add event_type column
                df_with_type = df.copy()
                df_with_type['event_type'] = event_type.value
                combined_events.append(df_with_type)

        if not combined_events:
            return  # No relevant events

        all_sku_events = pd.concat(combined_events)

        # Create a new event type for matrix factorization
        mf_event_type = EventTypes.MATRIX_FACTORIZATION
        self._update_features_sizes(event_type=mf_event_type, features_size=self.embedding_size)

        user_embeddings, client_id_to_idx_mapping = self.matrix_fact_calculator.compute_features_for_all_users(all_sku_events)
        # Process each client
        for client_id in tqdm(self._relevant_client_ids):
            idx = client_id_to_idx_mapping.get(client_id)
            if idx is not None:
                # Get the embedding for this client
                features = user_embeddings[idx]
            else:
                # If client_id not found, use zero embedding
                features = np.zeros(self.embedding_size, dtype=EMBEDDINGS_DTYPE)
            self._update_features(
                event_type=mf_event_type,
                client_id=client_id,
                features=features,
            )
