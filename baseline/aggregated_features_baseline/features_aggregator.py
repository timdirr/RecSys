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
    ProductEmbeddingFeaturesCalculator,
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
            example_query_to_use = None  # Initialize to None
            if not df.empty and QUERY_COLUMN in df.columns and not df[QUERY_COLUMN].dropna().empty:
                example_query_to_use = df[QUERY_COLUMN].dropna().iloc[0]
            
            # QueryFeaturesCalculator must be able to handle example_query_to_use being None
            # if df is empty or QUERY_COLUMN is not suitable.
            return QueryFeaturesCalculator(
                query_column=QUERY_COLUMN, single_query=example_query_to_use
            )

        elif event_type.value == "add_to_cart" or event_type.value == "view_item":  # User to finalize this condition
            product_embedding_col_name = EVENT_TYPE_TO_COLUMNS[EventTypes.ADD_TO_CART][0] 
            # Example: product_embedding_col_name = "your_actual_product_embedding_column"

            example_embedding_to_use = None  # Initialize to None
            if not df.empty and product_embedding_col_name in df.columns and not df[product_embedding_col_name].dropna().empty:
                try:
                    example_embedding_to_use = df[product_embedding_col_name].dropna().iloc[0]
                except Exception:
                    # Handle cases where accessing iloc[0] might fail or column is not as expected
                    example_embedding_to_use = None
            return ProductEmbeddingFeaturesCalculator(
                product_embedding_column=product_embedding_col_name,
                single_product_embedding=example_embedding_to_use,
            )
        else:
            max_date = df["timestamp"].max()
            unique_values = get_top_values(df, columns, self.top_n)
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
        filter_relevant_clients: bool = True,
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

        if df.empty:
            logger.info(f"DataFrame for {event_type.value} is empty. Skipping feature generation.")
            # Ensure feature sizes are updated to 0 if no calculator is run
            # This might need a more robust way to handle if an event type has no data at all.
            # For now, if df is empty, no calculator is made, no features_size updated for this specific call.
            # The _get_features method handles returning zeros if an event_type key is missing from _features_sizes.
            return

        df_filtered = self._filter_events_to_relevant_clients(df) if filter_relevant_clients else df
        if df_filtered.empty:
            logger.info(f"DataFrame for {event_type.value} is empty after filtering relevant clients. Skipping.")
            return

        # --- Standard StatsFeatures/QueryFeatures based on event_type ---
        # This part remains largely the same, but the calculator might be different now (e.g. time-windowed QueryFeatures)
        main_calculator = self.get_calculator(
            event_type=event_type,
            df=df_filtered,  # Use filtered df to get representative single_query or max_date
            columns=columns,
        )

        # Store features size for the main calculator for this event type
        # If merging features later, need a way to distinguish or sum these.
        # For now, let's assume one primary feature vector per event type,
        # and additional features are appended or handled distinctly.
        # Let's use a suffix for feature size keys if we have multiple feature types per event_type.
        # Or, the calculator itself returns a dict of features {feature_name: np.array}
        # For simplicity now, let's assume each call to generate_features for an event_type
        # produces one block of features. If we call it multiple times with different calculators
        # for the same event_type, we need to manage that.

        # Let's make a key for the features that includes the calculator type or a general name
        # For now, the existing structure assumes one feature array per event_type in _aggregated_features.
        # This will need to be adapted if we want to store multiple types of features (stats, monetary, diversity)
        # separately and then concatenate them.

        # Option 1: Each calculator type gets its own 'event_type' like key in _features_sizes and _aggregated_features.
        # e.g., (EventTypes.PRODUCT_BUY, "stats"), (EventTypes.PRODUCT_BUY, "monetary")
        # Option 2: Concatenate all features for an event_type into one array here.

        # Let's try to keep it simple: one main calculator per call to generate_features.
        # If we want monetary/diversity for PRODUCT_BUY, we'd call generate_features again with a different calculator.
        # This means `_update_features_sizes` and `_update_features` would overwrite if not careful.
        # We need to adjust how features are stored and merged.

        self._update_features_sizes(event_type, main_calculator.features_size)

        for client_id, events in tqdm(df_filtered.groupby(client_id_column), desc=f"Processing {event_type.value} (main)"):
            if not isinstance(client_id, int):
                # Convert client_id to int if it's not, e.g. if it's numpy.int64
                client_id = int(client_id)
            features = main_calculator.compute_features(events=events)
            self._update_features(event_type, client_id, features)

        # --- Monetary Features (for relevant event types) ---
        if event_type in [EventTypes.PRODUCT_BUY, EventTypes.ADD_TO_CART]:  # REMOVE_FROM_CART might also be relevant
            if 'price' in df_filtered.columns:
                monetary_calculator = MonetaryFeaturesCalculator(
                    num_days=self.num_days,
                    max_date=df_filtered["timestamp"].max(),  # Use max_date from filtered_df
                    price_column='price'
                )
                # We need a new key for these features in _features_sizes and _aggregated_features
                # Let's use a derived key or add a parameter to _update_features_sizes and _update_features
                monetary_feature_key = f"{event_type.value}_monetary"
                self._features_sizes[monetary_feature_key] = monetary_calculator.features_size

                for client_id, events in tqdm(df_filtered.groupby(client_id_column), desc=f"Processing {event_type.value} (monetary)"):
                    if not isinstance(client_id, int):
                        client_id = int(client_id)
                    features = monetary_calculator.compute_features(events=events)
                    # Storing monetary features under a new key
                    self._aggregated_features.setdefault(client_id, {})[monetary_feature_key] = features
            else:
                logger.warning(f"Price column not found for {event_type.value}, skipping monetary features.")

        # --- Diversity Features (for relevant event types and columns) ---
        # Determine columns for diversity based on event type
        diversity_cols_map = {
            EventTypes.PRODUCT_BUY: ['sku', 'category'],
            EventTypes.ADD_TO_CART: ['sku', 'category'],
            EventTypes.PAGE_VISIT: ['url'],  # Or parse URL for domain/path diversity
            EventTypes.SEARCH_QUERY: []  # Query text diversity is complex, handled by embeddings avg for now
        }
        unique_count_columns_for_event = diversity_cols_map.get(event_type, [])

        if unique_count_columns_for_event:
            # Check if all columns actually exist in the dataframe
            actual_diversity_cols = [col for col in unique_count_columns_for_event if col in df_filtered.columns]
            if not actual_diversity_cols:
                logger.info(f"None of the specified diversity columns {unique_count_columns_for_event} found in {event_type.value}. Skipping diversity features.")
            else:
                diversity_calculator = DiversityFeaturesCalculator(
                    num_days=self.num_days,
                    max_date=df_filtered["timestamp"].max(),
                    unique_count_columns=actual_diversity_cols
                )
                if diversity_calculator.features_size > 0:
                    diversity_feature_key = f"{event_type.value}_diversity"
                    self._features_sizes[diversity_feature_key] = diversity_calculator.features_size

                    for client_id, events in tqdm(df_filtered.groupby(client_id_column), desc=f"Processing {event_type.value} (diversity)"):
                        if not isinstance(client_id, int):
                            client_id = int(client_id)
                        features = diversity_calculator.compute_features(events=events)
                        self._aggregated_features.setdefault(client_id, {})[diversity_feature_key] = features
                else:
                    logger.info(f"Diversity calculator for {event_type.value} has 0 feature size. Skipping.")

    def merge_features(
        self,
        filter_relevant_clients: bool = True,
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

        if filter_relevant_clients:
            iterator = tqdm(self._relevant_client_ids, desc="Merging features for relevant clients")
        else:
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

            # # Ensure the concatenated vector matches the expected total dimension
            # if embedding_for_client.shape[0] != self._total_dimension_val:
            #     # This indicates a mismatch, pad with zeros or log error
            #     # For now, pad with zeros to the expected dimension if shorter, or truncate if longer (less ideal)
            #     logger.warning(f"Embedding shape mismatch for client {client_id}. Expected {self._total_dimension_val}, got {embedding_for_client.shape[0]}. Padding/truncating.")
            #     # Create a zero vector of the correct size
            #     correct_shape_embedding = np.zeros(self._total_dimension_val, dtype=EMBEDDINGS_DTYPE)
            #     # Copy the existing data, truncating or leaving zeros if shorter
            #     copy_len = min(embedding_for_client.shape[0], self._total_dimension_val)
            #     correct_shape_embedding[:copy_len] = embedding_for_client[:copy_len]
            #     embeddings_list.append(correct_shape_embedding)
            # else:
            embeddings_list.append(embedding_for_client)

        if not client_ids_list:  # No relevant clients processed
            return np.array([]), np.array([])

        return np.array(client_ids_list), np.array(embeddings_list, dtype=EMBEDDINGS_DTYPE)


# Add logger if not already present at the top of the file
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

    def merge_features(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Merges features from all event types and enhances with matrix factorization.
        """
        # First create matrix factorization embeddings

        # Then merge all features including MF features
        client_ids = []
        embeddings = []

        for client_id in tqdm(self._aggregated_features.keys()):
            client_ids.append(client_id)
            embeddings_for_client: List[np.ndarray] = []
            for event_type in EVENT_TYPE_TO_COLUMNS.keys():
                features = self._get_features(
                    client_id=client_id, event_type=event_type
                )
                embeddings_for_client.append(features)
            embeddings.append(np.concatenate(embeddings_for_client))

        return np.array(client_ids), np.array(embeddings)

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
