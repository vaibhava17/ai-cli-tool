# vectorstore.py

## Overview

This module provides a Python interface for interacting with a Qdrant-based vector database.  It's designed to store and retrieve embeddings (vectors) representing various interactions, primarily focusing on interactions with different AI providers.  The core functionality includes creating and managing a Qdrant collection, upserting new vector embeddings with associated metadata (including AI provider and task category), performing similarity searches with filtering capabilities, and retrieving statistics on AI provider usage. This module acts as the central component for semantic search and caching within the application, enabling efficient retrieval of similar past interactions based on vector similarity.  The existence of this file is crucial for implementing semantic caching and retrieval Augmented Generation (RAG) functionalities.

## Functions and Classes

### `ensure_collection()`

* **Purpose:** Creates the Qdrant collection if it doesn't exist.  The collection is configured with a specific schema including vector parameters (dimensionality and distance metric) and payload indexes for efficient filtering by AI provider and task category.
* **Parameters:** None
* **Return Value:** None
* **Usage Pattern:** This function is called internally by other functions in this module to guarantee the collection's existence before performing any operations.  It doesn't need to be called directly by users.

### `upsert_interaction(vec: List[float], payload: Dict[str, Any], point_id: Optional[str] = None, ai_provider: Optional[str] = None, task_category: Optional[str] = None) -> str`

* **Purpose:** Stores a new interaction in the Qdrant collection.  It takes a vector embedding (`vec`), a payload containing additional data, and optional metadata like `ai_provider` and `task_category`.
* **Parameters:**
    * `vec`: A list of floats representing the vector embedding.
    * `payload`: A dictionary containing additional metadata associated with the interaction.
    * `point_id`: An optional unique identifier for the interaction. If not provided, a UUID will be generated.
    * `ai_provider`: The name of the AI provider involved in the interaction.
    * `task_category`: A category describing the type of task performed.
* **Return Value:** The unique identifier (`point_id`) of the upserted interaction.
* **Usage Pattern:**
```python
from core.vectorstore import upsert_interaction

vector = [0.1, 0.2, 0.3, ...]  # Example vector
payload = {"user_input": "What is the capital of France?", "response": "Paris"}
point_id = upsert_interaction(vec=vector, payload=payload, ai_provider="OpenAI", task_category="Question Answering")
print(f"Interaction upserted with ID: {point_id}")
```

### `search_similar(vec: List[float], top_k: int = 5, score_threshold: Optional[float] = None, filter_by_provider: Optional[str] = None, filter_by_category: Optional[str] = None) -> List[Any]`

* **Purpose:** Performs a similarity search in the Qdrant collection to find interactions most similar to a given vector.  It allows filtering results by `ai_provider` and `task_category`.
* **Parameters:**
    * `vec`: The query vector (list of floats).
    * `top_k`: The number of top similar results to return. Defaults to 5.
    * `score_threshold`: An optional minimum similarity score to filter results.
    * `filter_by_provider`: An optional AI provider name to filter results.
    * `filter_by_category`: An optional task category to filter results.
* **Return Value:** A list of Qdrant search results, each containing a point ID, score, and payload.
* **Usage Pattern:**
```python
from core.vectorstore import search_similar

query_vector = [0.1, 0.2, 0.3, ...]
results = search_similar(vec=query_vector, top_k=10, filter_by_provider="Google")
for result in results:
    print(f"ID: {result.id}, Score: {result.score}, Payload: {result.payload}")
```

### `get_provider_statistics() -> Dict[str, Any]`

* **Purpose:** Retrieves statistics on AI provider usage, including the total number of interactions, counts by provider and category, and recent activity (last 24 hours).
* **Parameters:** None
* **Return Value:** A dictionary containing provider usage statistics.
* **Usage Pattern:**
```python
from core.vectorstore import get_provider_statistics

stats = get_provider_statistics()
print(f"Total interactions: {stats['total_interactions']}")
print(f"Provider usage: {stats['providers']}")
```

## Configuration and Constants

* `QDRANT_HOST`: (From `config.setting`)  The hostname or IP address of the Qdrant server.
* `QDRANT_PORT`: (From `config.setting`) The port number of the Qdrant server.
* `QDRANT_COLLECTION`: (From `config.setting`) The name of the Qdrant collection to use.
* `EMBED_DIM`: (From `config.setting`) The dimensionality of the vector embeddings.

These constants are defined in the `config.setting` module and are used to configure the connection to the Qdrant database and the collection's schema.


## Usage Examples

See examples within the "Functions and Classes" section.

## Dependencies and Integration

* `qdrant-client`:  The official Qdrant client library for Python.  Used for all interactions with the Qdrant database.
* `config.setting`:  Contains configuration parameters for the Qdrant connection and collection settings.
* `uuid`: Used for generating unique identifiers for interactions.
* `datetime`: Used for timestamping interactions.
* `typing`: For type hints.
* `logging`: For logging and debugging.
* `config.logger`: Custom logger for the project.


## Additional Notes

* **Error Handling:** The module includes basic error handling and logging to aid in debugging. More robust error handling might be needed in a production environment.
* **Scalability:**  The `get_provider_statistics()` function currently retrieves all points. For very large datasets, consider using Qdrant's scroll API more efficiently or implementing pagination.
* **Indexing:** The collection is created with indexes on `ai_provider` and `task_category` for optimal filtering performance.
* **Collection Name:**  The `QDRANT_COLLECTION` constant determines the collection name. Ensure this is consistent across your application.
* **Logging:**  The module uses a custom logger (`config.logger`) for structured logging of vector operations.  This is helpful for monitoring and debugging.

