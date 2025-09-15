# logger.py

## Overview

This module (`logger.py`) centralizes logging configuration for the AI CLI Tool.  It provides a standardized way to log events, errors, and debugging information across all parts of the application.  This ensures consistent logging formats, levels, and enhanced output for improved debugging and user feedback.  The module uses the Python `logging` library and allows for environment-variable-controlled log levels.  It includes helper functions to add context to log messages, particularly for tracking responses from the AI and cache, making log analysis significantly easier.

## Functions and Classes

### `setup_logger(name: str) -> logging.Logger`

**Purpose:** Creates and configures a logger instance with a standardized format and handler. This function ensures all loggers in the application share a consistent output style.

**Parameters:**

* `name`: The name of the logger (usually `__name__` from the calling module). This helps identify the source of log messages.

**Return Value:**

* A configured `logging.Logger` instance ready for use.

**Usage Example:**

```python
import logging
from config.logger import setup_logger

my_logger = setup_logger(__name__)
my_logger.info("This is an informational message.")
my_logger.error("This is an error message.")
```

### `print_response_source(source_type: str, provider: str, category: str, similarity: float = None, context_used: bool = False)`

**Purpose:** Prints enhanced information about the source of a response (cache or AI), including visual cues and logging the information internally.

**Parameters:**

* `source_type`:  "cache" or "ai", indicating the origin of the response.
* `provider`: The name of the AI provider (e.g., "openai/gpt-4o").
* `category`: The task category (e.g., "reasoning", "coding", "general").
* `similarity`: (Optional) Similarity score (0-1) for cache hits.
* `context_used`: (Optional) Boolean indicating if Retrieval Augmented Generation (RAG) context was used.

**Return Value:** None.  Prints formatted output to the console.

**Usage Example:**

```python
from config.logger import print_response_source

print_response_source(source_type="cache", provider="local_cache", category="general", similarity=0.98)
print_response_source(source_type="ai", provider="openai/gpt-3.5-turbo", category="coding", context_used=True)
```

### `log_cache_search(query: str, hits_found: int, threshold: float)`

**Purpose:** Logs details about cache search operations.

**Parameters:**

* `query`: The search query.
* `hits_found`: The number of hits found in the cache.
* `threshold`: The similarity threshold used for the search.

**Return Value:** None.


### `log_rag_context(context_length: int, interactions_used: int)`

**Purpose:** Logs information about the Retrieval Augmented Generation (RAG) context building process.

**Parameters:**

* `context_length`: The length of the generated context (e.g., in characters).
* `interactions_used`: The number of past interactions used to build the context.

**Return Value:** None.


### `log_vector_operation(operation: str, collection: str, success: bool, details: str = None)`

**Purpose:** Logs operations performed on the vector database.

**Parameters:**

* `operation`: The type of operation (e.g., "insert", "search", "update").
* `collection`: The name of the vector database collection.
* `success`: A boolean indicating whether the operation was successful.
* `details`: (Optional) Additional details about the operation.

**Return Value:** None.


### `log_ai_request(provider: str, model: str, category: str, token_usage: Optional[dict] = None)`

**Purpose:** Logs details about requests made to an AI provider.

**Parameters:**

* `provider`: The AI provider (e.g., "OpenAI").
* `model`: The specific AI model used.
* `category`: The task category.
* `token_usage`: (Optional) A dictionary containing token usage statistics.

**Return Value:** None.


### `log_provider_selection(query_category: str, selected_provider: str, reason: str)`

**Purpose:** Logs the selection of an AI provider based on the query category.

**Parameters:**

* `query_category`: The category of the user's query.
* `selected_provider`: The chosen AI provider.
* `reason`: The reason for selecting that provider.

**Return Value:** None.


### `get_logger(name: str) -> logging.Logger`

**Purpose:** Retrieves a logger instance with the standardized configuration.  This is a convenience function to avoid directly calling `setup_logger`.

**Parameters:**

* `name`: The name of the logger.

**Return Value:**

* A configured `logging.Logger` instance.


## Configuration and Constants

* `LOG_LEVEL`:  A constant (derived from the environment variable `LOG_LEVEL` or defaulting to "INFO") that determines the minimum logging level.  Valid values are "DEBUG", "INFO", "WARNING", "ERROR", and "CRITICAL".
* `LEVEL_MAP`: A dictionary mapping string log levels to their corresponding `logging` module constants.


## Usage Examples

See examples within the "Functions and Classes" section above.  Generally, you would import the `get_logger` function and use it to get a logger instance for your module:

```python
from config.logger import get_logger

logger = get_logger(__name__)
logger.info("My module is starting up.")
```

## Dependencies and Integration

* `logging`: Python's standard logging library.
* `os`: For accessing the `LOG_LEVEL` environment variable.

This module integrates with other parts of the AI CLI Tool by providing a consistent logging mechanism.  Each module should obtain a logger instance using `get_logger(__name__)` to log its activity.

## Additional Notes

* The `setup_logger` function adds a handler only if the logger doesn't already have one, preventing duplicate handlers if the same logger is accessed multiple times.
* The `print_response_source` function provides enhanced console output, making it easy to distinguish between cache hits and AI responses.
* Log levels are configurable via the `LOG_LEVEL` environment variable.  This allows for adjusting the verbosity of the logs without modifying the code.  Setting `LOG_LEVEL=DEBUG` provides the most detailed logging information.
* The `main_logger` provides a global logger instance for general use, but it is recommended to use module-specific loggers (`get_logger(__name__)`) for better organization and traceability.

