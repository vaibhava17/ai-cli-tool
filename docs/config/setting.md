# setting.py

## Overview

This module, `setting.py`, centralizes all configuration settings for the AI CLI Tool.  It manages environment variables, AI provider configurations (OpenAI, Anthropic, Google/Gemini, Ollama), vector database settings (Qdrant), embedding model specifications, task categorization rules, and storage configuration (MinIO). The primary purpose is to provide a single, easily maintainable source for all application-wide settings, allowing for flexible configuration across different environments and AI providers.  The design prioritizes environment variables for flexibility, defaults for ease of setup, and provider-specific overrides for customization.

## Functions and Classes

### `get_api_key_for_provider(provider: str) -> str`

**Purpose:** Retrieves the API key for a specified AI provider.

**Parameters:**

- `provider: str`: The name of the AI provider (e.g., "openai", "anthropic").

**Return Value:**

- `str`: The API key for the provider, or `None` if no API key is found or the provider is not configured.

**Usage Example:**

```python
openai_key = get_api_key_for_provider("openai")
if openai_key:
    print("OpenAI API key found!")
else:
    print("OpenAI API key not found.")
```


## Configuration and Constants

### Environment Variables

The module loads environment variables from a `.env` file (if present) and uses them to configure various aspects of the application.  Key environment variables include:

- `QDRANT_HOST`, `QDRANT_PORT`, `QDRANT_COLLECTION`:  Settings for the Qdrant vector database.
- `EMBED_MODEL`, `EMBED_DIM`:  Settings for the embedding model used to generate vector representations of text.
- `OPENAI_API_KEY`, `CLAUDE_API_KEY`, `GEMINI_API_KEY`: API keys for different AI providers.
- `MINIO_ENDPOINT`, `MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY`, `MINIO_BUCKET`: Settings for MinIO object storage.
- `REASONING_PROVIDER`, `REASONING_MODEL`: Provider and model for reasoning tasks.
- `CODING_PROVIDER`, `CODING_MODEL`: Provider and model for coding tasks.
- `GENERAL_PROVIDER`, `GENERAL_MODEL`: Provider and model for general tasks.


### Constants

- `AVAILABLE_PROVIDERS`: A dictionary defining supported AI providers, their models, and the environment variable names for their API keys.  This allows for easy addition of new providers.  Note the `gemini` provider is an alias for `google`.
- `AI_PROVIDERS`: A dictionary defining default AI providers and models for different task categories ("reasoning", "coding", "general").  These defaults can be overridden by environment variables.
- `TASK_CATEGORIES`: A dictionary mapping task categories to keywords used for automatic task categorization.
- `QDRANT_HOST`, `QDRANT_PORT`, `QDRANT_COLLECTION`, `EMBED_MODEL`, `EMBED_DIM`, `MINIO_ENDPOINT`, `MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY`, `MINIO_BUCKET`: These are assigned default values if not found in the environment.


## Usage Examples

This module is primarily used for retrieving configuration values.  For example, to get the OpenAI model used for reasoning tasks:

```python
reasoning_config = AI_PROVIDERS["reasoning"]
reasoning_model = reasoning_config["model"]
print(f"Reasoning model: {reasoning_model}")
```

To get the Qdrant connection details:

```python
qdrant_host = QDRANT_HOST
qdrant_port = QDRANT_PORT
qdrant_collection = QDRANT_COLLECTION
print(f"Qdrant connection: {qdrant_host}:{qdrant_port}, collection: {qdrant_collection}")
```


## Dependencies and Integration

- **`python-dotenv`:** Used to load environment variables from a `.env` file.
- **`typing`:** Used for type hinting to improve code readability and maintainability.

This module is integrated with other parts of the codebase by providing configuration values to other modules.  For instance, modules handling AI interactions would use `AI_PROVIDERS` and `get_api_key_for_provider` to access the necessary credentials and model information.  The storage module would use the `MINIO_*` variables for file management.


## Additional Notes

- **Fallback Mechanism:** The configuration uses a hierarchical fallback mechanism: environment variables, then default values within the module.
- **Provider Aliases:** The `gemini` provider acts as an alias for `google` for improved user experience.
- **Extensibility:** Adding new AI providers is straightforward by extending the `AVAILABLE_PROVIDERS` dictionary.
- **Error Handling:**  While not explicitly shown, robust error handling (e.g., for missing API keys or invalid environment variables) should be added in modules consuming these settings.  Consider using try-except blocks.
- **Security:**  Storing API keys directly in the `.env` file is generally discouraged for production environments.  Consider using more secure methods like environment variables set at the system level or dedicated secrets management services.
