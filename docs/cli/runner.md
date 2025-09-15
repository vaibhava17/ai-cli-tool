# runner.py

## Overview

This file (`cli/runner.py`) implements the command-line interface (CLI) for the AI CLI Tool using the Typer library. It serves as the main entry point for users to interact with the application.  The `runner.py` file orchestrates user interactions, manages AI provider selection, handles semantic caching and retrieval augmented generation (RAG) context building, processes file and image attachments, and provides comprehensive error handling and user feedback.  Its existence is crucial for providing a user-friendly and accessible way to utilize the underlying AI capabilities of the application.

## Functions and Classes

The file primarily defines Typer commands (`@app.command` decorated functions) which act as the CLI entry points: `ask`, `stats`, `providers`, and `configure`.  No classes are directly exported from this module.

### `ask`

**Purpose:** This function handles the core user interaction – asking a question to an AI.  It manages provider selection, semantic caching, RAG context building, and attachment processing.

**Parameters:**

* `query: str`: (Required) The user's prompt or question.
* `image: Path`: (Optional) Path to an image to include in the prompt.
* `file: Path`: (Optional) Path to a file to include in the prompt.
* `category: str`: (Optional) AI task category (e.g., "reasoning", "coding", "general"). Influences provider selection.
* `provider_filter: str`: (Optional) Filter cached responses by a specific AI provider.
* `use_provider: str`: (Optional) Force the use of a specific AI provider (e.g., "openai", "anthropic"). Overrides automatic selection.
* `use_model: str`: (Optional) Force the use of a specific model within a provider.
* `k: int`: (Optional) Number of top similar interactions to retrieve from the cache (for RAG). Defaults to 5.
* `threshold: float`: (Optional) Similarity threshold (0-1) for determining a cache hit. Defaults to 0.85.
* `no_cache: bool`: (Optional) Skip semantic cache lookup.


**Return Value:**  None. Prints the AI's response to the console.

**Usage Example:**

```bash
python main.py ask "What is the capital of France?" --provider openai
python main.py ask "Write a Python function to sort a list" --category coding --file my_code.py
```


### `stats`

**Purpose:** Displays usage statistics, including total interactions, recent activity, and usage broken down by provider and category.

**Parameters:** None

**Return Value:** None. Prints statistics to the console.

**Usage Example:**

```bash
python main.py stats
```

### `providers`

**Purpose:** Lists available AI providers, their configured status (API key presence), and available models.

**Parameters:** None

**Return Value:** None. Prints provider information to the console.

**Usage Example:**

```bash
python main.py providers
```

### `configure`

**Purpose:** Shows the current configuration of AI providers, including their API keys and assigned models.

**Parameters:** None

**Return Value:** None. Prints configuration information to the console.

**Usage Example:**

```bash
python main.py configure
```


## Configuration and Constants

* `EMBED_MODEL`: (From `config/setting.py`) Specifies the model used for text embedding.
* `AVAILABLE_PROVIDERS`: (From `config/setting.py`)  A dictionary defining available AI providers, their API key environment variables, and supported models.  This configuration dictates which providers the system can interface with.
* `AI_PROVIDERS`: (From `config/setting.py`)  Defines default provider and model configurations for different task categories.  These defaults are overridden by CLI arguments or environment variables.
* Various logger functions (from `config/logger.py`) are used for structured logging throughout the process.


## Usage Examples

See examples provided in the "Functions and Classes" section for each command.


## Dependencies and Integration

* **Typer:**  For building the CLI.
* **Pathlib:** For cross-platform file path handling.
* **Logging:** For structured logging.
* **config/setting.py:**  For configuration settings like available providers and embedding models.
* **config/logger.py:** For logging utilities.
* **core/embeddings.py:** For embedding text using the specified model.
* **core/vectorstore.py:** For interacting with the vector database (semantic cache).
* **core/rag.py:** For building and filtering RAG context.
* **core/ai.py:** For interacting with different AI providers.


## Additional Notes

* Error handling is implemented using `try...except` blocks to catch exceptions during various stages of processing and provide user-friendly error messages.
* The application utilizes a semantic cache (`core/vectorstore.py`) to speed up responses and reduce the load on AI providers.
* RAG (Retrieval Augmented Generation) is used to enhance responses by including relevant context from previous interactions.
* Provider selection is intelligent, using task categorization and CLI overrides to determine the most suitable provider and model for a given query.
* The `_categorize_task` and `_get_provider_config` methods in `AIClient` (in `core/ai.py`) are key for the routing logic.  These methods determine the appropriate provider and model based on the input query and configuration.  Understanding how this selection works is important for customizing provider usage.
* API keys for different providers are managed through environment variables, enhancing security and preventing hardcoding of sensitive information.  The presence of API keys determines provider availability.