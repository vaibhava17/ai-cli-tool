# ai.py

## Overview

This module provides a central interface (`AIClient`) for interacting with various Large Language Model (LLM) providers like OpenAI, Anthropic, and Google Gemini.  It abstracts away the complexities of individual provider APIs, offering a unified, intelligent routing mechanism to select the most appropriate provider based on the task at hand.  This simplifies integration with different LLMs and allows for flexible configuration and fallback strategies, ensuring robustness and efficient AI interaction within the application. The file's existence is crucial for maintaining a consistent and adaptable AI interaction layer, preventing tight coupling with any single provider.


## Functions and Classes

### `class AIClient`

Purpose: The core class managing interactions with multiple AI providers. It handles provider selection, configuration, request dispatch, and response processing.

Responsibilities:
- Validates provider configurations (API keys).
- Sets up the `litellm` client with appropriate settings and API keys.
- Categorizes user tasks based on prompt keywords.
- Resolves provider aliases.
- Selects the optimal AI provider based on task category and optional overrides.
- Handles multimodal inputs (text, images, files).
- Manages error handling and fallback mechanisms.
- Logs all AI requests for monitoring and debugging.

**Methods:**

`__init__()`
- Purpose: Initializes the `AIClient` instance, validating providers and configuring `litellm`.
- Parameters: None
- Return Value: None

`_validate_providers()`
- Purpose: Checks if at least one AI provider is configured with a valid API key.  Raises a `RuntimeError` if no providers are configured.
- Parameters: None
- Return Value: None

`_setup_litellm()`
- Purpose: Configures the `litellm` client with API keys from environment variables and other settings (timeouts, retries).
- Parameters: None
- Return Value: None

`_categorize_task(prompt: str) -> str`
- Purpose: Categorizes the input prompt into predefined task categories based on keyword matching.  Defaults to "general" if no category matches.
- Parameters:
    - `prompt`: The user's input prompt (string).
- Return Value: The category string (e.g., "code generation", "translation", "general").

`_resolve_provider_alias(provider: str) -> str`
- Purpose: Resolves provider aliases defined in the configuration to their actual provider names.
- Parameters:
    - `provider`: The provider name or alias (string).
- Return Value: The actual provider name (string).

`_get_provider_config(category: str, override_provider: Optional[str] = None, override_model: Optional[str] = None) -> Dict[str, Any]`
- Purpose: Retrieves the configuration for the specified category, allowing for provider and model overrides. Implements fallback mechanisms to ensure a provider is always selected.
- Parameters:
    - `category`: The task category (string).
    - `override_provider`:  Optional provider override (string).
    - `override_model`: Optional model override (string).
- Return Value: A dictionary containing the provider configuration.

`chat(prompt: str, context: Optional[str] = None, files: Optional[List[bytes]] = None, images: Optional[List[bytes]] = None, category: Optional[str] = None, override_provider: Optional[str] = None, override_model: Optional[str] = None) -> str`
- Purpose: Sends a chat request to the selected AI provider. Handles various input types (text, images, files).
- Parameters:
    - `prompt`: The user's input prompt (string).
    - `context`: Optional context for the prompt (string).
    - `files`: Optional list of file bytes.
    - `images`: Optional list of image bytes.
    - `category`: Optional task category override (string).
    - `override_provider`: Optional provider override (string).
    - `override_model`: Optional model override (string).
- Return Value: The AI's response (string).


## Configuration and Constants

- `AI_PROVIDERS`: (from `config.setting`) A dictionary defining available AI providers, their API keys, and default models.  Loaded from configuration.  Example: `{"general": {"provider": "openai", "model": "text-davinci-003", "api_key_env": "OPENAI_API_KEY"}, ...}`

- `TASK_CATEGORIES`: (from `config.setting`) A dictionary mapping task categories to keywords. Used for automatic task categorization. Example: `{"code_generation": ["code", "program", "function"], ...}`

- `AVAILABLE_PROVIDERS`: (from `config.setting`) A dictionary containing details for all available providers, including aliases and available models.

- Environment variables: API keys for each provider are expected to be set as environment variables (e.g., `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`).


## Usage Examples

```python
from core.ai import AIClient

ai_client = AIClient()

# Simple text-based chat
response = ai_client.chat("What is the capital of France?")
print(response)

# Chat with context and provider override
response = ai_client.chat("Translate this to French: Hello world!", context="I need a precise translation.", override_provider="google", override_model="gemini-pro")
print(response)

# Chat with image
with open("image.jpg", "rb") as f:
    image_bytes = f.read()
response = ai_client.chat("Describe this image:", images=[image_bytes])
print(response)
```

## Dependencies and Integration

- `litellm`:  The core library for interacting with various AI providers.
- `config.setting`:  Provides configuration data for AI providers and task categories.
- `config.logger`: Provides logging functionality.
- `typing`: Used for type hinting.
- `os`: Used for environment variable access.
- `base64`: Used for encoding image bytes for multimodal requests.


## Additional Notes

- Error handling: The `AIClient` includes comprehensive error handling and fallback mechanisms to ensure resilience even if a primary provider fails.
- Configuration:  API keys and other configurations are managed through environment variables and the `config.setting` module, promoting security and flexibility.  Ensure that the `.env` file is properly configured.
- Multimodal support:  The `chat` method supports multimodal inputs (text, images, files), although file processing currently treats files as text.  More sophisticated file handling might be needed for certain use cases.
- Logging:  The module uses structured logging for better monitoring and debugging of AI interactions.
- Provider-specific considerations:  Note the special handling for the "google" provider in the `chat` method to accommodate LiteLLM's model naming conventions for Google Gemini.
- Fallback strategy: The `_get_provider_config` method includes a robust fallback mechanism to select any available provider if a specific provider is unavailable or misconfigured.
