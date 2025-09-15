# main.py

## Overview

This file serves as the main entry point for the AI CLI Tool application.  It's responsible for parsing command-line arguments, initializing the application's core components (primarily through the `cli.runner` module), and orchestrating interactions with various AI providers.  The file's existence simplifies the execution of the application, providing a single, easily accessible point of entry for users and facilitating the integration of various functionalities.  It delegates the actual AI interaction logic and command handling to the `cli.runner` module.

## Functions and Classes

This file does not explicitly define any functions or classes.  All functionality is delegated to the `cli.runner.app()` function imported from the `cli.runner` module.  The main file acts solely as a launcher and entry point.

## Configuration and Constants

The `main.py` file itself does not contain explicit configuration or constants.  Configuration is primarily handled through environment variables loaded using `python-dotenv`.  The required environment variables, which are referenced in the docstring, include:

- `OPENAI_API_KEY`: API key for accessing OpenAI services.
- `CLAUDE_API_KEY`: API key for accessing Anthropic Claude models.
- `GEMINI_API_KEY`: API key for accessing Google Gemini models.

These keys are expected to be set in a `.env` file (created by copying `.env.example`).  The file leverages the `python-dotenv` library to load these variables into the environment.

## Usage Examples

The primary usage patterns are detailed within the file's docstring:

```bash
# Ask a general question
python main.py ask "Your question here"

# Specify the AI provider and model
python main.py ask "Debug this code" --provider anthropic --model claude-3-5-sonnet-20241022

# Process an image
python main.py ask "Explain this image" --image photo.jpg

# Use a specific provider (Google/Gemini)
python main.py ask "Write a Python function" --provider google

# List available providers
python main.py providers

# Show usage statistics
python main.py stats

# Show current configuration
python main.py configure
```

## Dependencies and Integration

The `main.py` file relies on the following dependencies:

- `litellm`: For interacting with various AI providers.
- `qdrant-client`: For managing the semantic cache (vector database).
- `sentence-transformers`: For generating text embeddings for semantic search.
- `typer`: For building the command-line interface (CLI).
- `python-dotenv`: For loading environment variables from the `.env` file.

The core logic and command handling are delegated to the `cli.runner` module, indicating a clear separation of concerns.  `main.py` acts as a simple interface to launch the functionality within `cli.runner`.

## Additional Notes

- Ensure that all necessary environment variables are correctly set in the `.env` file before running the application.  Without these API keys, the application will fail.
- The `cli.runner` module encapsulates the application's primary logic, making the `main.py` file very concise and easy to maintain.
- Error handling and robust input validation likely reside within the `cli.runner` module, ensuring the application is resilient to unexpected inputs or API errors.
-  This simple structure makes the application easy to extend and maintain.  New providers or features can be added within `cli.runner` without modifying `main.py`.
