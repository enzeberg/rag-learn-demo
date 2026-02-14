# Ollama Setup (Local models)

Ollama lets you run models locally via a simple HTTP API.

Recommended for this demo:
- LLM: llama3.2
- Embeddings: nomic-embed-text

Commands:
- ollama pull llama3.2
- ollama pull nomic-embed-text

If the app cannot connect:
- confirm Ollama is installed
- ensure it's running
- check OLLAMA_BASE_URL (default http://localhost:11434)
