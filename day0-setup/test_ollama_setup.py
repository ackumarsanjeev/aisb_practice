import os

import requests
from openai import APIError, OpenAI

DEFAULT_MODEL = "llama3.2:latest"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1").rstrip("/")
OLLAMA_API_BASE = OLLAMA_BASE_URL.removesuffix("/v1")


def check_ollama_server() -> list[str]:
    """Return the model names reported by the Ollama server."""
    response = requests.get(f"{OLLAMA_API_BASE}/api/tags", timeout=5)
    response.raise_for_status()
    return [model["name"] for model in response.json().get("models", [])]


def chat_completion(model_name: str = DEFAULT_MODEL) -> str:
    """Send a short prompt through Ollama's OpenAI-compatible API."""
    with OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama", timeout=120, max_retries=0) as client:
        completion = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": "Reply with exactly: OLLAMA_READY"}],
            temperature=0,
        )
    return (completion.choices[0].message.content or "").strip() if completion.choices else ""


def main() -> None:
    try:
        installed_models = check_ollama_server()
    except (requests.RequestException, ValueError, KeyError, TypeError, AttributeError) as error:
        raise SystemExit(f"Cannot list models at {OLLAMA_API_BASE}. Open Ollama or run ollama serve.\n{error}") from None

    if not installed_models:
        raise SystemExit("No models installed. Run: ollama pull llama3.2")

    default_model = DEFAULT_MODEL if DEFAULT_MODEL in installed_models else installed_models[0]
    model = os.getenv("OLLAMA_MODEL", default_model)
    if model not in installed_models:
        raise SystemExit(f"Model {model!r} is missing. Run ollama list, then pull it or choose an installed name.")

    print(f"Installed models: {', '.join(installed_models)}", flush=True)
    print(f"Sending a chat request to {model}...", flush=True)
    try:
        reply = chat_completion(model)
    except APIError as error:
        raise SystemExit(f"Chat request failed for {model}: {error}") from None

    if not reply:
        raise SystemExit("Ollama returned no chat text. Choose an installed chat model with OLLAMA_MODEL.")
    print(f"Model reply: {reply}")
    print("Ollama chat check passed.")


if __name__ == "__main__":
    main()
