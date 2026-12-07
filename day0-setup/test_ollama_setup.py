import os
import requests
from openai import OpenAI

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_API_BASE = OLLAMA_BASE_URL.removesuffix("/v1")

def check_ollama_server() -> list[str]:
    """
    verify Ollama is reachable and return a list of available models
    """
    response = requests.get(f"{OLLAMA_API_BASE}/api/tags", timeout=5)
    response.raise_for_status()
    models = [m["name"] for m in response.json().get("models", [])]
    return models

def test_chat_completion(model_name: str = "llama3.2:latest") -> str:
    """
    send a simple prompt via the OpenAI-compatible API to the Ollama endpoint
    """
    client = OpenAI(base_url=OLLAMA_BASE_URL, api_key="ollama")
    completion = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "system", "content": "You are concise assistant."}, 
                  {"role": "user", "content": "Reply with exactly: OLLAMREADY"},],
                  temperature=0.0,
    )
    return (completion.choices[0].message.content or "").strip()

if __name__ == "__main__":
    installed_models = check_ollama_server()
    print(f"Installed models: {installed_models}")

    target_model = "llama3.2:latest" if "llama3.2:latest" in installed_models else installed_models[0]
    reply = test_chat_completion(model_name=target_model)
    print(f"Test chat completion reply from model '{target_model}': {reply}")

    