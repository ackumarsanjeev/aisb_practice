import argparse
import json
import math
from urllib.error import HTTPError, URLError
from urllib.request import urlopen, Request

URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_MODEL = "llama3.2:latest"

# Synthetic fixture. The sampled token differs from the first-ranked alternative.
SAMPLE_RESPONSE = {
    "message": {"role": "assistant", "content": " green!"},
    "logprobs": [
        {
            "token": " green",
            "logprob": -1.61,
            "top_logprobs": [
                {"token": " blue", "logprob": -0.51},
                {"token": " green", "logprob": -1.61},
            ],
        },
        {
            "token": "!",
            "logprob": -0.36,
            "top_logprobs": [
                {"token": "!", "logprob": -0.36},
                {"token": ".", "logprob": -1.61},
            ],
        },
    ],
}

def request_chat(prompt, model, max_tokens, top_logprobes, temperature):
    """Transport is provided so you can focus on the response and the math."""
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "logprobs": top_logprobes,
        "options": {
            "num_predict": max_tokens,
            "temperature": temperature,
        },

    }
    request = Request(URL, data=json.dumps(payload).encode("utf-8"), 
                      headers={"Content-Type": "application/json"})

    try:
        with urlopen(request, timeout=10) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        details = error.read().decode("utf-8", errors="replace")
        raise SystemExit(f"Ollama returned HTTP {error.code}: {details}") from None
    except (URLError, TimeoutError) as error:
        raise SystemExit(f"Could not reach Ollama at {URL}: {error}") from None