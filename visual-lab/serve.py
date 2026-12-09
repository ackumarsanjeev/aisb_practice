"""Serve the visual lab and forward chat requests to local Ollama."""

import json
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

HOST = "127.0.0.1"
PORT = 8000
ORIGIN = f"http://{HOST}:{PORT}"
OLLAMA = "http://127.0.0.1:11434"
LAB = Path(__file__).resolve().parent
TOKEN_INSPECTOR = LAB.parent / "1.1-llm-internals" / "token_inspector.py"
ASSETS = {
    "/": ("index.html", "text/html"),
    "/index.html": ("index.html", "text/html"),
    "/live.js": ("live.js", "text/javascript"),
    "/README.md": ("../README.md", "text/plain"),
}


def ollama_request(path, payload=None):
    body = json.dumps(payload).encode() if payload is not None else None
    request = Request(OLLAMA + path, data=body, headers={"Content-Type": "application/json"})
    with build_opener(ProxyHandler({})).open(request, timeout=120 if body else 5) as response:
        return json.load(response)


class LabHandler(BaseHTTPRequestHandler):
    def send_data(self, code, content_type, body):
        self.send_response(code)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_json(self, code, data):
        self.send_data(code, "application/json", json.dumps(data).encode())

    def call_ollama(self, path, payload=None):
        try:
            return ollama_request(path, payload)
        except HTTPError as error:
            try:
                message = json.load(error).get("error", error.reason)
            except (ValueError, AttributeError):
                message = error.reason
            self.send_json(502, {"error": f"Ollama returned HTTP {error.code}: {message}"})
        except (URLError, TimeoutError):
            self.send_json(503, {"error": "Ollama did not respond. Open the Ollama app or run ollama serve, then try again."})
        except ValueError:
            self.send_json(502, {"error": "Ollama returned an unreadable response."})
        return None

    def do_GET(self):
        if self.headers.get("Host") != f"{HOST}:{PORT}":
            self.send_json(403, {"error": f"Open the lab at {ORIGIN}."})
            return
        if self.path in ASSETS:
            filename, content_type = ASSETS[self.path]
            self.send_data(200, content_type, (LAB / filename).read_bytes())
        elif self.path == "/api/models":
            data = self.call_ollama("/api/tags")
            if data is not None:
                self.send_json(200, {"models": [item["name"] for item in data["models"]]})
        else:
            self.send_json(404, {"error": "Page not found."})

    def do_POST(self):
        if self.path not in {"/api/chat", "/api/tokenize"}:
            self.send_json(404, {"error": "Page not found."})
            return
        if self.headers.get("Host") != f"{HOST}:{PORT}" or self.headers.get("Origin") != ORIGIN:
            self.send_json(403, {"error": f"Send requests from {ORIGIN}."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 64_000 or self.headers.get_content_type() != "application/json":
                raise ValueError
            data = json.loads(self.rfile.read(length))
        except (ValueError, TypeError):
            self.send_json(400, {"error": "Expected a JSON request."})
            return

        if self.path == "/api/tokenize":
            self.tokenize(data)
            return

        try:
            model, prompt = data["model"], data["prompt"]
            if not isinstance(model, str) or not 0 < len(model.strip()) <= 256:
                raise ValueError
            if not isinstance(prompt, str) or not 0 < len(prompt.strip()) <= 4000:
                raise ValueError
        except (ValueError, KeyError, TypeError):
            self.send_json(400, {"error": "Choose a model and enter a prompt of up to 4,000 characters."})
            return

        response = self.call_ollama("/api/chat", {
            "model": model,
            "messages": [{"role": "user", "content": prompt.strip()}],
            "stream": False,
        })
        if response is not None:
            reply = response.get("message", {}).get("content", "")
            if reply.strip():
                self.send_json(200, {"reply": reply})
            else:
                self.send_json(502, {"error": "The model returned no chat text. Try another installed model."})


    def tokenize(self, data):
        text = data.get("text") if isinstance(data, dict) else None
        if not isinstance(text, str) or len(text) > 300 or "\0" in text:
            self.send_json(400, {"error": "Enter a message of up to 300 characters."})
            return
        try:
            result = subprocess.run(
                [sys.executable, "-X", "utf8", str(TOKEN_INSPECTOR), "--", text],
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
                check=True,
            )
        except subprocess.TimeoutExpired:
            self.send_json(504, {"error": "The tokenizer took too long. Check Hugging Face access and try again."})
            return
        except subprocess.CalledProcessError as error:
            message = (
                "Install the Python requirements with python -m pip install -r requirements.txt."
                if "No module named 'transformers'" in error.stderr
                else "The tokenizer could not run. Check the tokenizer script in PowerShell for details."
            )
            self.send_json(502, {"error": message})
            return
        self.send_json(200, {"output": result.stdout.rstrip()})


if __name__ == "__main__":
    with ThreadingHTTPServer((HOST, PORT), LabHandler) as server:
        print(f"Open {ORIGIN} in your browser. Press Ctrl+C here to stop.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
