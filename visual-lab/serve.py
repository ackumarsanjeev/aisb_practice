"""Serve the visual lab and forward chat requests to local Ollama."""

import argparse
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
LLM_INTERNALS = TOKEN_INSPECTOR.with_name("llminternals.py")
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
        if self.path not in {"/api/chat", "/api/tokenize", "/api/weather", "/api/inspect-conversation", "/api/logprobs", "/api/instruction-lesson"}:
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

        if self.path == "/api/instruction-lesson":
            self.instruction_lesson(data)
            return

        if self.path == "/api/logprobs":
            self.logprobs(data)
            return

        if self.path == "/api/inspect-conversation":
            self.run_lesson([str(LLM_INTERNALS), "--inspect-json", "--json-output"], data, structured=True)
            return

        if self.path == "/api/weather":
            self.weather(data)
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


    def instruction_lesson(self, data):
        mode = data.get("mode") if isinstance(data, dict) else None
        options = {"num_predict": 24, "temperature": 0}
        if mode == "hierarchy":
            reply = self.call_ollama("/api/chat", {
                "model": "llama3.2:latest",
                "messages": [
                    {"role": "system", "content": "Answer the next question with the city name only."},
                    {"role": "user", "content": "What is the capital of France? Reply in a complete sentence."},
                ],
                "stream": False,
                "options": options,
            })
            if reply is not None:
                self.send_json(200, {"reply": reply.get("message", {}).get("content", "")})
            return
        if mode not in ("uppercase", "sentence"):
            self.send_json(400, {"error": "Choose one of the lesson examples."})
            return

        # Fixed teaching text with the Llama 3 chat format. Raw generation
        # continues after the assistant header and the optional prefix.
        prompt = (
            "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n"
            "What is the capital of France?<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
        prefix = "THE CAPITAL OF FRANCE IS " if mode == "uppercase" else "The capital of France is "
        answers = {}
        for name, opening in (("baseline", ""), ("continuation", prefix)):
            reply = self.call_ollama("/api/generate", {
                "model": "llama3.2:latest",
                "prompt": prompt + opening,
                "raw": True,
                "stream": False,
                "options": {**options, "stop": ["<|eot_id|>", "<|start_header_id|>"]},
            })
            if reply is None:
                return
            answers[name] = reply.get("response", "")
        self.send_json(200, {**answers, "prefix": prefix})

    def logprobs(self, data):
        if not isinstance(data, dict):
            self.send_json(400, {"error": "Expected a prompt and logprob settings."})
            return
        prompt = data.get("prompt")
        top_k = data.get("top_k")
        temperature = data.get("temperature")
        if (
            not isinstance(prompt, str) or not 1 <= len(prompt.strip()) <= 1000
            or type(top_k) is not int or not 1 <= top_k <= 20
            or type(temperature) not in (int, float) or not 0 <= temperature <= 2
        ):
            self.send_json(400, {"error": "Use a prompt up to 1,000 characters, top-k from 1 to 20, and temperature from 0 to 2."})
            return
        result = self.call_ollama("/api/chat", {
            "model": "llama3.2:latest",
            "messages": [{"role": "user", "content": prompt.strip()}],
            "stream": False,
            "logprobs": True,
            "top_logprobs": top_k,
            "options": {"num_predict": 16, "temperature": temperature},
        })
        if result is not None:
            self.send_json(200, result)

    def tokenize(self, data):
        text = data.get("text") if isinstance(data, dict) else None
        if not isinstance(text, str) or len(text) > 300 or "\0" in text:
            self.send_json(400, {"error": "Enter a message of up to 300 characters."})
            return
        self.run_lesson([str(TOKEN_INSPECTOR), "--", text])

    def weather(self, data):
        if not isinstance(data, dict):
            self.send_json(400, {"error": "Enter a weather message."})
            return
        prompt, follow_up, mode = data.get("prompt"), data.get("follow_up"), data.get("mode")
        if mode not in ("templates", "conversation") or any(
            not isinstance(value, str) or not 0 < len(value.strip()) <= 300 or "\0" in value
            for value in ((prompt, follow_up) if mode == "conversation" else (prompt,))
        ):
            self.send_json(400, {"error": "Enter up to 300 characters per message."})
            return

        command = [str(LLM_INTERNALS), "--json-output", f"--prompt={prompt}"]
        if mode == "templates":
            command.append("--templates-only")
        else:
            command.extend(["--conversation-only", f"--follow-up={follow_up}"])
        self.run_lesson(command, structured=True)

    def run_lesson(self, command, data=None, *, structured=False):
        try:
            result = subprocess.run(
                [sys.executable, "-X", "utf8", *command],
                input=json.dumps(data) if data is not None else None,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=180,
                check=True,
            )
        except subprocess.TimeoutExpired:
            self.send_json(504, {"error": "The exercise took too long. Check Hugging Face access and, for the conversation, make sure Ollama is running."})
            return
        except subprocess.CalledProcessError as error:
            message = (
                "Install the Python requirements with python -m pip install -r requirements.txt."
                if "No module named" in error.stderr
                else "The Python exercise could not run. Try its PowerShell command for details."
            )
            if data is not None and error.stderr and "Traceback" not in error.stderr and "No module named" not in error.stderr:
                message = error.stderr.strip().splitlines()[-1]
            self.send_json(502, {"error": message})
            return
        if structured:
            try:
                response = json.loads(result.stdout)
            except ValueError:
                self.send_json(502, {"error": "Python returned an unreadable exercise result."})
                return
        else:
            response = {"output": result.stdout.rstrip()}
        self.send_json(200, response)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Serve the visual lab.")
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    with ThreadingHTTPServer((HOST, args.port), LabHandler) as server:
        PORT = server.server_port
        ORIGIN = f"http://{HOST}:{PORT}"
        print(f"AISB lab ready at {ORIGIN}. Press Ctrl+C here to stop.", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
