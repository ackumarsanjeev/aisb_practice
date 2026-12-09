# AI Security Bootcamp practice with Ollama

Follow the [AI Security Bootcamp curriculum](https://github.com/ackumarsanjeev/aisb_sanjeev) one section at a time. Start by getting a reply from a model on your own computer, then inspect how text becomes tokens and how to read next-token probabilities.

## Start with the visual lab

Open `visual-lab/index.html` from your local copy in a browser. The lab works offline and needs no Python packages or Ollama installation. Try the simulated chat request, edit a message to explore chat formatting, then move the log probability slider. Follow the Python setup below when you are ready to try the real scripts.

### Try a live model in the browser

With Ollama open and a chat model installed, run this command from the repository folder:

```sh
python visual-lab/serve.py
```

Leave the terminal open and go to [http://127.0.0.1:8000](http://127.0.0.1:8000). In **Day 0**, choose an installed model, enter a prompt, and click **Send to Ollama**. The reply appears below the form. Each request starts a fresh exchange. If the list is empty, run `ollama pull llama3.2` in a second terminal and click **Refresh models**.

The server uses Python's standard library and connects to Ollama at `127.0.0.1:11434`. Opening the HTML file directly still lets you use the offline lessons.

## Set up once

Install [Python 3.10 or newer](https://www.python.org/downloads/), [Git](https://git-scm.com/downloads), and [Ollama](https://ollama.com/download). Open PowerShell on Windows or Terminal on macOS/Linux. Run the commands from the `aisb_practice` folder after cloning it.

```sh
git clone https://github.com/ackumarsanjeev/aisb_practice.git
cd aisb_practice
```

If you already have the repo, open its folder in your terminal and skip the clone.

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS or Linux**

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The virtual environment keeps this project's Python packages together. For each `python ...` command below, Windows users should use `.\.venv\Scripts\python.exe ...`. On macOS or Linux, activate the environment again whenever you open a new terminal.

## Day 0 — Get a reply from Ollama

Open the Ollama app or run `ollama serve` in a separate terminal and leave it running. If it is already running, continue to the model download.

```sh
ollama pull llama3.2
ollama list
python day0-setup/test_ollama_setup.py
```

Wait for the model download to finish before running the Python script. The script lists your installed models, sends one chat request, and prints `Ollama chat check passed.` after a nonempty reply. The prompt asks for `OLLAMA_READY`. The model may phrase the reply differently.

The script defaults to `http://localhost:11434/v1` and uses an Ollama placeholder API key. If you already have a different chat model, copy its exact name from `ollama list` and set `OLLAMA_MODEL` in the same terminal. For a custom Ollama URL, set `OLLAMA_BASE_URL` to the OpenAI-compatible endpoint ending in `/v1`. See the [Ollama OpenAI compatibility guide](https://docs.ollama.com/api/openai-compatibility).

| Symptom | What to do |
| --- | --- |
| `ollama` is missing | Install Ollama and reopen your terminal. |
| Cannot list models or connection refused | Start Ollama and rerun the Python script. |
| No models installed | Run `ollama pull llama3.2` and wait for the download to finish. |
| Python reports a missing module | Install requirements with the same Python executable you use to run the scripts. |

The optional `python day0-setup/test.py` demo calls httpbin over the internet. You can skip it for the local Ollama check.

## Day 1.1 — Inspect text tokens and chat formatting

```sh
python 1.1-llm-internals/token_inspector.py
python 1.1-llm-internals/token_inspector.py "Hello, world!"
```

A token is a piece of text represented as a number. Compare the plain text token count with the chat token count. In the rendered chat template, look for the system and user role markers and the final assistant marker. The additional formatting accounts for the extra tokens.

The first run downloads tokenizer files from [Qwen's Hugging Face repository](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). This preview shows Qwen's chat format. Your Ollama model can use a different template. If the download fails, check your Hugging Face connection and rerun the command.

To check a complete tool exchange, start the visual lab server and open **Day 1.1 → Inspect a complete conversation**. Edit the JSON or the literal marker strings and run the checks. Use the same conversation with Qwen, SmolLM2, or Mistral to compare their templates, special tokens, and tool schema behavior. The first run for each tokenizer can download its tokenizer files.

After the token inspector, use the Day 1.1 walkthrough in the visual lab to compare chat templates and follow a tool call. Start with `python 1.1-llm-internals/llminternals.py --templates-only` to inspect the templates. For the full demo, keep Ollama running and install `llama3.2`.

```sh
python 1.1-llm-internals/llminternals.py
```

It downloads a separate SmolLM2 tokenizer for the template preview and uses fixed sample weather data. Look for the tool request, the result returned by Python, and the message count after each turn. If the model replies directly, it chose to skip the tool on that turn.

## Day 1.2 — Read next-token probabilities

```sh
python 1.2-logprobs/logprob_demo.py
```

The script converts example log probabilities to probabilities with `exp(logprob)`. The first candidate should come out near 60%. The three displayed candidates cover about 90% of the sample distribution. Try changing one logprob and see how the converted probability changes. This exercise uses fixed sample values and runs offline with Python alone.

## Day-by-day guide

| Day | Topic | Practice status |
| --- | --- | --- |
| 0 | Local Ollama setup | Run the setup and chat check above |
| 1 | Tokens, log probabilities, instruction priority, and boundaries around untrusted text | Sections 1.1 and 1.2 available |
| 2 | Coding agent permissions and monitoring | Upcoming |
| 3 | Inference safety and guardrails | Upcoming |
| 4 | AISF day | No scheduled bootcamp exercises |
| 5 | Training and data security | Upcoming |
| 6 | Model robustness and provenance | Upcoming |
| 7 | Infrastructure security and threat modeling | Upcoming |
