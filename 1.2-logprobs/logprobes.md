# Day 1.2.1 · Log probabilities with local Ollama

This worksheet adapts the [bootcamp exercise](https://github.com/ackumarsanjeev/aisb_sanjeev/tree/main/1.2-logprobs) to your installed `llama3.2:latest`. Copy both files into `aisb_practice/1.2-logprobs` on Windows. Run the commands from the practice repo root. The starter uses Python's standard library.

## 1. Inspect a real response

Start Ollama, then run:

```powershell
ollama --version
ollama list
python .\1.2-logprobs\ollama_logprobs_exercise.py --raw
```

The starter calls Ollama's native [chat API](https://docs.ollama.com/api/chat) at `127.0.0.1:11434`. It sends `logprobs=true`, `top_logprobs=3`, and `stream=false`. You can run `--raw` before implementing either TODO.

Find these fields in the response:

| Field | What to look for |
| --- | --- |
| `message.content` | The generated reply. |
| `logprobs[i].token` | The sampled token at position `i`. Check leading spaces. |
| `logprobs[i].logprob` | The sampled token's natural-log probability. |
| `logprobs[i].top_logprobs` | The reported alternatives for that position. |

If the request succeeds but omits logprobs, record the Ollama version, model name, and response fields. The running server or model may lack support. Continue with the synthetic fixture while diagnosing the live run. If Ollama returns an HTTP error, read the error body printed by the script.

## 2. Implement the two TODOs

1. **Parse the response.** Return a nested list of `(token, logprob)` tuples, one inner list per generated position. Keep the token strings exactly as supplied. Report missing or empty logprob data with `ValueError`.
2. **Recover probabilities.** Implement `probability()`. Find the inverse of the natural logarithm in Python's `math` module.

Run the offline checks, then try the live display:

```powershell
python .\1.2-logprobs\ollama_logprobs_exercise.py --check
python .\1.2-logprobs\ollama_logprobs_exercise.py
```

The offline checks adapt the bootcamp's shape and type assertions and add a deterministic sampled-token example. They should fail at the first unfinished TODO. Expect `All offline checks passed.` when both TODOs work.

## 3. Interpret what you see

- **Logits** are model scores before conversion to a probability distribution. **Logprobs** are natural logs of probabilities. A value closer to zero represents a higher probability.
- In the fixture, which token actually appeared at position 1? Which alternative was ranked first? Use `message.content` for the reply. The first alternative at every position can differ from the actual sampled token.
- Compare `--top-logprobs 1` and `--top-logprobs 5` using the same prompt. How much probability mass do the displayed alternatives cover? A top-k subset can sum to less than 100%.
- Run with `--temperature 0.2` and `--temperature 1.0`. Compare first-position candidates and replies across several runs. Later positions depend on earlier sampled tokens, so compare first-position results when the prompt is fixed.
- For the security discussion, explain what a client learns from the alternatives and their scores beyond the reply text. Decide which application roles need those scores and when you would omit or limit them.

## Done when

You can obtain or diagnose a raw local response, pass the offline checks, explain the difference between a sampled token and a ranked alternative, and interpret a probability without treating it as confidence that the answer is correct.
