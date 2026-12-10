# AISB Practice Lab Backlog

Use this file to capture ideas for later. Add each idea as a new entry with a lesson, status, and a concrete outcome. Update the status as work progresses.

| Idea | Lesson | Status |
| --- | --- | --- |
| [Model integrity and tool monitoring](#model-integrity-and-tool-monitoring) | Day 1.1 | Planned |
| [Logprob exposure and misuse](#logprob-exposure-and-misuse) | Day 1.2 | Planned |

## Model integrity and tool monitoring

Practice detecting a template-only change, enforcing an integrity check, and verifying that the weather assistant still works with the approved configuration. Connect the exercise to [Inference-Time Backdoors via Chat Templates](https://arxiv.org/abs/2602.04653).

- [ ] Record a reviewed model digest and template hash as the approved baseline. Show both checks in the visual lab.
- [ ] Use an audit-only fixture with the same recorded weights digest and a harmless template edit. Show **Weights match** and **Template changed** side by side. Keep the fixture separate from the installed Ollama model.
- [ ] Log integrity decisions and tool allow/deny outcomes. Include model identity, operation, decision, and reason. Leave raw prompts out of the log.
- [ ] Demonstrate that the app blocks inference after a template mismatch and rejects a mock request for an unregistered tool.
- [ ] Restore the approved fixture and rerun the Bengaluru → Tokyo weather exercise to confirm the normal workflow still succeeds.

## Logprob exposure and misuse

Explore the question **How can logprobs be misused by an attacker?** Explain how ranked alternatives can reveal changes hidden by the sampled reply and provide a signal for prompt optimization, model imitation, or fingerprinting.

- [ ] Create a benign example with two weather or color prompts that can return the same visible reply while showing different top-k probabilities at the first token. Use a clearly labeled fixture if live sampling makes the comparison hard to reproduce.
- [ ] Show the reply-only view next to the top-k table and explain what additional information each score exposes.
- [ ] Test an access policy that returns reply text to regular users and includes logprobs only in an authorized debugging view.
