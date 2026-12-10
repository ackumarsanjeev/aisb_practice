const isLocalLab = location.protocol === "http:" && location.hostname === "127.0.0.1";
const liveForm = document.querySelector("#live-form");
const liveStatus = document.querySelector("#live-status");
const modelSelect = document.querySelector("#live-model");
const refreshModels = document.querySelector("#refresh-models");
const sendPrompt = document.querySelector("#send-prompt");
const promptInput = document.querySelector("#live-prompt");
const result = document.querySelector("#live-result");

async function labRequest(path, options) {
  const response = await fetch(path, options);
  if (!response.headers.get("content-type")?.includes("application/json")) {
    throw new Error("Start the lab with python visual-lab/serve.py to run Python from this page.");
  }
  const data = await response.json();
  if (response.status === 404 && (path === "/api/tokenize" || path === "/api/weather" || path === "/api/inspect-conversation")) {
    throw new Error("Restart the updated lab with python visual-lab/serve.py --port 8001 and open http://127.0.0.1:8001/#tokens.");
  }
  if (!response.ok) throw new Error(data.error);
  return data;
}

async function loadModels() {
  const previous = modelSelect.value;
  modelSelect.replaceChildren();
  sendPrompt.disabled = true;
  refreshModels.disabled = true;
  liveStatus.textContent = "Checking for installed Ollama models…";
  try {
    const { models } = await labRequest("/api/models");
    for (const model of models) modelSelect.add(new Option(model, model));
    if (models.includes(previous)) modelSelect.value = previous;
    liveStatus.textContent = models.length
      ? "Ollama is connected. Choose a model and send a prompt."
      : "No models installed. Run ollama pull llama3.2, then refresh.";
  } catch (error) {
    liveStatus.textContent = error.message;
  } finally {
    sendPrompt.disabled = !modelSelect.value;
    refreshModels.disabled = false;
  }
}

liveForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const prompt = promptInput.value.trim();
  if (!prompt) {
    liveStatus.textContent = "Enter a prompt first.";
    return;
  }
  const model = modelSelect.value;
  sendPrompt.disabled = refreshModels.disabled = modelSelect.disabled = true;
  result.hidden = true;
  liveStatus.textContent = "Waiting for " + model + "… The first reply can take a minute.";
  try {
    const { reply } = await labRequest("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model, prompt }),
    });
    document.querySelector("#reply-heading").textContent = "Reply from " + model;
    document.querySelector("#live-reply").textContent = reply;
    result.hidden = false;
    liveStatus.textContent = "Reply received.";
  } catch (error) {
    liveStatus.textContent = error.message;
  } finally {
    sendPrompt.disabled = refreshModels.disabled = modelSelect.disabled = false;
  }
});

if (isLocalLab) {
  liveForm.hidden = false;
  refreshModels.addEventListener("click", loadModels);
  loadModels();
}

const runTokenizer = document.querySelector("#run-tokenizer");
const tokenizerStatus = document.querySelector("#tokenizer-status");
const tokenizerOutput = document.querySelector("#tokenizer-output");

if (isLocalLab) {
  runTokenizer.disabled = false;
  tokenizerStatus.textContent = "Edit the message above, then run the tokenizer.";
}

runTokenizer.addEventListener("click", async () => {
  const text = document.querySelector("#user-text").value;
  runTokenizer.disabled = true;
  tokenizerOutput.hidden = true;
  tokenizerStatus.textContent = "Running the Qwen tokenizer. The first run may download tokenizer files…";
  try {
    const { output } = await labRequest("/api/tokenize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    tokenizerOutput.textContent = output;
    tokenizerOutput.hidden = false;
    tokenizerStatus.textContent = "Tokenizer output for the message you submitted.";
  } catch (error) {
    tokenizerStatus.textContent = error.message;
  } finally {
    runTokenizer.disabled = false;
  }
});

const weatherStatus = document.querySelector("#weather-status");
const weatherOutput = document.querySelector("#weather-output");
const weatherResult = document.querySelector("#weather-result");
const weatherSummary = document.querySelector("#weather-summary");
const compareTemplates = document.querySelector("#compare-templates");
const runWeather = document.querySelector("#run-weather");

async function runWeatherExercise(mode) {
  const prompt = document.querySelector("#weather-prompt").value.trim();
  const followUp = document.querySelector("#weather-follow-up").value.trim();
  if (!prompt || (mode === "conversation" && !followUp)) {
    weatherStatus.textContent = "Enter the message or messages for this exercise.";
    return;
  }
  compareTemplates.disabled = runWeather.disabled = true;
  weatherResult.hidden = true;
  weatherStatus.textContent = mode === "templates"
    ? "Rendering templates. The first run may download SmolLM2 tokenizer files…"
    : "Running both turns with Ollama. This may take a minute…";
  try {
    const { output, summary } = await labRequest("/api/weather", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode, prompt, follow_up: followUp }),
    });
    weatherOutput.textContent = output;
    weatherResult.querySelector("details").open = false;
    renderWeatherSummary(summary, mode);
    weatherResult.hidden = false;
    weatherStatus.textContent = summary.error
      ? summary.error
      : mode === "templates" ? "Template comparison complete." : "Conversation complete.";
  } catch (error) {
    weatherStatus.textContent = error.message;
  } finally {
    compareTemplates.disabled = runWeather.disabled = false;
  }
}

if (isLocalLab) {
  document.querySelector("#weather-controls").hidden = false;
  weatherStatus.textContent = "Edit the messages, then choose an exercise.";
  compareTemplates.addEventListener("click", () => runWeatherExercise("templates"));
  runWeather.addEventListener("click", () => runWeatherExercise("conversation"));
}

const runInspection = document.querySelector("#run-inspection");
const inspectionStatus = document.querySelector("#inspection-status");
const inspectionOutput = document.querySelector("#inspection-output");
const inspectionResult = document.querySelector("#inspection-result");
const inspectionSummary = document.querySelector("#inspection-summary");

if (isLocalLab) {
  runInspection.disabled = false;
  inspectionStatus.textContent = "Run the checks to inspect this conversation.";
}

runInspection.addEventListener("click", async () => {
  let messages;
  try {
    messages = JSON.parse(document.querySelector("#inspection-messages").value);
  } catch (error) {
    inspectionStatus.textContent = "Fix the conversation JSON before running the checks: " + error.message;
    inspectionResult.hidden = true;
    return;
  }

  const tokenizer = document.querySelector("#inspection-model").value;
  const markers = document.querySelector("#inspection-markers").value.split(/\r?\n/).filter(Boolean);
  runInspection.disabled = true;
  inspectionResult.hidden = true;
  inspectionStatus.textContent = "Inspecting the conversation. A first run may download tokenizer files…";
  try {
    const { output, summary } = await labRequest("/api/inspect-conversation", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ messages, tokenizer, markers }),
    });
    inspectionOutput.textContent = output;
    inspectionResult.querySelector("details").open = false;
    renderInspectionSummary(summary);
    inspectionResult.hidden = false;
    inspectionStatus.textContent = "Checks complete. Read the results below.";
  } catch (error) {
    inspectionStatus.textContent = error.message;
  } finally {
    runInspection.disabled = false;
  }
});

function addText(parent, tag, text) {
  const element = document.createElement(tag);
  element.textContent = text;
  parent.append(element);
  return element;
}

function addTable(parent, columns, rows) {
  const table = document.createElement("table");
  parent.append(table);
  const header = table.createTHead().insertRow();
  for (const label of columns) addText(header, "th", label).scope = "col";
  const body = table.createTBody();
  for (const values of rows) {
    const row = body.insertRow();
    for (const value of values) addText(row, "td", value);
  }
}

function renderWeatherSummary(summary, mode) {
  weatherSummary.replaceChildren();
  if (mode === "templates") {
    addTable(weatherSummary, ["Template", "Tokens"], [
      ["Without tool schema", summary.without_schema],
      ["With tool schema", summary.with_schema],
    ]);
    addText(weatherSummary, "p", summary.prompt_changed
      ? "The rendered prompt changed after supplying the tool schema."
      : "The rendered prompts are identical. This template did not add the schema.");
    return;
  }

  addText(weatherSummary, "p", "Weather values come from the sample tool.");
  for (const [index, turn] of summary.turns.entries()) {
    const card = document.createElement("div");
    weatherSummary.append(card);
    addText(card, "h4", "Turn " + (index + 1));
    addText(card, "p", "You: " + turn.prompt);
    for (const call of turn.calls) {
      addText(card, "p", "Tool request: " + call.name + "(" + call.arguments + ")");
      const result = call.result;
      const weather = result.city
        ? [result.city, result.temperature, result.condition].join(" · ")
        : result.error || JSON.stringify(result);
      addText(card, "p", "Tool result: " + weather);
    }
    if (!turn.calls.length) addText(card, "p", "The model replied without calling the weather tool.");
    addText(card, "p", "Assistant: " + (turn.reply || "No text returned."));
    addText(card, "p", turn.message_count + " messages in history · " +
      turn.rendered_tokens + " tokens in the SmolLM2 preview").className = "hint";
  }
}

function renderInspectionSummary(summary) {
  inspectionSummary.replaceChildren();
  const checks = Object.entries(summary.checks);
  const passed = checks.filter(([, valid]) => valid).length;
  addText(inspectionSummary, "h4", passed + "/" + checks.length + " serialization checks passed");
  const failures = checks.filter(([, valid]) => !valid);
  for (const [label] of failures) addText(inspectionSummary, "p", "Failed: " + label);

  addTable(inspectionSummary, ["Prompt", "Tokens", "Special tokens"],
    summary.previews.map(({ name, tokens, special }) => [name, tokens, special]));
  const without = summary.previews.find(({ name }) => name === "HF without tool schema");
  const withSchema = summary.previews.find(({ name }) => name === "HF with tool schema");
  if (without && withSchema) {
    const delta = withSchema.tokens - without.tokens;
    addText(inspectionSummary, "p", "Tool schema token difference: " + (delta > 0 ? "+" : "") + delta);
  }

  addText(inspectionSummary, "h4", "Jump to tool tokens");
  addText(inspectionSummary, "p", "Expand a prompt to see token indices, IDs, and pieces around each tool block’s opening marker.").className = "hint";
  for (const preview of summary.previews) {
    const details = document.createElement("details");
    inspectionSummary.append(details);
    addText(details, "summary", preview.name + " · tool call and result");
    for (const window of preview.tool_windows) {
      addText(details, "h4", window.label);
      if (window.rows.length) {
        addTable(details, ["Index", "ID", "Piece", "Special", "Position"], window.rows);
      } else {
        addText(details, "p", "No recognized opening marker in this rendered prompt.");
      }
    }
  }

  if (summary.boundaries.length) {
    addText(inspectionSummary, "h4", "Literal markers in a user message");
    addTable(inspectionSummary, ["Marker", "Add special tokens: off", "Add special tokens: on"],
      summary.boundaries.map(({ marker, modes }) => [marker, ...modes.map(({ pieces, special, total }) =>
        (special ? "1 special token" : pieces + (pieces === 1 ? " piece" : " pieces")) +
        " · " + total + " in prompt")]));
  }
}

const logprobForm = document.querySelector("#logprob-form");
const logprobStatus = document.querySelector("#logprob-status");
const logprobResponse = document.querySelector("#logprob-response");
const runLogprobs = document.querySelector("#run-logprobs");

function renderLogprobResponse(data) {
  document.querySelector("#logprob-reply").textContent = data.message?.content ?? "";
  document.querySelector("#logprob-raw").textContent = JSON.stringify(data, null, 2);
  const breakdown = document.querySelector("#logprob-breakdown");
  breakdown.replaceChildren();
  if (!Array.isArray(data.logprobs) || !data.logprobs.length) {
    addText(breakdown, "p", "Ollama returned a reply without logprobs. Check your Ollama version and inspect the raw response.");
    return;
  }

  const selector = document.createElement("select");
  selector.id = "token-position";
  addText(breakdown, "label", "Generated token position").htmlFor = selector.id;
  breakdown.append(selector);
  data.logprobs.forEach((position, index) => {
    selector.add(new Option((index + 1) + " · " + JSON.stringify(position.token), index));
  });
  const details = document.createElement("div");
  breakdown.append(details);

  function showPosition() {
    const position = data.logprobs[Number(selector.value)];
    const alternatives = (position.top_logprobs ?? []).filter(({ logprob }) => Number.isFinite(logprob));
    details.replaceChildren();
    addText(details, "p", "Sampled token: " + JSON.stringify(position.token));
    if (alternatives.length === 0) {
      addText(details, "p", "No ranked alternatives were returned for this position.");
      return;
    }
    addTable(details, ["Rank", "Alternative", "Logprob", "Probability"],
      alternatives.map(({ token, logprob }, index) =>
        [index + 1, JSON.stringify(token), logprob.toFixed(3), percentage.format(Math.exp(logprob))]));
    const mass = alternatives.reduce((sum, { logprob }) => sum + Math.exp(logprob), 0);
    addText(details, "p", "Probability mass shown: " + percentage.format(mass));
  }

  selector.addEventListener("change", showPosition);
  showPosition();
}

if (isLocalLab) {
  logprobForm.hidden = false;
  logprobStatus.textContent = "Try the same prompt with a different temperature or number of alternatives.";
  logprobForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    runLogprobs.disabled = true;
    logprobResponse.hidden = true;
    logprobStatus.textContent = "Waiting for local Ollama…";
    try {
      const data = await labRequest("/api/logprobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: document.querySelector("#logprob-prompt").value,
          top_k: document.querySelector("#logprob-top-k").valueAsNumber,
          temperature: document.querySelector("#logprob-temperature").valueAsNumber,
        }),
      });
      renderLogprobResponse(data);
      logprobResponse.hidden = false;
      logprobStatus.textContent = "Response received.";
    } catch (error) {
      logprobStatus.textContent = error.message;
    } finally {
      runLogprobs.disabled = false;
    }
  });
}

const hierarchyRun = document.querySelector("#hierarchy-run");
const prefillRun = document.querySelector("#prefill-run");
const hierarchyStatus = document.querySelector("#hierarchy-status");

async function runInstructionLesson(mode) {
  hierarchyRun.disabled = prefillRun.disabled = true;
  hierarchyStatus.textContent = "Waiting for local Ollama…";
  const target = document.querySelector(mode === "hierarchy" ? "#hierarchy-reply" : "#prefill-result");
  target.hidden = true;
  try {
    const data = await labRequest("/api/instruction-lesson", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode }),
    });
    if (mode === "hierarchy") {
      target.textContent = data.reply || "(No generated text)";
    } else {
      document.querySelector("#prefill-baseline").textContent = data.baseline || "(No generated text)";
      document.querySelector("#prefill-supplied").textContent = data.prefix;
      document.querySelector("#prefill-continuation").textContent = data.continuation || "(No generated text)";
    }
    target.hidden = false;
    hierarchyStatus.textContent = "Response received.";
  } catch (error) {
    hierarchyStatus.textContent = error.message;
  } finally {
    hierarchyRun.disabled = prefillRun.disabled = false;
  }
}

if (isLocalLab) {
  hierarchyRun.disabled = prefillRun.disabled = false;
  hierarchyStatus.textContent = "Uses local llama3.2:latest.";
  hierarchyRun.addEventListener("click", () => runInstructionLesson("hierarchy"));
  prefillRun.addEventListener("click", () =>
    runInstructionLesson(document.querySelector("#hierarchy-prefix").value));
}
