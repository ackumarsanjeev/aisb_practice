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

if (location.origin === "http://127.0.0.1:8000") {
  liveForm.hidden = false;
  refreshModels.addEventListener("click", loadModels);
  loadModels();
}

const runTokenizer = document.querySelector("#run-tokenizer");
const tokenizerStatus = document.querySelector("#tokenizer-status");
const tokenizerOutput = document.querySelector("#tokenizer-output");

if (location.origin === "http://127.0.0.1:8000") {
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
