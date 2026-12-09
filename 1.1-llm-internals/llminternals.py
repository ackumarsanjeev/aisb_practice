"""Day 1.1 exercises for chat templates, tool calls, and conversation history."""

import argparse
import difflib
import io
from contextlib import redirect_stdout
import json
import re
import sys
from copy import deepcopy
from typing import Any
from openai import OpenAI
from transformers import AutoTokenizer


# =============================================================================
# SECTION 1: CONFIGURATION & TOOL DEFINITIONS
# =============================================================================
# In real applications, we give the LLM a structured schema ("tools") describing
# functions our Python code can execute. The LLM does NOT run code itself—it
# outputs a structured tool call request, and our application executes it.

MODEL_NAME = "HuggingFaceTB/SmolLM2-1.7B-Instruct"
INSPECTION_MODELS = {
    "smollm": MODEL_NAME,
    "qwen": "Qwen/Qwen2.5-0.5B-Instruct",
    "mistral": "mistralai/Mistral-7B-Instruct-v0.3",
}
ROLE_ORDER = ["system", "user", "assistant", "tool", "assistant"]
OLLAMA_MODEL = "llama3.2:latest"
OLLAMA_BASE_URL = "http://localhost:11434/v1"

WEATHER_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather and temperature for a given city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "City name, e.g. 'Bengaluru' or 'Tokyo'",
                    },
                    "unit": {
                        "type": "string",
                        "enum": ["celsius", "fahrenheit"],
                        "description": "Temperature unit preference.",
                    },
                },
                "required": ["city"],
            },
        },
    }
]


def execute_get_weather(city: str, unit: str = "celsius") -> dict[str, Any]:
    """
    Simulated local tool/function that Python executes when requested by the LLM.
    In production, this could call a real weather API, database, or internal service.
    """
    mock_db = {
        "bengaluru": {"temp_c": 26, "condition": "Partly cloudy with a pleasant breeze"},
        "bangalore": {"temp_c": 26, "condition": "Partly cloudy with a pleasant breeze"},
        "tokyo": {"temp_c": 14, "condition": "Clear skies"},
        "new york": {"temp_c": 8, "condition": "Crisp and sunny"},
    }
    key = city.strip().lower()
    data = mock_db.get(key, {"temp_c": 22, "condition": "Mild weather"})

    temp_c = data["temp_c"]
    if unit == "fahrenheit":
        temp_val = round((temp_c * 9 / 5) + 32, 1)
        temp_str = f"{temp_val}°F"
    else:
        temp_str = f"{temp_c}°C"

    return {
        "city": city,
        "temperature": temp_str,
        "condition": data["condition"],
    }


# Map tool names to actual Python callables for safe dispatch
TOOL_REGISTRY = {
    "get_weather": execute_get_weather,
}


# =============================================================================
# SECTION 2: CHAT TEMPLATE INSPECTION (TEXT vs TOKEN IDS)
# =============================================================================
# Yesterday we wrote a toy ChatML serializer by hand. Today we inspect what
# `apply_chat_template()` actually produces when given messages AND tool schemas.

def load_tokenizer(model_name: str = MODEL_NAME) -> AutoTokenizer:
    """Load the Hugging Face tokenizer for inspecting templates and token IDs."""
    print("\n[INFO] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    print(f"[INFO] Tokenizer loaded: {model_name}")
    return tokenizer


def inspect_rendered_template(
    messages: list[dict[str, Any]],
    tokenizer: AutoTokenizer,
    tools: list[dict[str, Any]] | None = None,
) -> tuple[str, list[int]]:
    """
    Render messages (and optional tools) using the tokenizer's chat template,
    then convert the rendered prompt into token IDs.
    """
    template_kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    if tools is not None:
        template_kwargs["tools"] = tools

    try:
        rendered_prompt = tokenizer.apply_chat_template(messages, **template_kwargs)
    except Exception as exc:
        # Fallback if a tokenizer template does not support `tools` directly
        print(f"[WARN] apply_chat_template with tools fell back: {exc}")
        rendered_prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    token_ids = tokenizer.encode(rendered_prompt, add_special_tokens=False)
    return rendered_prompt, token_ids


def print_template_summary(
    label: str,
    rendered_prompt: str,
    token_ids: list[int],
    tokenizer: AutoTokenizer,
) -> None:
    """Print a clear breakdown of template length, token count, and special tokens."""
    control_ids = set(tokenizer.all_special_ids) | set(tokenizer.added_tokens_encoder.values())
    special_hits = [
        (idx, tid, tokenizer.convert_ids_to_tokens(tid))
        for idx, tid in enumerate(token_ids)
        if tid in control_ids
    ]

    print("\n" + "=" * 75)
    print(f"TEMPLATE & TOKEN SUMMARY: {label}")
    print("=" * 75)
    print(f"Character length : {len(rendered_prompt)}")
    print(f"Total tokens     : {len(token_ids)}")
    print(f"Special tokens   : {len(special_hits)}")
    if special_hits:
        preview = ", ".join(f"#{idx}:{tok}({tid})" for idx, tid, tok in special_hits[:8])
        print(f"First controls   : {preview}")

    print("\n--- Rendered prompt ---")
    print(rendered_prompt)
    print("=" * 75)


# =============================================================================
# SECTION 3: OLLAMA CLIENT & MULTI-TURN TOOL-CALLING LOOP
# =============================================================================
# A real tool-calling turn has up to 4 steps:
#   1. Send user messages + `tools` schema to the model.
#   2. Check if `response.choices[0].message.tool_calls` is non-empty.
#   3. Append the assistant's tool_call message, run the Python function,
#      and append a `role="tool"` message with the matching `tool_call_id`.
#   4. Send the updated conversation back to the model for the final answer.

def create_ollama_client(base_url: str = OLLAMA_BASE_URL) -> OpenAI:
    """Create an OpenAI-compatible client pointing to local Ollama."""
    return OpenAI(base_url=base_url, api_key="ollama", timeout=35, max_retries=0)


def run_tool_calling_turn(
    client: OpenAI,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    model: str = OLLAMA_MODEL,
) -> tuple[str, list[dict[str, Any]]]:
    """
    Execute a single user turn with tool support and return:
      (final_assistant_text, updated_messages_history)
    """
    working_messages = list(messages)

    # Step 1: Ask the model, providing available tool schemas
    first_response = client.chat.completions.create(
        model=model,
        messages=working_messages,
        tools=tools,
        temperature=0.0,
    )
    assistant_msg = first_response.choices[0].message
    tool_calls = assistant_msg.tool_calls or []

    # Step 2: If no tool call was requested, we already have the final reply
    if not tool_calls:
        final_text = (assistant_msg.content or "").strip()
        working_messages.append({"role": "assistant", "content": final_text})
        return final_text, working_messages

    # Step 3: Record the assistant's tool call request in conversation history
    serialized_tool_calls = [
        {
            "id": tc.id,
            "type": "function",
            "function": {
                "name": tc.function.name,
                "arguments": tc.function.arguments,
            },
        }
        for tc in tool_calls
    ]
    working_messages.append(
        {
            "role": "assistant",
            "content": assistant_msg.content,
            "tool_calls": serialized_tool_calls,
        }
    )

    # Execute each requested tool locally and append `role="tool"` results
    for tc in tool_calls:
        fn_name = tc.function.name
        raw_args = tc.function.arguments or "{}"
        try:
            parsed_args = json.loads(raw_args)
        except json.JSONDecodeError:
            parsed_args = None

        print(f"  [TOOL CALL] {fn_name}(id={tc.id}) with args={parsed_args}")

        handler = TOOL_REGISTRY.get(fn_name)
        if handler is None:
            tool_output = {"error": f"Unknown tool '{fn_name}'"}
        elif (
            not isinstance(parsed_args, dict)
            or not isinstance(parsed_args.get("city"), str)
            or not parsed_args["city"].strip()
            or parsed_args.get("unit", "celsius") not in ("celsius", "fahrenheit")
            or parsed_args.keys() - {"city", "unit"}
        ):
            tool_output = {"error": "Expected a city and an optional celsius or fahrenheit unit."}
        else:
            tool_output = handler(**parsed_args)

        print(f"  [TOOL RESULT] {tool_output}")

        working_messages.append(
            {
                "role": "tool",
                "tool_call_id": tc.id,
                "content": json.dumps(tool_output),
            }
        )

    # Step 4: Send conversation + tool outputs back so model writes final answer
    second_response = client.chat.completions.create(
        model=model,
        messages=working_messages,
        tools=tools,
        temperature=0.0,
    )
    final_text = (second_response.choices[0].message.content or "").strip()
    working_messages.append({"role": "assistant", "content": final_text})
    return final_text, working_messages


# =============================================================================
# SECTION 4: DEMONSTRATIONS
# =============================================================================

def serialize_conversation_chatml(messages: list[dict]) -> str:
    """Render the bootcamp's ChatML exercise format without a generation prompt."""
    parts = []
    for message in messages:
        role = message["role"]
        content = message.get("content") or ""
        if role == "assistant" and message.get("tool_calls"):
            content = json.dumps(message["tool_calls"], indent=2, ensure_ascii=False)
        elif role == "tool":
            role = f'tool(tool_call_id={message["tool_call_id"]})'
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    return "".join(parts)


def serialization_checks(messages, rendered):
    """Check role order, the JSON array, the linked tool result, and the final text."""
    _, _, request, result, reply = messages
    calls = request["tool_calls"]
    tool_tag = f'<|im_start|>tool(tool_call_id={result["tool_call_id"]})'
    tags = ["<|im_start|>system", "<|im_start|>user", "<|im_start|>assistant", tool_tag]
    positions = [rendered.find(tag) for tag in tags]
    match = re.search(r"<\|im_start\|>assistant\n(\[.*?\])<\|im_end\|>", rendered, re.DOTALL)
    return {
        "System, user, assistant request, and tool result appear in order": (
            positions[0] >= 0 and all(a < b for a, b in zip(positions, positions[1:]))
        ),
        "Every message has a closing marker": rendered.count("<|im_end|>") >= len(messages),
        "Assistant tool calls round-trip as one JSON array": bool(match and json.loads(match[1]) == calls),
        "Tool response ID matches a preceding assistant call": (
            rendered.count(tool_tag) >= 1
            and any(call["id"] == result["tool_call_id"] for call in calls)
        ),
        "Final assistant text appears in a closed assistant block": rendered.endswith(
            f'<|im_start|>assistant\n{reply["content"]}<|im_end|>\n'
        ),
    }


def inspect_messages(messages):
    if not isinstance(messages, list) or any(not isinstance(message, dict) for message in messages):
        raise ValueError("Messages must be a JSON array of objects.")
    if [message.get("role") for message in messages] != ROLE_ORDER:
        raise ValueError("Use five messages in order: system, user, assistant request, tool result, assistant reply.")
    for index, message in enumerate(messages):
        if index != 2 and not isinstance(message.get("content"), str):
            raise ValueError("Supply string content for the system, user, tool result, and final assistant messages.")
    calls = messages[2].get("tool_calls")
    if not isinstance(calls, list) or not calls or len(calls) > 10:
        raise ValueError("Include one to ten entries in the assistant's tool_calls array.")
    ids = [messages[3].get("tool_call_id")]
    for call in calls:
        if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
            raise ValueError("Each call needs an id and a function object.")
        ids.append(call.get("id"))
        function = call["function"]
        if not isinstance(function.get("name"), str):
            raise ValueError("Each function needs a name.")
        try:
            arguments = function.get("arguments")
            decoded = json.loads(arguments) if isinstance(arguments, str) else arguments
        except ValueError:
            decoded = None
        if not isinstance(decoded, dict):
            raise ValueError("Function arguments must be a JSON object or a string containing one.")
    if any(not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", value) for value in ids):
        raise ValueError("Use call IDs of 1–64 letters, digits, underscores, or hyphens.")
    if len(set(ids[1:])) != len(ids[1:]):
        raise ValueError("Give each assistant tool call a unique ID.")


def print_token_rows(tokenizer, ids, positions, special_ids):
    print("Index  ID      Piece  Special")
    for index in positions:
        token_id = ids[index]
        piece = tokenizer.convert_ids_to_tokens(token_id)
        print(f"{index:5}  {token_id:6}  {piece!r}  {'yes' if token_id in special_ids else 'no'}")


def tool_token_windows(tokenizer, rendered, special_ids):
    """Locate recognizable tool blocks and show their boundary tokens in context."""
    patterns = {
        "Assistant tool call": (
            r"<\|im_start\|>assistant\n(?:\[|<tool_call>)",
            r"\[TOOL_CALLS\]",
        ),
        "Tool result": (
            r"<\|im_start\|>tool\(tool_call_id=[^)\n]+\)",
            r"<\|im_start\|>user\n<tool_response>",
            r"\[TOOL_RESULTS\]",
        ),
    }
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = encoded["input_ids"], encoded["offset_mapping"]
    windows = []
    for label, markers in patterns.items():
        match = re.search("|".join(markers), rendered)
        rows = []
        if match:
            # A bounded window keeps the opening marker and nearby payload visible.
            overlapping = [
                index for index, (left, right) in enumerate(offsets)
                if left < match.end() and right > match.start() and left < right
            ]
            if overlapping:
                start = max(0, overlapping[0] - 3)
                stop = min(len(ids), overlapping[-1] + 17)
                for index in range(start, stop):
                    token_id = ids[index]
                    rows.append([
                        index, token_id, repr(tokenizer.convert_ids_to_tokens(token_id)),
                        "Yes" if token_id in special_ids else "No",
                        "Opening marker" if index in overlapping else "",
                    ])
        windows.append({"label": label, "rows": rows})
    return windows


def inspect_conversation(data):
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object.")
    messages = data.get("messages")
    inspect_messages(messages)
    model_key = data.get("tokenizer")
    model = INSPECTION_MODELS.get(model_key) if isinstance(model_key, str) else None
    if model is None:
        raise ValueError("Choose SmolLM2, Qwen, or Mistral.")
    markers = data.get("markers")
    if not isinstance(markers, list) or len(markers) > 8 or any(
        not isinstance(marker, str) or not 0 < len(marker) <= 80 or "\n" in marker
        for marker in markers
    ):
        raise ValueError("Enter up to eight marker strings, each at most 80 characters.")

    manual = serialize_conversation_chatml(messages)
    checks = serialization_checks(messages, manual)
    print("SERIALIZATION CHECKS")
    for name, passed in checks.items():
        print(f"[{'PASS' if passed else 'FAIL'}] {name}")
    print(f"\nTokenizer: {model}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model)
    special_ids = set(tokenizer.all_special_ids)
    special_ids.update(
        token_id for token_id, token in tokenizer.added_tokens_decoder.items() if token.special
    )

    # Hugging Face tool templates generally expect argument objects.
    template_messages = deepcopy(messages)
    for call in template_messages[2]["tool_calls"]:
        if isinstance(call["function"]["arguments"], str):
            call["function"]["arguments"] = json.loads(call["function"]["arguments"])

    variants = {"Manual ChatML": manual}
    for name, options in (("HF without tool schema", {}), ("HF with tool schema", {"tools": WEATHER_TOOLS})):
        try:
            variants[name] = tokenizer.apply_chat_template(
                template_messages, tokenize=False, add_generation_prompt=False, **options
            )
        except Exception as error:
            print(f"\n{name} could not render these messages: {error}")

    previews = []
    for name, rendered in variants.items():
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        print(f"\n{name.upper()} · {len(ids)} TOKENS · {sum(i in special_ids for i in ids)} SPECIAL")
        print(rendered)
        previews.append({
            "name": name,
            "tokens": len(ids),
            "special": sum(i in special_ids for i in ids),
            "tool_windows": tool_token_windows(tokenizer, rendered, special_ids),
        })
        if len(ids) <= 120:
            print_token_rows(tokenizer, ids, range(len(ids)), special_ids)
        else:
            print_token_rows(tokenizer, ids, range(60), special_ids)
            print(f"… {len(ids) - 120} middle rows omitted …")
            print_token_rows(tokenizer, ids, range(len(ids) - 60, len(ids)), special_ids)

    no_tools, with_tools = variants.get("HF without tool schema"), variants.get("HF with tool schema")
    if no_tools is not None and with_tools is not None:
        print("\nSCHEMA DIFFERENCE IN THE HF PROMPT")
        if no_tools == with_tools:
            print("Both rendered prompts are identical. The tool schema did not change this template.")
        else:
            print("".join(difflib.unified_diff(
                no_tools.splitlines(keepends=True), with_tools.splitlines(keepends=True),
                fromfile="without tools", tofile="with tools",
            )))
    if no_tools is not None:
        print("\nMANUAL VS HF STRUCTURE")
        diff = "".join(difflib.unified_diff(
            manual.splitlines(keepends=True), no_tools.splitlines(keepends=True),
            fromfile="manual", tofile="HF without tool schema",
        ))
        print(diff or "Both rendered prompts are identical.")

    print("\nUSER-MESSAGE BOUNDARY CHECKS")
    print("Each marker is placed inside a fixed user message and rendered through the HF template.\n    The rows show tokens overlapping only the literal marker. False is the usual setting for an already rendered prompt.")
    boundaries = []
    for marker in markers:
        modes = []
        prefix = "Marker sample: "
        content = prefix + marker + " (end of sample)"
        rendered_user = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=False
        )
        content_start = rendered_user.find(content)
        if content_start < 0:
            print(f"\nThe template transformed the user text. Inspecting the original user message for {marker!r}.")
            rendered_user, content_start = content, 0
        for add_special in (False, True):
            encoded = tokenizer(rendered_user, add_special_tokens=add_special, return_offsets_mapping=True)
            ids = encoded["input_ids"]
            offsets = encoded["offset_mapping"]
            start = content_start + len(prefix)
            end = start + len(marker)
            positions = [i for i, (left, right) in enumerate(offsets) if left < end and right > start and left < right]
            is_single_special = len(positions) == 1 and ids[positions[0]] in special_ids
            label = "single special token" if is_single_special else "not a single special token"
            print(f"\n{marker!r} · add_special_tokens={add_special} · {label}")
            print(f"Total rendered tokens: {len(ids)}")
            print_token_rows(tokenizer, ids, positions, special_ids)
            modes.append({"pieces": len(positions), "special": is_single_special, "total": len(ids)})
        boundaries.append({"marker": marker, "modes": modes})
    return {"checks": checks, "previews": previews, "boundaries": boundaries}


def demonstrate_chat_templates(tokenizer: AutoTokenizer, prompt: str) -> dict:
    """Compare rendering a conversation without tools vs with tool definitions."""
    print("\n" + "=" * 75)
    print("[1] CHAT TEMPLATE INSPECTION (WITHOUT vs WITH TOOLS)")
    print("=" * 75)

    messages = [
        {"role": "system", "content": "You are a concise weather assistant."},
        {"role": "user", "content": prompt},
    ]

    print("\nManual ChatML example:")
    print(serialize_conversation_chatml(messages))

    prompt_no_tools, ids_no_tools = inspect_rendered_template(
        messages, tokenizer, tools=None
    )
    print_template_summary("Messages Only", prompt_no_tools, ids_no_tools, tokenizer)

    prompt_with_tools, ids_with_tools = inspect_rendered_template(
        messages, tokenizer, tools=WEATHER_TOOLS
    )
    print_template_summary(
        "Messages + Tool Schema", prompt_with_tools, ids_with_tools, tokenizer
    )

    added_tokens = len(ids_with_tools) - len(ids_no_tools)
    print(f"\nToken count difference after supplying the tool schema: {added_tokens:+d}")
    return {"without_schema": len(ids_no_tools), "with_schema": len(ids_with_tools),
            "prompt_changed": prompt_no_tools != prompt_with_tools}


def demonstrate_live_tool_loop(tokenizer: AutoTokenizer, prompt: str, follow_up: str) -> dict:
    """Run a live multi-turn conversation with Ollama and track context growth."""
    print("\n" + "=" * 75)
    print("[2] LIVE MULTI-TURN TOOL CALLING WITH OLLAMA")
    print("=" * 75)

    client = create_ollama_client()
    conversation: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": "You are a helpful assistant. Use get_weather for weather questions and label its data as sample weather.",
        }
    ]

    turns = []
    user_turns = [prompt, follow_up]

    for turn_num, user_prompt in enumerate(user_turns, start=1):
        print(f"\n--- Turn {turn_num} ---")
        print(f"User: {user_prompt}")
        conversation.append({"role": "user", "content": user_prompt})

        previous_length = len(conversation)
        try:
            reply, conversation = run_tool_calling_turn(
                client=client,
                messages=conversation,
                tools=WEATHER_TOOLS,
                model=OLLAMA_MODEL,
            )
            print(f"Assistant: {reply}")

            # Measure how many tokens the full conversation takes in the tokenizer
            _, turn_token_ids = inspect_rendered_template(
                conversation, tokenizer, tools=None
            )
            print(
                f"[CONTEXT STATS] Messages in history: {len(conversation)} | "
                f"Rendered tokens: {len(turn_token_ids)}"
            )
            calls = {}
            for message in conversation[previous_length:]:
                for call in message.get("tool_calls", []):
                    calls[call["id"]] = {"name": call["function"]["name"],
                                         "arguments": call["function"]["arguments"]}
                if message["role"] == "tool":
                    calls[message["tool_call_id"]]["result"] = json.loads(message["content"])
            turns.append({"prompt": user_prompt, "reply": reply, "calls": list(calls.values()),
                          "message_count": len(conversation), "rendered_tokens": len(turn_token_ids)})
        except Exception as exc:
            print("[ERROR] Could not complete Ollama tool-calling test.")
            print(f"Details: {exc}")
            print("Make sure `ollama serve` is running and `llama3.2` is pulled.")
            return {"turns": turns, "error": "Could not complete the Ollama conversation. Open the detailed Python output and check that Ollama is running."}
    return {"turns": turns}


# =============================================================================
# SECTION 5: MAIN PROGRAM
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect-json", action="store_true", help="Inspect an exercise supplied as JSON on stdin.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--templates-only", action="store_true", help="Skip the live Ollama conversation.")
    mode.add_argument("--conversation-only", action="store_true", help="Skip the standalone template comparison.")
    parser.add_argument("--json-output", action="store_true", help="Return structured lab results.")
    parser.add_argument("--prompt", default="What is the weather in Bengaluru?")
    parser.add_argument(
        "--follow-up",
        default="How about Tokyo in Fahrenheit? Also remind me which city I asked about first.",
    )
    args = parser.parse_args()
    if not args.json_output:
        run_exercise(args)
        return

    log = io.StringIO()
    with redirect_stdout(log):
        summary = run_exercise(args)
    print(json.dumps({"output": log.getvalue().rstrip(), "summary": summary}))


def run_exercise(args):
    if args.inspect_json:
        try:
            return inspect_conversation(json.load(sys.stdin))
        except (ValueError, OSError) as error:
            raise SystemExit(str(error)) from None

    tokenizer = load_tokenizer(MODEL_NAME)
    summary = {}
    if not args.conversation_only:
        summary.update(demonstrate_chat_templates(tokenizer, args.prompt))
    if not args.templates_only:
        summary.update(demonstrate_live_tool_loop(tokenizer, args.prompt, args.follow_up))
    return summary


if __name__ == "__main__":
    main()
