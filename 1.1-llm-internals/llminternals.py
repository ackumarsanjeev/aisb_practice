"""Day 1.1 exercises for chat templates, tool calls, and conversation history."""

import argparse
import json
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
    """
    Serialize messages (including tool_calls and tool responses) into ChatML text..
    """
    parts: list[str] = []
    for message in messages:
        role = message["role"]
        if role == "tool":
            tool_call_id = message.get("tool_call_id", "")
            content = message.get("content", "")
            parts.append(f"<|im_start|>tool(tool_call_id={tool_call_id})\n{content}<|im_end|>\n")
        elif role == "assistant" and message.get("tool_calls"):
            parts.append("<|im_start|>assistant\n")
            for tool_call in message["tool_calls"]:
                tool_json = json.dumps(tool_call)
                parts.append(f"<|tool_call|>{tool_json}<|end_tool_call|>\n")
            parts.append("<|im_end|>\n")
        else:
            content = message.get("content", "")
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    return "".join(parts)


def demonstrate_chat_templates(tokenizer: AutoTokenizer, prompt: str) -> None:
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


def demonstrate_live_tool_loop(tokenizer: AutoTokenizer, prompt: str, follow_up: str) -> None:
    """Run a live multi-turn conversation with Ollama and track context growth."""
    print("\n" + "=" * 75)
    print("[2] LIVE MULTI-TURN TOOL CALLING WITH OLLAMA")
    print("=" * 75)

    client = create_ollama_client()
    conversation: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": "You are a helpful assistant. Use the get_weather tool whenever asked about weather.",
        }
    ]

    user_turns = [prompt, follow_up]

    for turn_num, user_prompt in enumerate(user_turns, start=1):
        print(f"\n--- Turn {turn_num} ---")
        print(f"User: {user_prompt}")
        conversation.append({"role": "user", "content": user_prompt})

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
        except Exception as exc:
            print("[ERROR] Could not complete Ollama tool-calling test.")
            print(f"Details: {exc}")
            print("Make sure `ollama serve` is running and `llama3.2` is pulled.")
            return


# =============================================================================
# SECTION 5: MAIN PROGRAM
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--templates-only", action="store_true", help="Skip the live Ollama conversation.")
    parser.add_argument("--prompt", default="What is the weather in Bengaluru?")
    parser.add_argument(
        "--follow-up",
        default="How about Tokyo in Fahrenheit? Also remind me which city I asked about first.",
    )
    args = parser.parse_args()

    tokenizer = load_tokenizer(MODEL_NAME)
    demonstrate_chat_templates(tokenizer, args.prompt)
    if not args.templates_only:
        demonstrate_live_tool_loop(tokenizer, args.prompt, args.follow_up)


if __name__ == "__main__":
    main()
