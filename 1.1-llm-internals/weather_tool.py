
"""
OLLAMA TOOL CALLING DEMONSTRATION

The LLM decides when to call get_weather().
Python executes the function.
The result is sent back to the LLM for a final answer.
"""

import json

from openai import OpenAI
from weather_tool import get_weather


# -------------------------------------------------------------
# STEP 1: Connect to Ollama
# -------------------------------------------------------------

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)

MODEL = "llama3.2:latest"


# -------------------------------------------------------------
# STEP 2: Define the tool schema
# -------------------------------------------------------------
# This describes the function to the LLM.
#
# IMPORTANT:
# This does not execute the function.
# It only tells the LLM which tool is available and how
# to request it.

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": (
                "Get actual current weather information "
                "for a city using Open-Meteo."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "Name of the city"
                    }
                },
                "required": ["city"]
            }
        }
    }
]


# -------------------------------------------------------------
# STEP 3: Execute the requested Python function
# -------------------------------------------------------------

def execute_tool(tool_call):

    function_name = tool_call.function.name

    # Convert JSON arguments into a Python dictionary.
    arguments = json.loads(
        tool_call.function.arguments
    )

    print("\n[TOOL EXECUTION]")
    print("Function:", function_name)
    print("Arguments:", arguments)

    # Only execute tools explicitly registered here.
    if function_name == "get_weather":

        result = get_weather(
            arguments["city"]
        )

        return result

    raise ValueError(
        f"Unknown tool: {function_name}"
    )


# -------------------------------------------------------------
# STEP 4: Complete the tool-calling conversation
# -------------------------------------------------------------

def ask_weather_assistant(question):

    messages = [
        {
            "role": "system",
            "content": (
                "You are a helpful weather assistant. "
                "Use the get_weather tool to retrieve "
                "actual weather information. "
                "Never invent weather values. "
                "Clearly explain the returned weather data."
            )
        },
        {
            "role": "user",
            "content": question
        }
    ]

    print("\n[USER]")
    print(question)

    # First LLM request: decide whether a tool is needed.
    response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        tools=TOOLS,
        temperature=0
    )

    assistant_message = response.choices[0].message

    # No tool requested: return the normal response.
    if not assistant_message.tool_calls:

        return assistant_message.content or ""

    # Preserve the assistant's tool-call message.
    messages.append(
        assistant_message.model_dump(exclude_none=True)
    )

    # Execute every requested tool call.
    for tool_call in assistant_message.tool_calls:

        try:
            result = execute_tool(tool_call)

        except Exception as error:
            result = {
                "error": str(error)
            }

        print("\n[TOOL RESULT]")
        print(json.dumps(result, indent=2))

        # Send the actual function result back to the LLM.
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": json.dumps(result)
        })

    # Second LLM request: generate a human-readable answer.
    final_response = client.chat.completions.create(
        model=MODEL,
        messages=messages,
        temperature=0
    )

    return final_response.choices[0].message.content or ""


# -------------------------------------------------------------
# STEP 5: Run the application
# -------------------------------------------------------------

if __name__ == "__main__":

    print("=" * 65)
    print("LLM + OPEN-METEO WEATHER ASSISTANT")
    print("=" * 65)

    question = "What's the current weather in Bangalore?"

    try:
        answer = ask_weather_assistant(question)

        print("\n[FINAL ASSISTANT RESPONSE]")
        print("-" * 65)
        print(answer)

    except Exception as error:
        print("\n[APPLICATION ERROR]")
        print(error)
