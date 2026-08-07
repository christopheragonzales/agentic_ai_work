import json
import os

from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

MODEL_NAME = "gemini-3.1-flash-lite"

SYSTEM_INSTRUCTION = """
You are an AI agent.

You may choose one of these actions:

1. list_files
   - Use this when you need to know what files are available.
   - Takes no arguments.

2. read_file
   - Use this when you need to read a specific file.
   - Requires a file_name argument.

3. terminate
   - Use this when the user's task has been completed.
   - Requires a message argument containing the final answer.

For every response, return only JSON in this format:

{
    "tool_name": "name of action",
    "args": {}
}
"""

history = [
    {
        "type": "user_input",
        "content": [{"type": "text", "text": "What files are available?"}],
    }
]


def list_files():
    return os.listdir(".")


def read_file(file_name):
    with open(file_name, "r", encoding="utf-8") as f:
        return f.read()


def parse_response(response):
    return json.loads(response)


def execute_action(action):
    if action["tool_name"] == "list_files":
        return list_files()
    elif action["tool_name"] == "read_file":
        return read_file(action["args"]["file_name"])
    elif action["tool_name"] == "terminate":
        return action["args"]["message"]

    raise ValueError(f"Unknown action: {action['tool_name']}")


def generate_response():
    response = client.interactions.create(
        model=MODEL_NAME,
        system_instruction=SYSTEM_INSTRUCTION,
        store=False,
        input=history,
    )

    return response


def update_history(response, result):
    for step in response.steps:
        history.append(step.model_dump())

    history.append(
        {
            "type": "user_input",
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(result),
                }
            ],
        }
    )


if __name__ == "__main__":
    response = generate_response()
    action = parse_response(response.output_text)  # type: ignore
    result = execute_action(action)
    update_history(response, result)
    print("After Round 1:")
    print(history)

    response_2 = generate_response()
    print("\nAfter Round 2:")
    print(response_2.output_text)  # type: ignore
    print("\nAfter Round 2 History:")
    print(history)
