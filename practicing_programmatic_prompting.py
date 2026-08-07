import os

from dotenv import load_dotenv
from google import genai

load_dotenv()

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

MODEL_NAME = "gemini-3.1-flash-lite"
SYSTEM_INSTRUCTION = (
    "You are an experienced data scientist with deep expertise in "
    "writing production-grade, efficient Python code and statistical libraries."
)

history = [
    {
        "type": "user_input",
        "content": [
            {
                "type": "text",
                "text": "Write a python function that calculates x-bar for a given list of numbers with no libraries",
            }
        ],
    }
]


def generate_response():
    print("\n===Context Sent To Model===")
    print(transcript(history) or "<empty>")

    response = client.interactions.create(
        model=MODEL_NAME,
        system_instruction=SYSTEM_INSTRUCTION,
        store=False,
        input=history,
    )

    for step in response.steps:  # type: ignore
        history.append(step.model_dump())

    return response.steps[-1].content[0].text  # type: ignore


def transcript(history):
    lines = []
    for item in history:
        item_type = item.get("type")

        if item_type == "user_input":
            text = " ".join(
                part.get("text", "")
                for part in item.get("content", [])
                if part.get("type") == "text"
            )
            lines.append(f"USER: {text}")

        elif item_type == "model_output":
            text = " ".join(
                block.get("text", "")
                for block in item.get("content", [])
                if block.get("type") == "text"
            )
            lines.append(f"MODEL: {text}")

    return "\n".join(lines)


if __name__ == "__main__":
    print("===Initial Request===")
    response_1 = generate_response()
    print(response_1)

    history.append(
        {
            "type": "user_input",
            "content": [
                {
                    "type": "text",
                    "text": "Now, write documentation for the function you wrote, including a docstring and comments.",
                }
            ],
        }
    )

    print("\n===Documentation Request===")
    response_2 = generate_response()
    print(response_2)

    history.append(
        {
            "type": "user_input",
            "content": [
                {
                    "type": "text",
                    "text": "Now, write a unit test for the function you wrote, using the unittest framework.",
                }
            ],
        }
    )

    print("\n===Unit Test Request===")
    response_3 = generate_response()
    print(response_3)
