import os
import sys

from dotenv import load_dotenv
from google import genai

DEFAULT_PROMPT = "Explain how AI works in a few words."
DEFAULT_MODEL = "gemini-3.6-flash"


def main() -> int:
    load_dotenv()

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("GEMINI_API_KEY is not set. Copy .env.example to .env and add your key.")
        return 1

    prompt = " ".join(sys.argv[1:]).strip() or DEFAULT_PROMPT

    client = genai.Client(api_key=api_key)
    interaction = client.interactions.create(model=DEFAULT_MODEL, input=prompt)
    print(interaction.output_text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
