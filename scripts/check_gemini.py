"""Check that your Gemini API key and model work.

    python -m scripts.check_gemini            # one tiny test call with the configured model
    python -m scripts.check_gemini --list     # list models your key can call with generateContent

Put the key in .env as GEMINI_API_KEY=... (never in code, never in git). Set LLM_MODEL in .env to a model
name from --list if the default does not work.
"""
import argparse
import os
import sys

from dotenv import load_dotenv


def main() -> int:
    load_dotenv()
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--model", default=os.getenv("LLM_MODEL", "gemini-3.5-flash"))
    args = ap.parse_args()

    key = os.getenv("GEMINI_API_KEY")
    if not key:
        print("GEMINI_API_KEY is not set. Add it to .env (see .env.example).")
        return 1

    from google import genai
    client = genai.Client(api_key=key)

    if args.list:
        for m in client.models.list():
            actions = getattr(m, "supported_actions", None) or []
            if "generateContent" in actions:
                print(m.name.removeprefix("models/"))
        return 0

    from app.llm import GeminiClient
    try:
        result = GeminiClient(key, args.model).generate("Reply with exactly the word: OK")
    except Exception as exc:  # noqa: BLE001
        code = getattr(exc, "code", None)
        print(f"Call failed ({type(exc).__name__}, code={code}): {exc}")
        hints = {404: "Model name not found: run with --list and set LLM_MODEL in .env.",
                 400: "Bad request or invalid API key.", 403: "Key rejected or not allowed for this model.",
                 429: "Rate limit or quota reached: wait a minute and retry."}
        if code in hints:
            print("Hint:", hints[code])
        return 1
    print(f"model={args.model}\nreply={result.text.strip()!r}\n"
          f"tokens: prompt={result.prompt_tokens} completion={result.completion_tokens}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
