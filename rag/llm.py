"""The only file that talks to the LLM. To change provider, edit only this file."""
import time
from functools import lru_cache

from . import config


class LLMError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _client():
    if not config.GEMINI_API_KEY:
        raise LLMError("GEMINI_API_KEY is missing. Add it to the .env file and restart.")
    from google import genai
    return genai.Client(api_key=config.GEMINI_API_KEY)


def generate(prompt: str, json_mode: bool = False) -> str:
    client = _client()
    settings = {"temperature": 0.1}
    if json_mode:
        settings["response_mime_type"] = "application/json"
    for attempt in range(4):
        try:
            response = client.models.generate_content(
                model=config.LLM_MODEL, contents=prompt, config=settings)
            return (response.text or "").strip()
        except Exception as error:
            busy = any(code in str(error) for code in ("429", "500", "503"))
            if not busy or attempt == 3:
                raise LLMError(f"The AI service returned an error: {error}") from error
            time.sleep(5 * 2 ** attempt)   # wait 5s, 10s, 20s and try again
