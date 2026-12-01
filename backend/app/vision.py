from google import genai
from PIL import Image

from config import GEMINI_API_KEY, GEMINI_MODEL, HISTORY_TURNS


client = genai.Client(api_key=GEMINI_API_KEY)

# Short-term conversation memory: (question, answer) pairs, text only, newest last.
_history = []
_MAX_ANSWER_CHARS = 300   # keep the prompt (and latency) bounded


def reset_history():
    _history.clear()


def _build_prompt(question, extra_context=""):
    parts = []
    if HISTORY_TURNS > 0 and _history:
        parts.append("Earlier in this conversation (the image below is the CURRENT camera frame; "
                     "earlier answers may refer to earlier frames):")
        for q, a in _history[-HISTORY_TURNS:]:
            parts.append(f"Q: {q}\nA: {a}")
    if extra_context:
        parts.append(extra_context)
    parts.append(f"Question: {question}" if parts else question)
    return "\n".join(parts)


def ask_vision(image_path, question, extra_context=""):
    """Sends the current frame + question (+ bounded recent history) to Gemini and returns the answer text."""
    image = Image.open(image_path)
    prompt = _build_prompt(question, extra_context)

    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=[prompt, image],
    )
    answer = (response.text or "").strip()

    if HISTORY_TURNS > 0 and answer:
        _history.append((question, answer[:_MAX_ANSWER_CHARS]))
        del _history[:-HISTORY_TURNS]          # never keep more than HISTORY_TURNS pairs
    return answer or "Sorry, I could not tell what that is."


if __name__ == "__main__":
    # Debug helper: lists available Gemini models when this file is run directly
    # (python vision.py). Guarded so importing this file never triggers a live API call.
    for model in client.models.list():
        print(model.name)
