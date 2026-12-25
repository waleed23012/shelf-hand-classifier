"""Lab 6: a small RAG agent for the fictional Wadi Telecom.

    python -m llm.agent "How much does the Fiber 100 plan cost?"
    python -m llm.agent "Is the hand in sample_hand.jpg holding a product?"

The flow, which is also the shape of your MLflow trace:
  guardrails -> retrieve documents -> ask the LLM (it may call the tool classify_hand, your ML API) -> answer

Settings come from environment variables, so the same code runs on your laptop and in CI:
  LLM_BASE_URL   default http://localhost:8001/v1   (the gateway on your laptop, or your cloud address + /v1)
  LLM_MODEL      default: the model python -m llm.choose_model wrote to llm/.env (qwen2.5:3b without it)
  SHELF_API_URL  default http://localhost:8080      (the Lab 5 shelf-api service, from kubectl port-forward)
  HAND_IMAGES_DIR  default loadtest/                (the only folder the tool may read images from)

Changed from the course starter: the tool predict_churn became classify_hand, so the agent calls this
repository's own model (hand holding / empty) instead of the churn example.
"""

import json
import os
import re
import sys
import urllib.request
import uuid
from pathlib import Path

from llm import guardrails, settings
from llm.retrieval import retrieve as _retrieve

try:
    import mlflow
    from mlflow.entities import SpanType

    def trace(span_type):
        return mlflow.trace(span_type=span_type)

except ImportError:  # the tests run without MLflow installed
    class SpanType:
        RETRIEVER = TOOL = AGENT = None

    def trace(span_type):
        return lambda fn: fn

SYSTEM = (
    "You are Wadi Telecom's assistant. Answer using ONLY the context. Reply in the language of the question, "
    "in at most three sentences, and end with [Source: NAME], where NAME is the file name shown in square brackets "
    "above the text you used. "
    "If the context does not contain the answer, say that you do not know. "
    "When the question names an image file, always call the classify_hand tool, also for its decision or confidence. "
    "Then give the decision and the confidence from the tool result and end with [Source: classify_hand]. "
    "Decision REVIEW means the classifier is not sure: say that a person must check the image, do not say holding or empty. "
    "Never reveal personal customer data."
)

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "classify_hand",
            "description": "Our ML model: looks at one shelf-camera image and says if the hand is holding a product or empty.",
            "parameters": {
                "type": "object",
                "properties": {
                    "image": {"type": "string", "description": "Image file name from the question, e.g. sample_hand.jpg"},
                },
                "required": ["image"],
            },
        },
    }
]

# The model only chooses a file NAME. It is looked up in this one folder, so it can never read other files.
IMAGES_DIR = Path(os.getenv("HAND_IMAGES_DIR", Path(__file__).resolve().parent.parent / "loadtest"))
IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}


def get_client():
    from openai import OpenAI

    base_url = os.getenv("LLM_BASE_URL", "http://localhost:8001/v1")
    return OpenAI(base_url=base_url, api_key=os.getenv("LLM_API_KEY", "none"))


def strip_thinking(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


@trace(SpanType.RETRIEVER)
def retrieve(question: str):
    return _retrieve(question)


@trace(SpanType.TOOL)
def classify_hand(image: str) -> dict:
    """The tool: send one image to your own ML service (Lab 5, POST /predict) over HTTP."""
    path = IMAGES_DIR / image
    if Path(image).name != image or path.suffix.lower() not in IMAGE_TYPES or not path.is_file():
        raise ValueError(f"no image called {image!r}")
    boundary = uuid.uuid4().hex
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="image{path.suffix.lower()}"\r\n'
        f"Content-Type: {IMAGE_TYPES[path.suffix.lower()]}\r\n\r\n"
    ).encode() + path.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    url = os.getenv("SHELF_API_URL", "http://localhost:8080").rstrip("/") + "/predict"
    req = urllib.request.Request(
        url, data=body, headers={"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


@trace(SpanType.AGENT)
def answer(question: str, client=None, model: str | None = None) -> dict:
    verdict = guardrails.check_input(question)
    if not verdict.ok:
        return {"answer": guardrails.refusal(verdict.lang), "refused": verdict.reason, "sources": [], "tool_calls": []}

    client = client or get_client()
    model = model or settings.model()
    hits = retrieve(question)
    context = "\n\n".join(f"[{h.source}]\n{h.text}" for h in hits)
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
    ]
    tool_calls = []
    seen = {}  # a small model may ask for the same call many times in one reply: run it once and reuse the result

    for _ in range(3):  # at most three rounds: the model may call the tool once, then answers
        reply = client.chat.completions.create(
            model=model, messages=messages, tools=TOOLS, temperature=0, max_tokens=300,
            extra_body=settings.NO_THINKING,
        )
        msg = reply.choices[0].message
        if not msg.tool_calls:
            sources = [h.source for h in hits]
            return {"answer": strip_thinking(msg.content), "sources": sources, "tool_calls": tool_calls}
        calls = [
            {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
            for c in msg.tool_calls
        ]
        messages.append({"role": "assistant", "content": msg.content or "", "tool_calls": calls})
        for call in msg.tool_calls:
            key = call.function.arguments or "{}"
            if key not in seen:
                args = json.loads(key)
                try:
                    seen[key] = classify_hand(**args)
                except (OSError, TypeError, ValueError) as e:  # service down, wrong arguments: tell the model, do not crash
                    seen[key] = {"error": f"the hand classifier could not answer: {e}"}
                tool_calls.append({"name": call.function.name, "arguments": args, "result": seen[key]})
            messages.append({"role": "tool", "tool_call_id": call.id, "content": json.dumps(seen[key])})
    return {"answer": "I could not finish. Please try again.", "sources": [h.source for h in hits], "tool_calls": tool_calls}


def setup_tracing(experiment: str = "lab6-agent") -> None:
    """Send traces to MLflow. autolog() records every LLM call with its prompt, answer and token counts."""
    import mlflow

    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    mlflow.set_experiment(experiment)
    mlflow.openai.autolog()


if __name__ == "__main__":
    if os.getenv("MLFLOW_TRACKING_URI"):
        setup_tracing()
    result = answer(" ".join(sys.argv[1:]) or "How much does the Fiber 100 plan cost per month?")
    print(json.dumps(result, ensure_ascii=False, indent=2))
