"""Owner-only NVIDIA Build prototype models. No QueryBot tools or memories are sent."""
import json
import os
import urllib.error
import urllib.request

ENDPOINT = "https://integrate.api.nvidia.com/v1/chat/completions"
KEY_NAME = "QUERYBOT_NVIDIA_API_KEY"
MODELS = {
    "nemotron": ("Nemotron 3 Ultra", "nvidia/nemotron-3-ultra-550b-a55b"),
    "mistral": ("Mistral Large 4", "mistralai/mistral-large-4-1t-a52b"),
}
MAX_TEXT = 20_000


def ready():
    return bool(os.environ.get(KEY_NAME, "").strip())


class Unavailable(Exception):
    def __init__(self, status=None):
        self.status = status


def reply(model, text, images, think=False):
    label, model_id = MODELS[model]
    key = os.environ.get(KEY_NAME, "").strip()
    if not key:
        raise Unavailable()
    content = text
    if images:
        content = [{"type": "text", "text": text}]
        content += [{"type": "image_url", "image_url": {"url": image}} for image in images]
    body = {
        "model": model_id,
        "messages": [{"role": "user", "content": content}],
        "stream": False,
        "max_tokens": 8192 if think else 4096,
        "temperature": 0.5,
    }
    if model == "nemotron":
        body["chat_template_kwargs"] = {"enable_thinking": True}
    else:
        body["reasoning_effort"] = "high"
    req = urllib.request.Request(ENDPOINT, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Accept": "application/json",
                                          "Authorization": "Bearer " + key})
    try:
        with urllib.request.urlopen(req, timeout=120) as response:
            data = json.load(response)
        choice = data["choices"][0]
        answer = choice["message"]["content"]
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("No response text")
    except urllib.error.HTTPError as e:
        status = e.code
        e.close()
        raise Unavailable(status) from None
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        raise Unavailable() from None
    suffix = "\n\n(응답 길이 한도에 도달했어요.)" if choice.get("finish_reason") == "length" else ""
    return {"reply": answer.strip() + suffix, "kept_turns": 0, "answered_by": label}
