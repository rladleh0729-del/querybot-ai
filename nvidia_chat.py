"""Owner-only NVIDIA Build prototype models. No QueryBot tools or memories are sent.
2026-11-29 사용자 "앞 대화 잇기": 이 대화의 최근 주고받기(최대 10줄·4만 자)를 함께 보냄 — 기억·위치·파일·도구는 여전히 안 보냄"""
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
HISTORY_TURNS = 10      # 앞 대화 최근 10줄(5번 주고받기)
HISTORY_CHARS = 40_000  # 앞 대화 글자 합 한도(오래된 것부터 뺌)


def ready():
    return bool(os.environ.get(KEY_NAME, "").strip())


class Unavailable(Exception):
    def __init__(self, status=None):
        self.status = status


def _history(history):
    """앞 대화 → NVIDIA messages. 사용자 말로 시작하고 같은 쪽 말이 이어지면 합침(Mistral은 user/assistant가 번갈아야 함),
    마지막은 답(assistant)으로 끝나게 — 이번 질문(user)이 바로 뒤에 붙음"""
    out = []
    for h in (history or [])[-HISTORY_TURNS:]:
        role = getattr(h, "role", None) or (h.get("role") if isinstance(h, dict) else None)
        content = getattr(h, "content", None) if not isinstance(h, dict) else h.get("content")
        if role not in ("user", "assistant") or not isinstance(content, str) or not content.strip():
            continue
        if out and out[-1]["role"] == role:
            out[-1]["content"] += "\n\n" + content.strip()
        else:
            out.append({"role": role, "content": content.strip()})
    while out and out[0]["role"] != "user":
        out.pop(0)
    while sum(len(m["content"]) for m in out) > HISTORY_CHARS and len(out) > 1:
        out = out[2:] if len(out) > 2 else out[1:]
        while out and out[0]["role"] != "user":
            out.pop(0)
    if out and out[-1]["role"] == "user":
        out.pop()
    return out


def reply(model, text, images, think=False, history=None):
    label, model_id = MODELS[model]
    key = os.environ.get(KEY_NAME, "").strip()
    if not key:
        raise Unavailable()
    past = _history(history)
    content = text
    if images:
        content = [{"type": "text", "text": text}]
        content += [{"type": "image_url", "image_url": {"url": image}} for image in images]
    body = {
        "model": model_id,
        "messages": past + [{"role": "user", "content": content}],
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
    return {"reply": answer.strip() + suffix, "kept_turns": len(past) // 2, "answered_by": label}
