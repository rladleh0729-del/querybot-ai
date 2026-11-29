"""Owner-only NVIDIA Build prototype models. No QueryBot tools or memories are sent.
2026-11-29 사용자 "앞 대화 잇기": 이 대화의 최근 주고받기(최대 10줄·4만 자)를 함께 보냄 — 기억·위치·파일·도구는 여전히 안 보냄"""
import json
import os
import time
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
MAX_SECONDS = 600       # 한 답 전체 시간 한도(흘려 받기, 2026-11-29)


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


def reply(model, text, images, think=False, history=None, sink=None):
    label, model_id = MODELS[model]
    key = os.environ.get(KEY_NAME, "").strip()
    if not key:
        raise Unavailable()
    past = _history(history)
    content = text
    if images:
        content = [{"type": "text", "text": text}]
        content += [{"type": "image_url", "image_url": {"url": image}} for image in images]
    # 2026-11-29 사용자 화면: '복잡한 게임 코드' 부탁에 "NVIDIA 모델이 답을 보내지 못했어요" — 한 번에 받기(stream False)는
    # 긴 답을 다 쓸 때까지 아무것도 안 와서 120초 기다리기에 걸림, 답 한도 4,096토큰도 코드엔 모자람
    # → 흘려 받기(stream True): 쓰는 대로 받아 sink로 사이트에 실시간 전달, 답 한도 16,384(생각 켜면 32,768), 전체 10분까지
    body = {
        "model": model_id,
        "messages": past + [{"role": "user", "content": content}],
        "stream": True,
        "max_tokens": 32768 if think else 16384,
        "temperature": 0.5,
    }
    if model == "nemotron":
        body["chat_template_kwargs"] = {"enable_thinking": True}
    else:
        body["reasoning_effort"] = "high"
    req = urllib.request.Request(ENDPOINT, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "Accept": "text/event-stream",
                                          "Authorization": "Bearer " + key})
    parts, finish, started, shown = [], None, time.time(), 0.0
    try:
        with urllib.request.urlopen(req, timeout=180) as response:  # 180초 = 글 조각 사이 최대 기다림(생각 중에도 조각이 옴)
            for raw in response:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    j = json.loads(data)
                except ValueError:
                    continue
                ch = (j.get("choices") or [{}])[0] or {}
                piece = (ch.get("delta") or {}).get("content")
                if isinstance(piece, str) and piece:
                    parts.append(piece)
                    if sink and time.time() - shown > 0.1:  # 사이트로는 0.1초마다
                        shown = time.time()
                        try:
                            sink("".join(parts))
                        except Exception:  # noqa: BLE001
                            pass
                finish = ch.get("finish_reason") or finish
                if time.time() - started > MAX_SECONDS:
                    finish = "time"
                    break
        answer = "".join(parts)
        if not answer.strip():
            raise ValueError("No response text")
    except urllib.error.HTTPError as e:
        status = e.code
        e.close()
        raise Unavailable(status) from None
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        raise Unavailable() from None
    suffix = ("\n\n(응답 길이 한도에 도달했어요.)" if finish == "length"
              else "\n\n(10분 시간 한도에 도달했어요.)" if finish == "time" else "")
    return {"reply": answer.strip() + suffix, "kept_turns": len(past) // 2, "answered_by": label}
