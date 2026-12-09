"""querybot.kr/ai 페이지용 답변 서버 (클라우드판).

PC판(ai_server.py)과 같은 일을 하지만 ngrok 없이 클라우드(Render)에서 24시간 돈다.
포트는 환경변수 PORT를 따르고(Render), 없으면 7860.
PyTorch 대신 numpy로 모델을 돌린다(np_model.py) — Render 무료 메모리 512MB에서 PyTorch는 혼자 350MB를 넘게 먹는다.

모델 파일 (PC에서는 model_files/ 안, GitHub에서는 app.py 옆 — 웹 업로드는 폴더를 못 만들어서):
  model.npz.part01, 02 ...        ← 기본(최신) 모델. make_cloud_model.py로 바꿔서 9MB씩 자른 가중치
  spm_small_chat_gpt.model        ← 기본 모델의 토크나이저
  <이름>.model.npz.part01 ...     ← 방문자가 골라 볼 수 있는 다른 모델 (EXTRA_MODELS)
  <이름>.spm.model                   (make_cloud_model.py --prefix <이름>)

방문자는 모델을 고르고, '이전 대화 기억'을 켜면 앞 대화(history)를 같이 보낸다.
서버는 대화를 저장하지 않는다 — 페이지가 들고 있다가 매번 보낸다.
"""
import base64
import gc
import hashlib
import hmac
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict, deque
from pathlib import Path

import sentencepiece as spm
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from np_model import NPModel
from np_sampling import banned_ids, pick_next, space_id_of
import wiki_search  # 지식 질문은 위키백과에서 찾아 답함 (2026-10-20)
import acct_store  # 로그인한 사람의 대화를 Cloudflare D1에 저장 (2026-11-15)
import nvidia_chat
import school  # 주인 전용 학교 기출 — 저장된 대화를 다시 열 때 문항 그림 (2026-11-26)
import cf_chat  # 'Gemma 4'(Cloudflare Workers AI 무료) — 열쇠(CF_ACCOUNT_ID·CF_API_TOKEN)가 있을 때만 목록에 나옴 (2026-11-08)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("AI_MODEL_DIR", str(
    BASE_DIR / "model_files" if (BASE_DIR / "model_files").is_dir() else BASE_DIR)))

# 고를 수 있는 다른 모델: (키, 이름, 파일 앞머리). 기본 모델은 "latest".
# Render 무료(메모리 512MB)에 맞추려고 처음 고를 때 불러오고, 한 번에 하나만 올려 둔다.
EXTRA_MODELS = [
    ("stage3", "3단계 모델", "stage3"),
    ("v1", "첫 모델 (1,380만)", "v1"),
]

PORT = int(os.environ.get("PORT", "7860"))

MAX_INPUT_CHARS = 200     # 기본 모델·가르친 말·위키백과가 다루는 짧은 질문 길이
MAX_MESSAGE_CHARS = 1_000_000  # 사용자가 쓰는 글은 사실상 제한 없음 (2026-11-10 사용자: "채팅은 제한 없이. 무한") — 몸통 6MB 한도가 먼저 걸림
BASIC_INPUT_CHARS = 1000  # 기본 모델은 앞 170토큰쯤만 읽으므로 그 앞부분만 넘긴다
MAX_HISTORY = 20         # 앞 대화는 최근 20개(10번 주고받기)까지만 받는다
PROMPT_HISTORY = 4       # 그중 모델에 넣는 건 최근 2번 주고받은 것만 (작은 모델은 앞 대화가 길면 헷갈림, 2026-10-21)
# 주인이 사이트 '가르치기 모드'로 가르친 대화(PC 답변 서버에 저장)를 몇 분마다 받아 와서, 같은 말엔 바로 그 답을 한다.
TEACH_PAIRS_URL = os.environ.get("TEACH_PAIRS_URL", "https://poem-defog-septum.ngrok-free.dev/teach/pairs")
TEACH_REFRESH_SEC = 300
MAX_BODY_BYTES = 16384   # 요청 본문 상한 (질문 200자 + 앞 대화 20개)
MAX_ACCT_BODY_BYTES = 8_000_000  # /acct/push 상한: 대화 묶음 전체(gzip해서 D1 한 칸 2MB 안에 넣음)
MAX_CHAT_BODY_BYTES = 6_000_000  # /chat 상한: Gemma 4 그림(페이지가 줄여 보내 장당 보통 0.1~0.5MB)·파일 첨부
MAX_NEW_TOKENS = 80      # 답 자리. 답은 보통 20~40토큰이라 80이면 충분 → 그만큼 앞 대화를 더 넣는다(256 중 176, 2026-10-21)
MAX_IN_FLIGHT = 3        # 답 만드는 중 1개 + 기다리는 2개까지. 넘치면 바로 "잠시 후"
TEMPERATURE = 0.6        # 평가(2026-10-19)에서 0.5~0.6이 0.7보다 조금 나았음
TOP_K = 40
REPETITION = 1.1         # 반복 벌점 (약하게. 세면 조사·어미가 망가짐)
NO_REPEAT_NGRAM = 3      # 이번 답에 나온 3조각 묶음은 다시 못 씀
RATE_LIMIT = 20          # 한 사람(IP)당
RATE_WINDOW_SEC = 60     # 이 시간 안에 최대 RATE_LIMIT번
# 클라우드 앞단 프록시가 X-Forwarded-For 뒤에 덧붙이는 값 개수. 오른쪽에서 이만큼 들어간 값이 진짜 접속 주소.
PROXY_HOPS = max(1, int(os.environ.get("AI_PROXY_HOPS", "1")))
SPECIALS = ("<|document_end|>", "<|user|>", "<|assistant|>", "<|system|>", "<|document_start|>")

ALLOWED_ORIGINS = [
    "https://querybot.kr",
    "https://www.querybot.kr",
    "https://clala.app",
    "https://www.clala.app",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
    "http://localhost:5500",
    "http://127.0.0.1:5500",
] + [o for o in os.environ.get("AI_EXTRA_ORIGINS", "").split(",") if o]  # 시험할 때만


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# =========================================================
# 모델 불러오기
# =========================================================
def model_files(prefix: str):
    """(체크포인트 경로, 토크나이저 경로). 기본 모델은 앞머리가 없다."""
    if prefix:
        return MODEL_DIR / f"{prefix}.model.npz", MODEL_DIR / f"{prefix}.spm.model"
    return MODEL_DIR / "model.npz", MODEL_DIR / "spm_small_chat_gpt.model"


def has_files(prefix: str) -> bool:
    ckpt, spm_path = model_files(prefix)
    return (ckpt.exists() or any(MODEL_DIR.glob(ckpt.name + ".part*"))) and spm_path.exists()


class Loaded:
    def __init__(self, prefix: str):
        npz_path, spm_path = model_files(prefix)
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(str(spm_path))
        self.model = NPModel(npz_path)
        meta = self.model.meta
        self.block_size = self.model.block_size
        self.info = {
            "params": self.model.params,
            "iter": int(meta.get("iter_num", 0)),
            "val_loss": round(float(meta.get("best_val_loss", 0.0)), 3),
            "saved_at": meta.get("saved_at", ""),
        }
        unk = self.sp.unk_id()
        self.stops = {i for i in (self.sp.piece_to_id(s) for s in SPECIALS) if i != unk}
        self.space_id = space_id_of(self.sp)  # 첫 토큰 빈칸 막기용 (ai_sampling.py 설명 참고)


if not has_files(""):
    raise SystemExit(f"기본 모델 파일이 없음: {MODEL_DIR}")
loaded = {"latest": Loaded("")}
gc.collect()
log(f"기본 모델 준비: {loaded['latest'].info}")
CHOICES = [("latest", "최신 모델", "")] + [m for m in EXTRA_MODELS if has_files(m[2])]
GEMMA_KEY = "gemma4"
GROQ_KEY = "gptoss"  # Groq gpt-oss-120b (2026-11-11), GROQ_API_KEY가 있을 때만
RUNPOD_KEY = "runpod"  # 주인 전용 Gemma 4 31B (RunPod, 2026-11-14) — 공개 목록에는 없음, 주인 확인 뒤 /owner 가 알려 줌
RUNPOD_LABEL = "Gemma 4 31B (내 서버)"
SMART_KEYS = (GEMMA_KEY, GROQ_KEY, RUNPOD_KEY)
OWNER_EMAILS = {e.strip().lower() for e in os.environ.get("OWNER_EMAILS", "").split(",") if e.strip()}
if cf_chat.ready():  # 파일 없이 Cloudflare가 답하는 모델 (앞머리 None)
    CHOICES.append((GEMMA_KEY, "Nova G", None))  # 보이는 이름 (2026-11-13, 바탕은 구글 Gemma 4 26B)
if cf_chat.groq_ready():
    CHOICES.append((GROQ_KEY, "GPT-OSS 120B (빠름)", None))
log(f"GPT-OSS 120B(Groq): {'켜짐' if cf_chat.groq_ready() else '열쇠 없음 → 목록에서 뺌'}")
log(f"Gemma 4(Cloudflare): {'켜짐' if cf_chat.ready() else '열쇠 없음 → 목록에서 뺌'}")
log(f"주인 전용 RunPod: {'켜짐' if cf_chat.runpod_ready() and OWNER_EMAILS else '꺼짐(RUNPOD_API_KEY·RUNPOD_ENDPOINT_ID·OWNER_EMAILS 필요)'}")
load_lock = threading.Lock()


def memory_mb() -> dict:
    """지금·최대 메모리(MB). Render 무료는 메모리 그래프를 안 보여 줘서 /state로 직접 본다 (리눅스에서만)."""
    try:
        status = Path("/proc/self/status").read_text()
        val = lambda key: int(next(l.split()[1] for l in status.splitlines() if l.startswith(key))) // 1024  # noqa: E731
        return {"rss": val("VmRSS:"), "peak": val("VmHWM:")}
    except Exception:  # noqa: BLE001
        return {}


def get_model(key: str) -> Loaded:
    with load_lock:
        if key not in loaded:
            prefix = next((p for k, _, p in CHOICES if k == key), None)
            if prefix is None:
                raise HTTPException(status_code=400, detail="없는 모델")
            # 512MB에 맞추려고 다른 모델은 한 번에 하나만 올려 둔다 (기본 모델은 항상 유지).
            with generate_lock:
                for other in [k for k in loaded if k != "latest"]:
                    del loaded[other]
                gc.collect()
            t0 = time.time()
            loaded[key] = Loaded(prefix)
            gc.collect()
            log(f"모델 불러옴: {key} ({time.time() - t0:.1f}초) {loaded[key].info} 메모리 {memory_mb()}")
        return loaded[key]


generate_lock = threading.Lock()
in_flight = threading.BoundedSemaphore(MAX_IN_FLIGHT)
# Gemma 4는 Cloudflare가 계산해서 이 서버 CPU를 거의 안 쓴다. '깊게 생각'은 30초 넘게 걸리므로 기본 모델 칸(3개)을 막지 않게 따로 (2026-11-09)
gemma_in_flight = threading.BoundedSemaphore(8)


def build_prompt(m: Loaded, history: list, text: str):
    """학습 때와 같은 형식으로 앞 대화를 붙인다. 길면 오래된 대화부터 뺀다 (PC 시험 페이지와 같은 방식)."""
    sp = m.sp
    budget = m.block_size - MAX_NEW_TOKENS
    recent = history[-PROMPT_HISTORY:] if PROMPT_HISTORY else []
    if recent and recent[0].role != "user":  # 사용자 말부터 시작하게
        recent = recent[1:]
    turns = [(t.role, " ".join(t.content.split())) for t in recent if t.content.strip()] + [("user", text)]
    while True:
        body = "\n".join(f"<|{role}|>\n{content}" for role, content in turns)
        ids = sp.encode(f"<|document_start|>\n{body}\n<|assistant|>\n", out_type=int)
        if len(ids) <= budget or len(turns) == 1:
            break
        turns = turns[2:] if len(turns) > 2 else turns[1:]
    if len(ids) > budget:  # 질문 하나만으로도 길면 질문 뒷부분을 자른다
        head = sp.encode("<|document_start|>\n<|user|>\n", out_type=int)
        tail = sp.encode("\n<|assistant|>\n", out_type=int)
        ids = head + sp.encode(text, out_type=int)[: max(1, budget - len(head) - len(tail))] + tail
    return ids, (len(turns) - 1) // 2


# 토크나이저가 영어를 소문자로 바꿔서 모델은 'ai'로만 쓴다 → 내보낼 때 'AI'로 (2026-10-19 사용자 요청)
AI_WORD = re.compile(r"(?<![A-Za-z])ai(?![A-Za-z])")


def fix_ai(text: str) -> str:
    return AI_WORD.sub("AI", text)


# =========================================================
# 가르친 대화 (PC 답변 서버의 /teach/pairs를 몇 분마다 받아 옴. PC가 꺼져 있으면 마지막으로 받은 것을 계속 씀)
# =========================================================
_TEACH_PUNCT = re.compile(r"[\s.,!?~…ㅠㅜ\"'()\[\]{}:;·\-]+")
taught: dict = {}
taught_info = {"count": 0, "updated": "", "at": 0.0}


def teach_norm(text: str) -> str:
    """같은 말인지 비교용: 띄어쓰기·문장 부호를 빼고 소문자로 (PC teach_store.norm과 같게)."""
    return _TEACH_PUNCT.sub("", text).lower()


taught_lock = threading.Lock()


def load_taught() -> bool:
    """PC 답변 서버에서 가르친 대화를 받아 온다. 성공하면 True (PC가 꺼져 있으면 False, 지난 것 그대로)."""
    with taught_lock:
        try:
            req = urllib.request.Request(TEACH_PAIRS_URL, headers={
                "User-Agent": "QueryBotAI/1.0 (https://querybot.kr/ai)", "ngrok-skip-browser-warning": "1"})
            with urllib.request.urlopen(req, timeout=15) as r:
                data = json.loads(r.read().decode("utf-8"))
            new = {}
            for p in data.get("pairs", []):
                q, a = str(p.get("q", "")), str(p.get("a", ""))
                if q and a and len(q) <= MAX_INPUT_CHARS and len(a) <= MAX_INPUT_CHARS:
                    new[teach_norm(q)] = a  # 나중에 가르친 것이 앞의 것을 덮는다
            taught.clear()
            taught.update(new)
            taught_info.update(count=len(new), updated=time.strftime("%Y-%m-%d %H:%M:%S"), at=time.time())
            return True
        except Exception as exc:  # noqa: BLE001 — PC가 꺼져 있으면 실패
            log(f"가르친 대화 받기 실패(PC 꺼짐?): {type(exc).__name__}")
            return False


def refresh_taught() -> None:
    while True:
        load_taught()
        time.sleep(TEACH_REFRESH_SEC)


if TEACH_PAIRS_URL:
    threading.Thread(target=refresh_taught, daemon=True).start()


def make_reply(m: Loaded, history: list, text: str):
    ids, kept = build_prompt(m, history, text)
    banned = banned_ids(m.sp, text)  # 사용자 말에 숫자가 없으면 숫자로 새는 답과 깨진 글자를 막는다
    new = []
    with generate_lock:
        logits, past = m.model(ids)
        for step in range(MAX_NEW_TOKENS):
            token = pick_next(logits, step, new, m.space_id, TEMPERATURE, TOP_K, REPETITION, NO_REPEAT_NGRAM, banned)
            if token in m.stops:
                break
            new.append(token)
            logits, past = m.model([token], past)
    return fix_ai(m.sp.decode(new).strip()) or "...", kept


# =========================================================
# 웹 서버
# =========================================================
app = FastAPI(title="querybot AI", docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    max_age=7200,
)


@app.middleware("http")
async def limit_body(request: Request, call_next):
    # 본문을 읽기 전에 크기로 거른다. 길이 표시가 없는 POST(chunked)도 막는다.
    if request.method == "POST":
        length = request.headers.get("content-length", "")
        # /chat은 그림·파일 첨부(그림 4장 + 파일 글자 3만) 때문에 크게, 나머지는 그대로 작게 (2026-11-09)
        limit = MAX_CHAT_BODY_BYTES if request.url.path == "/chat" else MAX_ACCT_BODY_BYTES if request.url.path == "/acct/push" else 1_500_000 if request.url.path == "/feedback" else 3_000_000 if request.url.path == "/agent/step" else MAX_BODY_BYTES  # /agent/step: 브라우저 화면 글(+그림) (2026-11-22)
        if not length.isdigit() or int(length) > limit:
            return JSONResponse({"detail": "요청이 너무 큼"}, status_code=413)
    return await call_next(request)


recent_requests: dict = defaultdict(deque)
rate_lock = threading.Lock()


def client_ip(request: Request) -> str:
    # 방문자가 X-Forwarded-For를 지어 보내도, 프록시가 덧붙인 오른쪽 값은 못 바꾼다.
    parts = [p.strip() for p in request.headers.get("x-forwarded-for", "").split(",") if p.strip()]
    if len(parts) >= PROXY_HOPS:
        return parts[-PROXY_HOPS]
    return request.client.host if request.client else "?"


def check_rate_limit(ip: str) -> None:
    now = time.time()
    with rate_lock:
        if len(recent_requests) > 10000:  # 오래 켜 둬도 메모리가 계속 늘지 않게
            for key in [k for k, q in recent_requests.items() if not q or now - q[-1] > RATE_WINDOW_SEC]:
                del recent_requests[key]
        q = recent_requests[ip]
        while q and now - q[0] > RATE_WINDOW_SEC:
            q.popleft()
        if len(q) >= RATE_LIMIT:
            raise HTTPException(status_code=429, detail="잠시 후 다시 시도")
        q.append(now)


class Turn(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    # 앞 대화 한 줄: Gemma 4는 1,000자까지 받아서 씀 (2026-11-10 '기억 한도 늘려' — 400자였음). 기본 모델은 페이지가 400자로 잘라 보냄
    content: str = Field(max_length=8200)  # 2,000 → 8,200: 파일 블록이 든 앞 답은 8,000자까지 (2026-11-22 파일 만들기)


class FileIn(BaseModel):
    # 첨부 파일은 페이지가 글자로 읽어서 보낸다(PDF도 페이지에서 글자만 뽑음) (2026-11-09)
    name: str = Field(default="", max_length=120)
    text: str = Field(default="", max_length=40000)


class LocIn(BaseModel):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    prec: str | None = Field(default=None, max_length=10)  # 'exact' = 사용자가 정확한 위치를 고름(2026-11-14), 없으면 대략(약 1km)


class ChatIn(BaseModel):
    message: str = Field(max_length=MAX_MESSAGE_CHARS)
    model: str = Field(default="latest", max_length=32)
    history: list[Turn] = Field(default_factory=list, max_length=MAX_HISTORY)
    # 그림 첨부: 페이지가 긴 변 1280px JPEG로 줄인 data URL (Gemma 4만, 2026-11-09 사용자 요청)
    images: list[str] = Field(default_factory=list, max_length=4)
    files: list[FileIn] = Field(default_factory=list, max_length=5)
    # 쿼리봇 자아 (2026-11-09): '깊게 생각' 단추, 이 브라우저에 저장된 사용자 기억(한 줄씩, Gemma 4만 씀)
    think: bool = False
    memory: list[str] = Field(default_factory=list, max_length=30)  # 12 → 30줄 (2026-11-22 자동 기억)
    # 위치 공유 (2026-11-09): 페이지의 '위치' 단추를 켰을 때만, 대략 좌표(소수 둘째 자리). 저장·로그 안 함
    location: LocIn | None = None
    style: str = Field(default="", max_length=20)          # 설정 > 사용자 지침 > 말투 (Gemma 4만)
    instructions: str = Field(default="", max_length=1500)  # 설정 > 사용자 지침 (Gemma 4만, 서버에 저장 안 함)
    older: list[str] = Field(default_factory=list, max_length=12)  # 앞 대화 8개보다 오래된 사용자 말(줄임, 2026-11-11)
    s: str = Field(default="", max_length=2000)  # 로그인 표 (주인 전용 모델 확인용, 2026-11-15)
    gd: str = Field(default="", max_length=4096)  # 주인 전용 모델을 쓸 때만: Google Drive 로그인 권한(서버가 주인인지 확인, 저장 안 함)
    rid: str = Field(default="", max_length=48)  # 이 질문의 번호 — 답을 만드는 중에 페이지를 닫아도 다시 열면 이어 받게 (2026-11-11)
    browser_recent: bool = False  # 이 대화의 바로 앞 답이 브라우저 도구로 한 것 → 그 화면 얘기면 다시 브라우저로 (2026-11-22)
    browser: bool = False  # 사용자 브라우저에 '쿼리봇 브라우저 도구' 확장이 있음 → 필요하면 모델이 <<browser: 할 일>> (2026-11-22)


IMAGE_URL = re.compile(r"^data:image/(jpeg|png|webp|gif);base64,[A-Za-z0-9+/=]+$")
MAX_IMAGE_CHARS = 2_500_000  # data URL 하나 2.5MB까지 (페이지는 보통 100~400KB로 줄여 보냄)
ATTACH_DEFAULT = "첨부한 내용을 살펴보고 설명해 줘"


def model_list() -> list:
    out = []
    for key, label, _ in CHOICES:
        item = {"key": key, "label": label}
        if key in loaded:
            item["info"] = loaded[key].info
        out.append(item)
    return out


@app.get("/")
async def root():
    return {"ok": True, "service": "querybot AI", "chat": "POST /chat"}


@app.get("/health")
@app.get("/state")  # 광고 차단 목록(Brave 실드 등)이 다른 사이트의 /health 요청을 막아서, 페이지는 이 주소를 쓴다
async def health():
    # async라 답 만드는 작업이 밀려 있어도 바로 응답한다 (켜져 있는데 '꺼짐'으로 보이지 않게).
    out = {"ok": True, "model": loaded["latest"].info, "models": model_list(), "memory_mb": memory_mb(),
           "taught": {"count": taught_info["count"], "updated": taught_info["updated"]}}
    if cf_chat.ready():
        out["quota"] = cf_chat.usage()  # Gemma 4 오늘 남은 뉴런 (무료 하루 10,000, 한국 오전 9시 초기화)
        out["gemma"] = cf_chat.status()  # Cloudflare 열쇠가 살아 있는지 {ok, reason} (2026-11-10)
    out["acct"] = {"login": bool(_SESSION_KEY), "store": acct_store.status()["ready"]}  # 로그인·서버 저장 준비 (2026-11-15)
    out["gd_login"] = bool(GOOGLE_CLIENT_SECRET)  # Google Drive 로그인(오래 가는 연결) 준비됐는지 — 페이지가 연결 방식을 고름 (2026-11-11)
    return out


@app.get("/taught")
async def taught_list():
    # 이 사이트 서버가 지금 바로 답하는 데 쓰는 가르친 대화 (주인 페이지가 '사이트 반영됨'을 표시하는 데 씀)
    return {"updated": taught_info["updated"], "count": taught_info["count"],
            "items": [{"q": k, "a": v} for k, v in taught.items()]}


@app.post("/taught/refresh")
def taught_refresh(request: Request):
    # 주인이 가르친 직후 페이지가 부른다 → 5분을 기다리지 않고 바로 받아 옴 (너무 자주는 안 받음)
    check_rate_limit(client_ip(request))
    if time.time() - taught_info.get("at", 0) > 10:
        load_taught()
    return {"updated": taught_info["updated"], "count": taught_info["count"]}


class TitleIn(BaseModel):
    message: str = Field(max_length=1500)
    reply: str = Field(default="", max_length=1500)


# ---------------------------------------------------------
# Google Drive 저장소 연결 = 이 사이트의 '로그인' (2026-11-11 사용자: "다른 AI 사이트의 로그인 기능을 우리는 드라이브 연결로 대신")
# 브라우저만으로 받는 권한은 1시간이면 끝나서 매번 다시 눌러야 함 → 처음 한 번 받은 인증 코드를 여기서 바꿔 '새로 고침 토큰'을 브라우저에 돌려주고,
# 사이트를 열 때마다 그 토큰으로 조용히 새 권한을 받아 준다. 토큰·파일 내용은 서버에 저장하지 않고 로그에도 남기지 않는다.
# 범위는 drive.file(QueryBot이 만든 백업 파일만). 클라이언트 보안 비밀은 Render 환경변수 GOOGLE_CLIENT_SECRET (없으면 503 → 페이지는 예전 방식)
# ---------------------------------------------------------
GOOGLE_CLIENT_ID = os.environ.get("GOOGLE_CLIENT_ID", "546754663182-iss9ia4lnqgiqsg6jumb3gj71p1gsq4o.apps.googleusercontent.com")
GOOGLE_CLIENT_SECRET = os.environ.get("GOOGLE_CLIENT_SECRET", "").strip()


class GdCodeIn(BaseModel):
    code: str = Field(min_length=10, max_length=1000)


class GdRtIn(BaseModel):
    rt: str = Field(min_length=10, max_length=1000)


def _google_token(params: dict) -> dict:
    data = urllib.parse.urlencode(dict(params, client_id=GOOGLE_CLIENT_ID, client_secret=GOOGLE_CLIENT_SECRET)).encode()
    req = urllib.request.Request("https://oauth2.googleapis.com/token", data=data, headers={"Content-Type": "application/x-www-form-urlencoded"})
    try:
        with urllib.request.urlopen(req, timeout=15) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            d = json.loads(e.read().decode("utf-8"))
        except Exception:  # noqa: BLE001
            d = {}
        return {"error": str(d.get("error") or f"http {e.code}")[:40]}
    except Exception as e:  # noqa: BLE001
        return {"error": type(e).__name__}


@app.post("/gd/login")
def gd_login(body: GdCodeIn, request: Request):
    check_rate_limit(client_ip(request))
    if not GOOGLE_CLIENT_SECRET:
        raise HTTPException(status_code=503, detail="Google Drive 로그인 준비 중")
    d = _google_token({"code": body.code, "grant_type": "authorization_code", "redirect_uri": "postmessage"})
    if "access_token" not in d:
        log(f"[Drive] 연결 실패: {d.get('error')}")
        raise HTTPException(status_code=400, detail="Google 연결에 실패했어요. 다시 눌러 주세요.")
    log(f"[Drive] 연결 (새로 고침 토큰 {'있음' if d.get('refresh_token') else '없음'})")
    return {"access_token": d["access_token"], "expires_in": int(d.get("expires_in") or 3600), "rt": d.get("refresh_token") or ""}


@app.post("/gd/token")
def gd_token(body: GdRtIn, request: Request):
    check_rate_limit(client_ip(request))
    if not GOOGLE_CLIENT_SECRET:
        raise HTTPException(status_code=503, detail="Google Drive 로그인 준비 중")
    d = _google_token({"refresh_token": body.rt, "grant_type": "refresh_token"})
    if "access_token" not in d:
        if d.get("error") in ("invalid_grant", "unauthorized_client"):
            raise HTTPException(status_code=401, detail="Google Drive 연결이 끝났어요. 다시 연결해 주세요.")
        raise HTTPException(status_code=502, detail="Google에 잠시 연결할 수 없어요.")
    return {"access_token": d["access_token"], "expires_in": int(d.get("expires_in") or 3600)}


@app.post("/gd/logout")
def gd_logout(body: GdRtIn, request: Request):
    check_rate_limit(client_ip(request))
    try:  # Google 쪽 권한도 거둔다 (실패해도 페이지는 연결을 끊음)
        urllib.request.urlopen(urllib.request.Request("https://oauth2.googleapis.com/revoke", data=urllib.parse.urlencode({"token": body.rt}).encode(),
                                                      headers={"Content-Type": "application/x-www-form-urlencoded"}), timeout=10).close()
    except Exception:  # noqa: BLE001
        pass
    log("[Drive] 연결 끊기")
    return {"ok": True}


# ---------------------------------------------------------
# 로그인 + 대화 서버 저장 (2026-11-15 사용자: "무료 서버에서 사용자의 대화 기록과 로그인 정보를 기억해서")
# Google 로그인(openid·이름·이메일만 — Drive 권한 없음) → 서버가 서명한 '로그인 표'(180일, 브라우저에 보관 = 로그인 기억)
# → 대화 묶음(Drive 백업과 같은 모양)을 Cloudflare D1에 저장. 서버에 남는 것: uid(Google 계정 번호의 해시)와 대화 묶음뿐.
# 이메일은 주인 확인에만 쓰고 저장·로그 안 함. 이름·사진 주소는 로그인 표 안에만(서버 저장 안 함)
# ---------------------------------------------------------
SESSION_DAYS = 180
_SESSION_KEY = hashlib.sha256(("qb-session|" + GOOGLE_CLIENT_SECRET).encode("utf-8")).digest() if GOOGLE_CLIENT_SECRET else b""


def _acct_setup():
    st = acct_store.setup()
    log(f"[계정] 서버 저장소: {'켜짐 (' + st['kind'] + ')' if st['ready'] else '꺼짐 — ' + st['reason']}")


threading.Thread(target=_acct_setup, daemon=True).start()


def _b64e(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode("ascii").rstrip("=")


def _b64d(s: str) -> bytes:
    return base64.urlsafe_b64decode(s + "=" * (-len(s) % 4))


def make_session(claims: dict) -> str:
    body = _b64e(json.dumps(claims, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    return body + "." + _b64e(hmac.new(_SESSION_KEY, body.encode("ascii"), hashlib.sha256).digest())


def read_session(s: str):
    if not _SESSION_KEY or not s or s.count(".") != 1:
        return None
    body, sig = s.split(".")
    if not hmac.compare_digest(sig, _b64e(hmac.new(_SESSION_KEY, body.encode("ascii"), hashlib.sha256).digest())):
        return None
    try:
        c = json.loads(_b64d(body).decode("utf-8"))
    except Exception:  # noqa: BLE001
        return None
    if not isinstance(c, dict) or not c.get("u") or float(c.get("exp") or 0) < time.time():
        return None
    return c


def account_is_owner(s: str) -> bool:
    c = read_session(s) if s else None
    return bool(c and c.get("o") and OWNER_EMAILS)


def session_owner(s: str) -> bool:
    return cf_chat.runpod_ready() and account_is_owner(s)


def _id_claims(tok: str) -> dict:
    # Google 토큰 창구에서 TLS로 바로 받은 id_token이라 서명 확인 없이 내용을 읽어도 됨(Google OpenID 문서). 받는 쪽(aud)·발급처(iss)는 확인
    try:
        return json.loads(_b64d(tok.split(".")[1]).decode("utf-8"))
    except Exception:  # noqa: BLE001
        return {}


class AcctLoginIn(BaseModel):
    code: str = Field(min_length=10, max_length=1000)


class SessIn(BaseModel):
    s: str = Field(min_length=20, max_length=2000)


class AcctPushIn(BaseModel):
    s: str = Field(min_length=20, max_length=2000)
    data: dict


def _acct_user(s: str) -> dict:
    c = read_session(s)
    if not c:
        raise HTTPException(status_code=401, detail="로그인이 끝났어요. 다시 로그인해 주세요.")
    if not acct_store.ready():
        raise HTTPException(status_code=503, detail="서버 저장소 준비 중")
    return c


@app.post("/acct/login")
def acct_login(body: AcctLoginIn, request: Request):
    check_rate_limit(client_ip(request))
    if not _SESSION_KEY:
        raise HTTPException(status_code=503, detail="로그인 준비 중")
    d = _google_token({"code": body.code, "grant_type": "authorization_code", "redirect_uri": "postmessage"})
    c = _id_claims(str(d.get("id_token") or ""))
    if not c.get("sub") or c.get("aud") != GOOGLE_CLIENT_ID or c.get("iss") not in ("accounts.google.com", "https://accounts.google.com"):
        log(f"[로그인] 실패: {d.get('error') or 'id_token 없음'}")
        raise HTTPException(status_code=400, detail="Google 로그인에 실패했어요. 다시 눌러 주세요.")
    uid = hashlib.sha256(("qb|" + str(c["sub"])).encode("utf-8")).hexdigest()[:32]
    email = str(c.get("email") or "").lower()
    owner = bool(email) and c.get("email_verified") in (True, "true") and email in OWNER_EMAILS
    name = str(c.get("name") or c.get("given_name") or "")[:60]
    photo = str(c.get("picture") or "")[:400]
    s = make_session({"u": uid, "n": name, "p": photo, "o": 1 if owner else 0, "exp": int(time.time()) + SESSION_DAYS * 86400})
    log("[로그인] 성공" + (" (주인)" if owner else ""))
    return {"s": s, "name": name, "photo": photo, "owner": owner, "store": acct_store.ready()}


@app.post("/acct/pull")
def acct_pull(body: SessIn, request: Request):
    check_rate_limit(client_ip(request))
    c = _acct_user(body.s)
    try:
        data, updated = acct_store.load(c["u"])
    except acct_store.StoreError as e:
        log(f"[계정] 불러오기 실패: {e}")
        raise HTTPException(status_code=502, detail="서버 저장소에 잠시 연결할 수 없어요")
    return {"data": data, "updated": updated}


@app.post("/acct/push")
def acct_push(body: AcctPushIn, request: Request):
    check_rate_limit(client_ip(request))
    c = _acct_user(body.s)
    if not isinstance(body.data.get("convs"), list):
        raise HTTPException(status_code=400, detail="대화 묶음 모양이 아니에요")
    try:
        updated = acct_store.save(c["u"], body.data)
    except acct_store.TooBig:
        raise HTTPException(status_code=413, detail="대화가 너무 많아 서버에 다 담을 수 없어요. 오래된 대화를 지워 주세요.")
    except acct_store.StoreError as e:
        log(f"[계정] 저장 실패: {e}")
        raise HTTPException(status_code=502, detail="서버 저장소에 잠시 연결할 수 없어요")
    return {"ok": True, "updated": updated}


@app.post("/acct/delete")
def acct_delete(body: SessIn, request: Request):
    check_rate_limit(client_ip(request))
    c = _acct_user(body.s)
    try:
        acct_store.delete(c["u"])
    except acct_store.StoreError as e:
        log(f"[계정] 지우기 실패: {e}")
        raise HTTPException(status_code=502, detail="서버 저장소에 잠시 연결할 수 없어요")
    log("[계정] 서버 대화 모두 지움")
    return {"ok": True}


# ---------------------------------------------------------
# 주인 확인 (2026-11-14) — RunPod 모델은 주인 돈이 나가서 주인 계정(OWNER_EMAILS)으로 로그인했을 때만 보이고 쓸 수 있다.
# 페이지가 Drive 로그인 권한을 보내면 Google Drive about(user.emailAddress)로 이메일을 확인. 토큰·이메일은 저장·로그 안 함(해시로 결과만 50분)
# ---------------------------------------------------------
_owner_cache: dict = {}
_owner_lock = threading.Lock()


def is_owner(token: str) -> bool:
    if not token or not OWNER_EMAILS or not cf_chat.runpod_ready():
        return False
    h = hashlib.sha256(token.encode("utf-8")).hexdigest()
    now = time.time()
    with _owner_lock:
        hit = _owner_cache.get(h)
    if hit and hit[0] > now:
        return hit[1]
    ok = False
    try:
        req = urllib.request.Request("https://www.googleapis.com/drive/v3/about?fields=user(emailAddress)",
                                     headers={"Authorization": "Bearer " + token})
        with urllib.request.urlopen(req, timeout=10) as r:
            email = str((json.loads(r.read().decode("utf-8")).get("user") or {}).get("emailAddress") or "").lower()
        ok = bool(email) and email in OWNER_EMAILS
    except Exception as e:  # noqa: BLE001
        log(f"[주인 확인] 실패: {type(e).__name__}")
    with _owner_lock:
        for k in [k for k, v in _owner_cache.items() if v[0] < now]:
            del _owner_cache[k]
        _owner_cache[h] = (now + (3000 if ok else 60), ok)
    log(f"[주인 확인] {'주인' if ok else '주인 아님'}")
    return ok


class OwnerIn(BaseModel):
    gd: str = Field(default="", max_length=4096)
    s: str = Field(default="", max_length=2000)


@app.post("/owner")
def owner_check(body: OwnerIn, request: Request):
    check_rate_limit(client_ip(request))
    account_owner = account_is_owner(body.s)
    models = []
    if cf_chat.runpod_ready() and (account_owner or is_owner(body.gd)):
        models.append({"key": RUNPOD_KEY, "label": RUNPOD_LABEL})
    if account_owner and nvidia_chat.ready():
        models.extend({"key": key, "label": label} for key, (label, _) in nvidia_chat.MODELS.items())
    return {"owner": bool(models), "models": models}


class SchoolImgIn(BaseModel):
    s: str = Field(default="", max_length=2000)
    label: str = Field(default="", max_length=120)


@app.post("/school/img")
def school_img(body: SchoolImgIn, request: Request):
    # 저장된 대화를 다시 열면 학교 기출 문항 그림이 없음(그림은 대화 기록에 안 넣음) → 페이지가 문항 이름으로 다시 받음. 주인만 (2026-11-26)
    check_rate_limit(client_ip(request))  # 2026-11-28 사용자 '전체 허용' → 주인 확인 없음
    it = school.find_label(body.label)
    pics = school.pictures(it) if it else []
    if not pics:
        raise HTTPException(status_code=404, detail="그 문항에 붙일 그림이 없어요")
    return pics[0]  # {src, alt, full?} — 도형만이면 full 없음 (2026-11-26)


@app.post("/owner/warm")
def owner_warm(body: OwnerIn, request: Request):
    # 모델을 고르는 순간 서버를 미리 깨움 (질문을 쓰는 동안 1분 안팎의 깨어나는 시간을 넘김)
    check_rate_limit(client_ip(request))
    if not (session_owner(body.s) or is_owner(body.gd)):
        raise HTTPException(status_code=403, detail="주인 계정으로 로그인했을 때만 쓸 수 있어요")
    threading.Thread(target=cf_chat.runpod_warm, daemon=True).start()
    return {"ok": True}


@app.post("/title")
def make_title(body: TitleIn, request: Request):
    # 대화 목록 제목: Gemma 4가 첫 말의 중심 내용을 짧게 (2026-11-10 사용자 요청). 안 되면 빈 제목 → 페이지는 첫 말 그대로
    check_rate_limit(client_ip(request))
    if not cf_chat.ready():
        return {"title": ""}
    try:
        title = cf_chat.make_title(body.message, body.reply)
    except Exception:  # noqa: BLE001 — 제목은 없어도 되는 것
        title = ""
    log(f"[제목] 질문 {len(body.message)}자 → 제목 {len(title)}자")  # 제목·질문 내용은 남기지 않는다
    return {"title": title}


# ---------------------------------------------------------
# 답 맡아 두기 (2026-11-11 사용자: "만들어지고 있는 대화에서 새로고침하거나 창 닫으면 사라져")
# 페이지가 보낸 rid로, 답을 다 만들면 서버 메모리에 15분 동안만 둔다(디스크·로그에 안 남김). 다시 연 페이지가 /chat/result/{rid}로 찾아감
# ---------------------------------------------------------
RID_RE = re.compile(r"[A-Za-z0-9_-]{16,48}")
RESULT_TTL = 900
results: dict = {}  # rid → (시각, "running" 또는 답 dict)
results_lock = threading.Lock()


def _result_put(rid: str, val) -> None:
    now = time.time()
    with results_lock:
        for k in [k for k, (t0, _) in results.items() if now - t0 > RESULT_TTL]:
            del results[k]
        if len(results) > 300:  # 넘치면 오래된 것부터
            for k in sorted(results, key=lambda k: results[k][0])[:100]:
                del results[k]
        results[rid] = (now, val)


@app.get("/chat/result/{rid}")
def chat_result(rid: str):
    # 조회만 하는 가벼운 요청이라 횟수 제한(1분 20번)에 넣지 않는다 — 3초마다 물어봐도 대화가 막히지 않게
    if not RID_RE.fullmatch(rid):
        raise HTTPException(status_code=404, detail="없음")
    with results_lock:
        hit = results.get(rid)
    if not hit or time.time() - hit[0] > RESULT_TTL:
        raise HTTPException(status_code=404, detail="없음")
    if hit[1] == "running":
        return JSONResponse({"status": "running"}, status_code=202)
    return {"status": "done", "result": hit[1]}


@app.post("/chat")
def chat(body: ChatIn, request: Request):
    # Preview answers are not put in the anonymous resume cache.
    rid = body.rid if body.model not in nvidia_chat.MODELS and RID_RE.fullmatch(body.rid) else ""
    if rid:
        _result_put(rid, "running")
    try:
        out = _chat_core(body, request)
    except HTTPException as e:
        if rid:
            _result_put(rid, {"error": e.status_code, "detail": e.detail if isinstance(e.detail, str) else ""})
        raise
    except Exception:
        if rid:
            _result_put(rid, {"error": 500, "detail": ""})
        raise
    if rid:
        _result_put(rid, out)
    return out


# ---------------------------------------------------------
# 실시간 답 (2026-11-22 사용자: 실시간 답 '1번') — /chat과 같은 일을 다른 스레드에서 하면서, 모델이 쓰는 글을 0.1초마다 흘려보냄(SSE)
#  data: {"t": 지금까지 보일 글} 여러 번 → data: {"final": /chat과 같은 답} 또는 {"error": 상태 번호, "detail": 글}
#  15초마다 ': ping'(중간 장치가 조용한 연결을 끊지 않게). 페이지는 이 통로가 없으면(옛 서버) /chat으로
# ---------------------------------------------------------
@app.post("/chat/stream")
def chat_stream(body: ChatIn, request: Request):
    state = {"t": None, "done": None}

    def sink(txt):
        state["t"] = txt

    def work():
        cf_chat._stream_sink.set(sink)  # 이 스레드에서 부르는 답 본문 호출만 흘림
        try:
            res = {"final": chat(body, request)}
        except HTTPException as e:
            res = {"error": e.status_code, "detail": e.detail if isinstance(e.detail, str) else ""}
        except Exception:  # noqa: BLE001
            res = {"error": 500, "detail": ""}
        state["done"] = res

    threading.Thread(target=work, daemon=True).start()

    def gen():
        sent, ping = None, time.time()
        while True:
            t, done = state["t"], state["done"]
            if t is not None and t != sent:
                sent = t
                yield "data: " + json.dumps({"t": t}, ensure_ascii=False) + "\n\n"
            if done is not None:
                yield "data: " + json.dumps(done, ensure_ascii=False) + "\n\n"
                return
            if time.time() - ping > 15:
                ping = time.time()
                yield ": ping\n\n"
            time.sleep(0.1)

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _nvidia_preview(body: ChatIn, request: Request):
    if not account_is_owner(body.s):
        raise HTTPException(status_code=403, detail="실험 모델은 주인 계정으로 로그인하면 쓸 수 있어요.")
    if not nvidia_chat.ready():
        raise HTTPException(status_code=400, detail="실험 모델의 NVIDIA API 키가 아직 설정되지 않았어요.")
    text = body.message.strip()
    if len(text) > nvidia_chat.MAX_TEXT:
        raise HTTPException(status_code=400, detail="실험 모델은 한 번에 2만 자까지 보낼 수 있어요.")
    if body.files:
        raise HTTPException(status_code=400, detail="실험 모델은 문서 파일을 받지 않아요.")
    if body.images:
        if body.model != "mistral" or len(body.images) != 1:
            raise HTTPException(status_code=400, detail="이미지는 Mistral Large 4에 한 장만 보낼 수 있어요.")
        image = body.images[0]
        if len(image) > MAX_IMAGE_CHARS or not IMAGE_URL.fullmatch(image) or image.startswith("data:image/gif;"):
            raise HTTPException(status_code=400, detail="JPG, PNG 또는 WebP 이미지를 올려 주세요.")
        text = text or ATTACH_DEFAULT
    if not text:
        raise HTTPException(status_code=400, detail="빈 메시지")
    check_rate_limit(client_ip(request))
    if not nvidia_in_flight.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="다른 실험 모델 답변이 끝난 뒤 다시 보내 주세요.")
    try:
        # 2026-11-29: 앞 대화도 함께 + /chat/stream이면 쓰는 대로 사이트에(cf_chat과 같은 sink)
        return nvidia_chat.reply(body.model, text, body.images, body.think, body.history, sink=cf_chat._stream_sink.get())
    except nvidia_chat.Unavailable as e:
        log(f"[{body.model}] NVIDIA preview failed ({e.status or 'connection/response'})")
        if e.status in (401, 403):
            why = "NVIDIA API 키나 모델 접근 권한을 확인해 주세요."
        elif e.status in (402, 429):
            why = "NVIDIA 무료 사용 한도에 도달했거나 모델이 바빠요. 나중에 다시 시도해 주세요."
        else:
            why = "NVIDIA 모델이 답을 보내지 못했어요. 잠시 뒤에 다시 시도해 주세요."
        raise HTTPException(status_code=429, detail=why) from None
    finally:
        nvidia_in_flight.release()


nvidia_in_flight = threading.BoundedSemaphore(1)


def _chat_core(body: ChatIn, request: Request):
    if body.model in nvidia_chat.MODELS:
        return _nvidia_preview(body, request)
    # 글자 수 제한 없음 (2026-11-10). Gemma 4는 줄바꿈을 살려서(코드·긴 글), 기본 모델은 한 줄로 펴서 앞부분만
    raw = body.message.replace("\r\n", "\n").replace("\r", "\n")
    flat = " ".join(raw.split())
    if body.model in SMART_KEYS:
        text = re.sub(r"\n{3,}", "\n\n", "\n".join(line.rstrip() for line in raw.strip().split("\n")))
    else:
        text = flat[:BASIC_INPUT_CHARS]
    attached = bool(body.images or body.files)
    if attached:
        if body.model not in SMART_KEYS:
            raise HTTPException(status_code=400, detail="그림·파일 첨부는 Nova G·GPT-OSS에서만 할 수 있어요")
        if body.model in (GROQ_KEY, RUNPOD_KEY) and body.images:  # 내 서버(RunPod)는 빨리 깨어나려고 글 전용으로 띄움 (2026-11-14)
            raise HTTPException(status_code=400, detail="그림은 Nova G에서만 볼 수 있어요")
        for u in body.images:
            if len(u) > MAX_IMAGE_CHARS or not IMAGE_URL.match(u):
                raise HTTPException(status_code=400, detail="그림 파일을 읽을 수 없어요 (jpg·png·webp·gif, 큰 그림은 줄여서)")
        if not text:
            text = ATTACH_DEFAULT  # 그림만 올리고 말없이 보내도 설명해 주기
    if not text:
        raise HTTPException(status_code=400, detail="빈 메시지")
    check_rate_limit(client_ip(request))
    slot = gemma_in_flight if body.model in SMART_KEYS else in_flight
    if not slot.acquire(blocking=False):
        # 503이 아니라 429: 페이지는 503을 '서버 꺼짐'으로 보여 준다.
        raise HTTPException(status_code=429, detail="잠시 후 다시 시도")
    try:
        t0 = time.time()
        # 기본 모델로 대화할 때만: 주인이 가르친 말이면 그 답을 바로 (다른 모델을 고른 방문자에겐 그 모델 답 그대로)
        answer = taught.get(teach_norm(text)) if body.model == "latest" else None
        # 지식 질문 → 위키백과 요약(+출처). Gemma 4는 위키 첫 문장보다 스스로 더 잘 답해서 건너뜀(2026-11-08 사용자: "위키 때문에 멍청해 보인다")
        wiki = None if answer or body.model in SMART_KEYS or len(text) > MAX_INPUT_CHARS else wiki_search.lookup(text)
        extra = None  # Gemma 4 웹 검색 출처 {"sources": [...], "searched": 검색어}
        if answer:
            reply, kept = answer, 0
        elif wiki:
            reply, kept = wiki["reply"], 0
        elif body.model in SMART_KEYS:
            if (body.model == GEMMA_KEY and not cf_chat.ready()) or (body.model == GROQ_KEY and not cf_chat.groq_ready()):
                raise HTTPException(status_code=400, detail="없는 모델")
            if body.model == RUNPOD_KEY and not (session_owner(body.s) or is_owner(body.gd)):
                raise HTTPException(status_code=403, detail="이 모델은 주인 계정으로 로그인했을 때만 쓸 수 있어요")
            args = dict(think=body.think, memory=body.memory, location=body.location.model_dump() if body.location else None,
                        style=body.style, instructions=body.instructions, older=[str(o)[:200] for o in body.older],
                        browser=bool(body.browser) and body.model in (GEMMA_KEY, RUNPOD_KEY),
                        browser_recent=bool(body.browser_recent),  # 브라우저 도구는 Gemma만(행동 형식 학습)
                        owner=bool((read_session(body.s) or {}).get("o")) if body.s else False)  # 주인 학교 기출 (2026-11-26)
            try:
                if body.model == RUNPOD_KEY:
                    try:
                        reply, extra = cf_chat.reply(text, body.history, body.images, body.files, provider="runpod", **args)
                    except cf_chat.Busy as re_:
                        # 내 서버가 안 되면(크레딧 끝·깨어나기 실패) Nova G가 대신
                        if not cf_chat.ready():
                            raise
                        reply, extra = cf_chat.reply(text, body.history, body.images, body.files, **args)
                        why_r = "내 서버 크레딧이 다 됐거나 바빠서" if isinstance(re_, cf_chat.QuotaError) else "내 서버가 제때 깨어나지 못해서"
                        reply = f"({why_r} Nova G가 대신 답해요.)\n\n{reply}"
                        extra = dict(extra or {}, fallback="runpod→gemma")
                elif body.model == GROQ_KEY:
                    try:
                        reply, extra = cf_chat.reply(text, body.history, body.images, body.files, provider="groq", **args)
                    except cf_chat.Busy as ge:
                        # Groq 무료 한도(분당·하루 토큰)에 걸리거나 안 되면 Gemma 4가 대신 (그것도 안 되면 아래에서 기본 모델)
                        if not cf_chat.ready():
                            raise
                        reply, extra = cf_chat.reply(text, body.history, body.images, body.files, **args)
                        why_g = "GPT-OSS 무료 사용량이 잠시 꽉 차서" if isinstance(ge, cf_chat.QuotaError) else "GPT-OSS가 잠시 응답하지 않아서"
                        reply = f"({why_g} Nova G가 대신 답해요.)\n\n{reply}"
                        extra = dict(extra or {}, fallback="groq→gemma")
                else:
                    # 그림·파일 첨부와 웹 검색은 Gemma 4만 (2026-11-09 사용자 요청)
                    reply, extra = cf_chat.reply(text, body.history, body.images, body.files, **args)
            except cf_chat.TooLong:
                raise HTTPException(status_code=400, detail="글이 너무 길어서 Nova G가 한 번에 다 읽을 수 없어요. 몇 번에 나눠서 보내 주세요.")
            except cf_chat.Busy as e:
                # Gemma 4가 안 되면 (열쇠 막힘·오늘 사용량 끝·Cloudflare 오류) 글 질문은 기본 모델이 대신 답한다 — 사이트가 '바빠요'로 멈추지 않게
                # (2026-11-10 사용자: "최우선으로 고쳐. 항상 서버 깨우면 나오게" — Cloudflare 열쇠가 다시 만들어져 하루 동안 '바빠요'만 나옴)
                q = cf_chat.usage()
                if isinstance(e, cf_chat.AuthError):
                    why = "Nova G 연결 열쇠에 문제가 있어서"
                elif isinstance(e, cf_chat.QuotaError) or q["left"] <= 0:
                    why = "오늘 Nova G 무료 사용량을 다 써서(한국 시각 오전 9시에 다시 채워져요)"
                else:
                    why = "Nova G가 잠시 응답하지 않아서"
                if attached:  # 그림·파일은 기본 모델이 못 본다 → 503이면 페이지가 '꺼짐'으로 보여 주므로 429로
                    raise HTTPException(status_code=429, detail=f"{why} 지금은 그림·파일을 볼 수 없어요. 조금 뒤에 다시 시도해 주세요.")
                reply, kept = make_reply(get_model("latest"), body.history, flat[:BASIC_INPUT_CHARS])
                reply = f"({why} 기본 모델 QueryBot the Best가 대신 답해요.)\n\n{reply}"
                extra = {"fallback": type(e).__name__}
            else:
                kept = min(len(body.history), cf_chat.HISTORY_TURNS) // 2
        else:
            m = get_model(body.model)
            reply, kept = make_reply(m, body.history, text)
    finally:
        slot.release()
    kind = " (가르친 답)" if answer else " (위키백과)" if wiki else ""
    if attached:
        kind += f" [그림 {len(body.images)}·파일 {len(body.files)}]"
    if extra and extra.get("searched"):
        kind += f" [검색 {len(extra.get('sources', []))}건]"  # 검색어는 방문자가 쓴 말이라 로그에 남기지 않는다
    if extra and extra.get("thought"):
        kind += f" [생각 {extra['thought']['seconds']}초]"
    if extra and (extra.get("remember") or extra.get("forget")):
        kind += f" [기억 +{len(extra.get('remember') or [])} −{len(extra.get('forget') or [])}]"  # 기억 내용은 남기지 않는다
    if body.location:
        kind += " [위치]"  # 좌표·동네 이름은 남기지 않는다
    if extra and extra.get("browser_task"):
        kind += " [브라우저 도구로]"  # 할 일 내용은 남기지 않는다
    if extra and extra.get("fallback"):
        kind += " [GPT-OSS 한도·오류 → Nova G가 대신]" if extra["fallback"] == "groq→gemma" else " [RunPod 실패 → Nova G가 대신]" if extra["fallback"] == "runpod→gemma" else f" [Gemma 실패 → 기본 모델: {extra['fallback']}]"
    log(f"[{body.model}] 질문 {len(text)}자, 앞 대화 {kept}턴 → 답 {len(reply)}자{kind} ({time.time() - t0:.1f}초)")
    out = {"reply": reply, "kept_turns": kept}
    if answer:
        out["taught"] = True
    if wiki:
        out["source"] = wiki["url"]
    if extra:
        # 페이지는 source가 있으면 '위키백과 답' 카드로 그리므로 웹 검색 출처는 sources(목록)로 따로 준다
        out["sources"] = extra.get("sources", [])[:10]
        if extra.get("searched"):
            out["searched"] = extra["searched"]
        if extra.get("thought"):
            out["thought"] = extra["thought"]  # {seconds, summary(한국어 요약), asked(사용자가 정한 초)}
        if extra.get("remember"):
            out["remember"] = extra["remember"]  # 페이지가 이 브라우저에 저장할 새 기억
        if extra.get("forget"):
            out["forget"] = extra["forget"]  # 페이지가 지울 기억(취향이 바뀌었거나 잊으라고 함, 2026-11-22)
        if extra.get("fallback"):
            out["fallback"] = extra["fallback"]  # Gemma 4 대신 기본 모델이 답함 (AuthError·QuotaError·Busy)
        if extra.get("browser_task"):
            out["browser_task"] = extra["browser_task"]  # 페이지가 확장(쿼리봇 브라우저 도구)과 /agent/step으로 실제로 함 (2026-11-22)
        if extra.get("kb_images"):
            out["kb_images"] = extra["kb_images"][:2]  # 주인 학교 기출 문항 그림(data URL) — 페이지가 답 위에 보여 줌 (2026-11-26)
        if extra.get("ask_location"):
            out["ask_location"] = True  # 위치를 몰라 지역을 물음 → 페이지가 답 아래에 '위치 공유 켜기' 단추 (2026-11-14)
    if body.model == GEMMA_KEY:
        out["quota"] = cf_chat.usage()  # 페이지가 '오늘 남은 사용량'을 바로 고침
    return out



# Answer ratings and operator-only review.
import feedback_routes
feedback_routes.register(app, read_session, check_rate_limit, client_ip)
import agent_step  # 브라우저 도구 에이전트 한 단계 — 확장 '쿼리봇 브라우저 도구'와 함께 (2026-11-22)
agent_step.register(app, session_owner, is_owner, client_ip)

if __name__ == "__main__":
    log(f"서버 시작: 0.0.0.0:{PORT}")
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="warning")

