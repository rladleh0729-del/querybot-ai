# QueryBot AI (클라우드 답변 서버)

querybot.kr/ai 페이지의 답변 서버. 직접 학습한 작은 한국어 GPT 모델을 Render에서 돌린다.

- `GET /health` — 상태와 모델 정보
- `POST /chat` — `{"message": "안녕"}` → `{"reply": "..."}`

## 모델 바꾸기

PC에서 `python make_cloud_model.py <best_checkpoint.pth> <spm_small_chat_gpt.model>` →
`model_files/` 안의 파일(model.pt.part01, 02 ..., spm_small_chat_gpt.model)을 GitHub 맨 위에 다시 올리면
(조각 수가 줄었으면 남은 옛 조각은 지운다)
Render가 자동으로 새로 배포한다.

### Owner-only NVIDIA Build preview

Set `QUERYBOT_NVIDIA_API_KEY` as a secret environment variable on Render
and restart/deploy the service. The existing signed Google login and
`OWNER_EMAILS` allowlist govern both discovery and chat; Google Drive
login alone does not enable these models. With no key, neither model is listed.
Use NVIDIA Build's free prototype endpoint only for private testing. Nova G
and its existing fallbacks are unchanged.

The preview sends the submitted message, the recent turns of the current
conversation (up to 10 lines / 40,000 characters, added 2026-11-29) and, with
Mistral Large 4, at most one attached image to NVIDIA. It does not send
saved memories, location, Google credentials or document attachments.
It does not silently fall back to a different model, and it does not use
QueryBot's browser tools or the anonymous answer-resume cache.
