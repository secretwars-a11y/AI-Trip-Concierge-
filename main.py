import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from dotenv import load_dotenv
load_dotenv()

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool

import telegram_client
from agent_interface import get_agent_response, set_user_location

WEBHOOK_SECRET = os.environ["TELEGRAM_WEBHOOK_SECRET"]
RATE_LIMIT = int(os.environ.get("MAX_MESSAGES_PER_USER_PER_MINUTE", "10"))

# Render sets RENDER_EXTERNAL_URL automatically; PUBLIC_BASE_URL overrides it.
PUBLIC_BASE_URL = (os.environ.get("PUBLIC_BASE_URL") or os.environ.get("RENDER_EXTERNAL_URL") or "").rstrip("/")
AUTO_SET_WEBHOOK = os.environ.get("AUTO_SET_WEBHOOK", "true").lower() == "true"


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. Make sure the knowledge base exists (Render's disk is wiped on each deploy).
    try:
        from ingest import ensure_index
        from RAG_Pipeline import vectorstore
        await run_in_threadpool(ensure_index, vectorstore)
    except Exception as e:
        print(f"Vector store ingestion failed: {e!r}")

    # 2. Point Telegram at this server.
    if AUTO_SET_WEBHOOK and PUBLIC_BASE_URL:
        try:
            result = await telegram_client.set_webhook(PUBLIC_BASE_URL, WEBHOOK_SECRET)
            print(f"Webhook set to {PUBLIC_BASE_URL}/webhook: {result}")
        except Exception as e:
            print(f"Could not set webhook: {e!r}")

    yield


app = FastAPI(title="Trip Concierge - Module C", lifespan=lifespan)

_recent_messages: dict[int, deque] = defaultdict(deque)


def _is_rate_limited(chat_id: int) -> bool:
    now = time.time()
    window = _recent_messages[chat_id]
    while window and now - window[0] > 60:
        window.popleft()
    if len(window) >= RATE_LIMIT:
        return True
    window.append(now)
    return False


async def _safe_send(chat_id: int, text: str) -> None:
    try:
        await telegram_client.send_message(chat_id, text)
    except Exception as e:
        print(f"Failed to send Telegram message to {chat_id}: {e!r}")


async def _process_message(chat_id: int, user_text: str) -> None:
    # The RAG pipeline is synchronous; run it off the event loop.
    reply_text = await run_in_threadpool(get_agent_response, chat_id, user_text)
    await _safe_send(chat_id, reply_text)


@app.get("/")
@app.head("/")
async def health_check():
    """Simple endpoint to confirm the server is alive."""
    return {"status": "ok", "service": "trip-concierge-module-c"}


@app.post("/webhook")
async def telegram_webhook(
    request: Request,
    background_tasks: BackgroundTasks,
    x_telegram_bot_api_secret_token: str | None = Header(default=None),
):
    if x_telegram_bot_api_secret_token != WEBHOOK_SECRET:
        raise HTTPException(status_code=403, detail="Invalid secret token")

    update = await request.json()
    message = update.get("message") or update.get("edited_message")
    if not message or "chat" not in message:
        return {"ok": True}

    chat_id = message["chat"]["id"]

    if "location" in message:
        loc = message["location"]
        reply = set_user_location(chat_id, loc["latitude"], loc["longitude"])
        background_tasks.add_task(_safe_send, chat_id, reply)
        return {"ok": True}

    if "text" not in message:
        return {"ok": True}

    if _is_rate_limited(chat_id):
        background_tasks.add_task(
            _safe_send, chat_id, "You're sending messages a bit fast — try again in a moment."
        )
        return {"ok": True}

    # Answer Telegram immediately; do the slow LLM work after the response is sent.
    # This stops Telegram from re-sending the same update while we're still thinking.
    background_tasks.add_task(_process_message, chat_id, message["text"])
    return {"ok": True}
