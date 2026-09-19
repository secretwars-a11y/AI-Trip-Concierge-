"""
main.py

The Presentation Layer (Module C).

Flow for every incoming Telegram message:
    Telegram  --POST-->  /webhook  --calls-->  agent_interface.get_agent_response()
                                    --sends reply via-->  telegram_client.send_message()

Run locally with:
    uvicorn main:app --reload --port 8000

Then expose it publicly (e.g. with ngrok) and point Telegram's webhook
at it using set_webhook.py -- see README.md for the full walkthrough.
"""

import os
import time
from collections import defaultdict, deque

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, Request, Header, HTTPException

import telegram_client
from agent_interface import get_agent_response

app = FastAPI(title="Trip Concierge - Module C")

WEBHOOK_SECRET = os.environ["TELEGRAM_WEBHOOK_SECRET"]
RATE_LIMIT = int(os.environ.get("MAX_MESSAGES_PER_USER_PER_MINUTE", "10"))

# Flaw 6 mitigation: simple per-user rate limiting so a misbehaving
# client (or someone spamming the public webhook URL) can't run up
# your LLM API bill. In-memory is fine for a hackathon; swap for
# Redis if this ever needs to survive multiple server instances.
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


@app.get("/")
async def health_check():
    """Simple endpoint to confirm the server is alive."""
    return {"status": "ok", "service": "trip-concierge-module-c"}


@app.post("/webhook")
async def telegram_webhook(
    request: Request,
    x_telegram_bot_api_secret_token: str | None = Header(default=None),
):
    """
    Telegram POSTs every incoming update here.

    Security check: Telegram includes the secret token we registered
    via set_webhook() in a custom header on every request. If it's
    missing or wrong, this isn't really Telegram calling us -- reject it.
    This is what stops a random person from hitting your public URL
    directly and triggering LLM calls on your dime.
    """
    if x_telegram_bot_api_secret_token != WEBHOOK_SECRET:
        raise HTTPException(status_code=403, detail="Invalid secret token")

    update = await request.json()

    message = update.get("message")
    if not message or "text" not in message:
        # Telegram sends other update types too (edited messages, stickers,
        # etc.) -- we only care about plain text messages for the MVP.
        return {"ok": True}

    chat_id = message["chat"]["id"]
    user_text = message["text"]

    if _is_rate_limited(chat_id):
        await telegram_client.send_message(
            chat_id, "You're sending messages a bit fast — try again in a moment."
        )
        return {"ok": True}

    reply_text = get_agent_response(chat_id, user_text)
    await telegram_client.send_message(chat_id, reply_text)

    return {"ok": True}
