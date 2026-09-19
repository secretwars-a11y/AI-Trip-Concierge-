"""
telegram_client.py

Thin wrapper around Telegram's Bot API. Two responsibilities only:
  1. send_message()  -- push a reply back to a user
  2. set_webhook()    -- tell Telegram where to POST incoming messages

Nothing here knows about the LLM, the dataset, or business logic --
that separation keeps this file trivial to test and swap out later
(e.g. if you add WhatsApp, you'd add a whatsapp_client.py with the
same two functions and swap which one main.py imports).
"""

import os
import httpx

BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
API_BASE = f"https://api.telegram.org/bot{BOT_TOKEN}"


async def send_message(chat_id: int, text: str) -> None:
    """Send a plain-text message to a Telegram chat."""
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.post(
            f"{API_BASE}/sendMessage",
            json={"chat_id": chat_id, "text": text},
        )
        resp.raise_for_status()


async def set_webhook(public_url: str, secret_token: str) -> dict:
    """
    Register our server's public URL with Telegram so it starts
    forwarding incoming messages there as HTTP POSTs.

    Run this once (via set_webhook.py) whenever your public URL
    changes -- e.g. every time you restart ngrok during development,
    since ngrok free URLs change on every restart.
    """
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.post(
            f"{API_BASE}/setWebhook",
            json={
                "url": f"{public_url}/webhook",
                "secret_token": secret_token,
            },
        )
        resp.raise_for_status()
        return resp.json()
