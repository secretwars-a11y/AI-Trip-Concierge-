"""
set_webhook.py

Run this once whenever your public URL changes (every time you
restart ngrok in development, since the free tier gives you a new
URL each time).

Usage:
    python set_webhook.py
"""

import asyncio
import os

from dotenv import load_dotenv
load_dotenv()

from telegram_client import set_webhook

PUBLIC_BASE_URL = os.environ["PUBLIC_BASE_URL"]
WEBHOOK_SECRET = os.environ["TELEGRAM_WEBHOOK_SECRET"]


async def main():
    result = await set_webhook(PUBLIC_BASE_URL, WEBHOOK_SECRET)
    print("Telegram response:", result)
    print(f"\nWebhook registered at: {PUBLIC_BASE_URL}/webhook")


if __name__ == "__main__":
    asyncio.run(main())
