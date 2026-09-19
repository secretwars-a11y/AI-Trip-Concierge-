import os
import httpx

BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
API_BASE = f"https://api.telegram.org/bot{BOT_TOKEN}"


async def send_message(chat_id: int, text: str) -> None:
    """Send a message to Telegram, splitting long responses into safe chunks."""

    MAX_LENGTH = 4000

    # Split the response into chunks
    chunks = [
        text[i:i + MAX_LENGTH]
        for i in range(0, len(text), MAX_LENGTH)
    ]

    async with httpx.AsyncClient(timeout=10) as client:

        for chunk in chunks:

            resp = await client.post(
                f"{API_BASE}/sendMessage",
                json={
                    "chat_id": chat_id,
                    "text": chunk,
                },
            )

            print("Telegram sendMessage:", resp.status_code, resp.text)

            resp.raise_for_status()


async def clear_pending_updates() -> dict:
    """
    Remove the current webhook and discard updates that Telegram
    has queued for this bot.
    """
    async with httpx.AsyncClient(timeout=10) as client:
        resp = await client.post(
            f"{API_BASE}/deleteWebhook",
            json={"drop_pending_updates": True},
        )
        resp.raise_for_status()
        return resp.json()


async def set_webhook(public_url: str, secret_token: str) -> dict:
    """
    Register our server's public URL with Telegram.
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
