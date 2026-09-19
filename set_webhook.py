import asyncio
import os

from dotenv import load_dotenv
load_dotenv()

from telegram_client import set_webhook, clear_pending_updates

PUBLIC_BASE_URL = os.environ["PUBLIC_BASE_URL"]
WEBHOOK_SECRET = os.environ["TELEGRAM_WEBHOOK_SECRET"]


async def main():

    print("Clearing pending Telegram updates...")
    result = await clear_pending_updates()
    print("Delete webhook response:", result)

    print("\nRegistering webhook...")
    result = await set_webhook(PUBLIC_BASE_URL, WEBHOOK_SECRET)
    print("Set webhook response:", result)

    print(f"\nWebhook registered at: {PUBLIC_BASE_URL}/webhook")


if __name__ == "__main__":
    asyncio.run(main())
