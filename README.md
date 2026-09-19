# Module C — Messaging Interface (Presentation Layer)

Receives Telegram messages, hands them to the agent (Module B), sends the
reply back. This module works standalone right now using a stub agent, so
you don't need to wait on Module B to build/test/demo this piece.

## What's in here

| File | Purpose |
|---|---|
| `main.py` | FastAPI server + `/webhook` endpoint. The core of Module C. |
| `telegram_client.py` | Sends messages / registers the webhook with Telegram. |
| `agent_interface.py` | **The only file Module B needs to edit.** Currently a stub. |
| `set_webhook.py` | Run once to tell Telegram where to send messages. |
| `requirements.txt` | Python dependencies. |
| `.env.example` | Copy to `.env` and fill in your values. |

## Setup (one-time)

1. **Create the bot.** Message [@BotFather](https://t.me/BotFather) on Telegram, send `/newbot`, follow the prompts. Copy the token it gives you.

2. **Install dependencies.**
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure environment.**
   ```bash
   cp .env.example .env
   ```
   Fill in `TELEGRAM_BOT_TOKEN` from step 1. Generate a `TELEGRAM_WEBHOOK_SECRET` with:
   ```bash
   python -c "import secrets; print(secrets.token_hex(24))"
   ```

4. **Run the server.**
   ```bash
   uvicorn main:app --reload --port 8000
   ```

5. **Expose it publicly (for local dev).** Telegram needs an HTTPS URL it can reach — your laptop isn't one, so use [ngrok](https://ngrok.com/):
   ```bash
   ngrok http 8000
   ```
   Copy the `https://....ngrok-free.app` URL it prints into `PUBLIC_BASE_URL` in your `.env`.

   > ⚠️ ngrok's free URLs change every time you restart it. You'll need to re-run step 6 below each time that happens.

6. **Register the webhook with Telegram.**
   ```bash
   python set_webhook.py
   ```

7. **Test it.** Open your bot in Telegram and send it a message. You should get a reply from the stub agent within a second or two.

## Handing off to Module B

Module B's owner only needs to look at **`agent_interface.py`**. The
function signature (`get_agent_response(chat_id: int, user_message: str) -> str`)
is the contract between the two modules — as long as that signature doesn't
change, Module B can rewrite everything inside it (swap in the real LLM
call, RAG lookup, tool-calling, whatever) without touching `main.py` at all.

## Notes for the team

- **Why Telegram, not WhatsApp:** WhatsApp's Business API requires Meta
  business verification and pre-approved message templates for anything
  sent outside a 24-hour user-initiated window — that would block Module D's
  proactive notifications entirely if we tried to build on it now. Telegram
  has no such restriction, which is why the plan calls for prototyping here.
  Swapping to WhatsApp later just means writing a `whatsapp_client.py` with
  the same `send_message()` / webhook shape.
- **Security:** every incoming webhook request is checked against
  `TELEGRAM_WEBHOOK_SECRET` before we do anything with it. Don't skip this —
  without it, anyone who finds your public ngrok URL could send fake
  messages and trigger LLM calls on our API quota.
- **Rate limiting:** capped per-user via `MAX_MESSAGES_PER_USER_PER_MINUTE`
  in `.env`. In-memory only — fine for a demo, would need Redis if this ran
  on multiple server instances.
