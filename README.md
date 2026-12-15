# AI Trip Concierge 🧳🤖

An AI-powered travel planning assistant that lives inside Telegram. Users chat with the bot in plain language — asking questions about destinations, requesting full itineraries, or finding attractions near them — and a Retrieval-Augmented Generation (RAG) pipeline answers using a curated tourism knowledge base, not the model's raw imagination.

The project is split into two cooperating modules so that the messaging layer and the AI/reasoning layer can be built and tested independently:

- **Module C — Messaging Interface** (`main.py`, `telegram_client.py`, `agent_interface.py`, `set_webhook.py`): the presentation layer. Receives Telegram messages, forwards them to the agent, and sends the reply back.
- **Module B — RAG Pipeline** (`RAG_Pipeline.py`): the reasoning layer. Classifies each query, retrieves relevant context from a vector store, and generates grounded answers, itineraries, or nearby-place recommendations.

The two are connected by a single, intentionally narrow contract, described below.

---

## Table of Contents

- [How it works](#how-it-works)
- [Architecture](#architecture)
- [Repository layout](#repository-layout)
- [The Module B / Module C contract](#the-module-b--module-c-contract)
- [RAG pipeline in detail](#rag-pipeline-in-detail)
- [Getting started](#getting-started)
- [Environment variables](#environment-variables)
- [Running the bot](#running-the-bot)
- [Design notes & trade-offs](#design-notes--trade-offs)
- [Roadmap ideas](#roadmap-ideas)

---

## How it works

1. A user sends a message to the Telegram bot (e.g. *"Plan me a 3-day trip to Goa on a budget"*).
2. Telegram forwards that message as a webhook `POST` request to the FastAPI server (`main.py`).
3. The server verifies the request is genuinely from Telegram (via a shared secret token) and applies a simple per-user rate limit.
4. The message text is handed to `get_agent_response()` in `agent_interface.py` — the single function that bridges the messaging layer and the AI layer. It maintains an in-memory conversation history per `chat_id`, replies to `/start` with a canned greeting, and otherwise forwards the message (plus prior history) to the RAG pipeline's `answer_query()`, catching any exception so the bot always sends back a graceful message instead of failing silently.
5. Internally, the RAG pipeline:
   - Rewrites the message into a standalone query (resolving pronouns like "there" / "it" using conversation history).
   - Classifies the query as **qa**, **itinerary**, or **nearby**.
   - Retrieves relevant chunks from a Chroma vector store built from a tourism knowledge base.
   - Feeds the retrieved context into a purpose-built prompt (general Q&A, day-by-day itinerary planner, or distance-aware nearby-places finder) and generates a grounded response with an OpenAI chat model.
6. The reply is sent back to the user on Telegram.

The system is explicitly designed to **never invent facts** — every prompt instructs the model to answer only from the retrieved context and to say so plainly when the knowledge base doesn't have an answer.

## Architecture

```
Telegram User
     │
     ▼
Telegram Bot API  ──(webhook)──▶  FastAPI server (main.py)
                                        │
                                        ├─ verifies X-Telegram-Bot-Api-Secret-Token
                                        ├─ per-chat rate limiting
                                        │
                                        ▼
                    agent_interface.py  (conversation memory + contract)
                                        │
                                        ▼
                              RAG_Pipeline.py  (Module B)
                                        │
                        ┌───────────────┼────────────────┐
                        ▼               ▼                ▼
                  Query router    Contextualizer   Distance calculator
                  (qa / itinerary  (rewrites follow-  (geopy geodesic,
                   / nearby)       up questions)       lat/lon metadata)
                        │
                        ▼
              Chroma vector store (OpenAI embeddings)
                        │
                        ▼
              gpt-4.1-mini generates the final answer
                        │
                        ▼
              telegram_client.py sends the reply back
```

## Repository layout

| File | Module | Purpose |
|---|---|---|
| `main.py` | C | FastAPI app exposing a `/webhook` endpoint and a `/` health check. Verifies Telegram's secret token, rate-limits per chat, and calls the agent. |
| `telegram_client.py` | C | Sends messages back to Telegram and handles webhook registration calls. |
| `agent_interface.py` | C ↔ B | The seam between the two modules. Implements `get_agent_response()`: keeps per-`chat_id` conversation history in memory, handles `/start`, calls the RAG pipeline's `answer_query()` with that history, times the call, and falls back to a friendly error message if anything throws. See [the contract](#the-module-b--module-c-contract) below. |
| `set_webhook.py` | C | One-time script that tells Telegram where to POST incoming messages. |
| `RAG_Pipeline.py` | B | The RAG engine: query routing, contextualization, retrieval, and the three answer-generation chains (Q&A, itinerary, nearby). |
| `ingest.py` | B | Builds the Chroma vector store from `india_tourism_dataset.json` (one document per destination, with lat/lon metadata). Runs automatically on server start if the store is empty. |
| `render.yaml` | — | Render Blueprint for one-click deployment. |
| `requirements.txt` | — | Python dependencies for both modules. |
| `.gitignore` | — | Standard ignores (env files, virtualenvs, vector store cache, etc.). |

## The Module B / Module C contract

The two modules are deliberately decoupled through one function signature:

```python
def get_agent_response(chat_id: int, user_message: str) -> str:
    ...
```

- `main.py` (Module C) only ever calls this function — it never touches the RAG internals.
- `agent_interface.py` is now fully wired up (no longer a stub). Its current implementation:
  - Keeps an in-memory `_conversation_history` dict keyed by `chat_id`, so multi-turn context (needed for query contextualization in the RAG pipeline) survives across messages within a single run of the server.
  - Short-circuits `/start` (or `start`) with a fixed welcome message, without invoking the RAG pipeline.
  - For any other message, appends it to that chat's history, calls `answer_query(query=user_message, conversation_history=history[:-1])` from `RAG_Pipeline.py`, times how long the call takes (logged to stdout), and extracts `response.content` as the reply.
  - Wraps the RAG call in a `try/except` so that any failure in Module B (e.g. an OpenAI API error) is caught and turned into a graceful "I ran into a problem, please try again" reply instead of crashing the webhook handler.
  - Appends the assistant's reply to history as well, so the next turn has the full back-and-forth to work with.
- Because the history is stored in a plain Python dict in process memory, it resets whenever the server restarts and won't be shared across multiple server instances — fine for a single-instance demo, but a candidate for an external store (Redis, a database) in production.

This design keeps the two halves of the project independently testable while still allowing Module B to evolve (e.g. swapping in persistent history storage, tool-calling, etc.) without changing `main.py` at all.

## RAG pipeline in detail

`RAG_Pipeline.py` implements the "brain" of the concierge using [LangChain](https://python.langchain.com/), [Chroma](https://www.trychroma.com/) as the vector store, and OpenAI models for both embeddings and generation.

**1. Query contextualization** — Before anything else, the latest user message is rewritten into a standalone query using the conversation history, so that follow-ups like *"what about there?"* or *"add a beach to that"* are resolved into a complete question the retriever can actually search on.

**2. Query routing** — A structured-output LLM call (`ChatOpenAI.with_structured_output`) classifies the standalone query into exactly one of three types:

| Type | Meaning |
|---|---|
| `qa` | General questions about destinations, attractions, seasons, budget, accessibility, etc. |
| `itinerary` | Requests to create, modify, or plan a trip or day-by-day itinerary. |
| `nearby` | Requests for places near the user's current location, hotel, or another specified point. |

**3. Retrieval** — Two retrievers are configured against the same Chroma collection:
- A standard retriever (`k=5`) for Q&A and nearby lookups.
- A wider retriever (`k=12`) for itinerary generation, since planning a multi-day trip needs more source material than answering a single factual question.

**4. Generation** — Each query type has its own prompt template and chain:
- **QA chain** — answers strictly from retrieved context, refusing to invent attractions, prices, or facts.
- **Itinerary chain** — builds a day-by-day plan (morning / afternoon / evening) from the retrieved context, factoring in trip length, destination, budget, season, and accessibility, and states clearly when requested information isn't available in the knowledge base.
- **Nearby chain** — combines retrieval with `geopy.distance.geodesic` to compute real distances between the user's coordinates and candidate destinations, deduplicates by destination, filters by a maximum radius, and ranks results by proximity before letting the LLM phrase the final answer.

**5. Orchestration** — `answer_query(query, conversation_history, user_lat, user_lon)` ties all of the above together: it contextualizes the query, routes it, and dispatches to the matching chain, returning a plain-language response ready to be sent back to the user.

## Getting started

### Prerequisites

- Python 3.10+
- A Telegram account (to create a bot via [@BotFather](https://t.me/BotFather))
- An OpenAI API key (for embeddings and chat completion)
- [ngrok](https://ngrok.com/) (or any HTTPS tunnel) for local development, since Telegram requires a public HTTPS webhook URL

### 1. Clone the repository

```bash
git clone https://github.com/secretwars-a11y/AI-Trip-Concierge-.git
cd AI-Trip-Concierge-
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Create your Telegram bot

Message [@BotFather](https://t.me/BotFather) on Telegram, send `/newbot`, and follow the prompts. Copy the bot token it gives you.

### 4. Configure environment variables

Copy the example env file and fill in your values:

```bash
cp .env.example .env
```

Generate a webhook secret:

```bash
python -c "import secrets; print(secrets.token_hex(24))"
```

See [Environment variables](#environment-variables) below for the full list.

## Environment variables

| Variable | Required | Description |
|---|---|---|
| `TELEGRAM_BOT_TOKEN` | Yes | Token from BotFather. |
| `TELEGRAM_WEBHOOK_SECRET` | Yes | Random secret used to verify that incoming webhook calls really come from Telegram. |
| `PUBLIC_BASE_URL` | Yes (for webhook registration) | Publicly reachable HTTPS base URL (e.g. your ngrok URL) that Telegram will POST updates to. |
| `MAX_MESSAGES_PER_USER_PER_MINUTE` | No (default `10`) | Per-chat rate limit enforced in-memory by `main.py`. |
| `OPENAI_API_KEY` | Yes (for Module B) | Used by `RAG_Pipeline.py` for embeddings (`OpenAIEmbeddings`) and generation (`gpt-4.1-mini`). |

## Running the bot

1. **Start the server:**

   ```bash
   uvicorn main:app --reload --port 8000
   ```

2. **Expose it publicly (local dev only):**

   ```bash
   ngrok http 8000
   ```

   Copy the printed `https://....ngrok-free.app` URL into `PUBLIC_BASE_URL` in your `.env`.

   > ⚠️ Free ngrok URLs change on every restart — re-run the webhook registration step below whenever that happens.

3. **Register the webhook with Telegram:**

   ```bash
   python set_webhook.py
   ```

4. **Test it** — open your bot in Telegram and send it a message. Sending `/start` returns the canned welcome; anything else is routed through the RAG pipeline (query rewriting → routing → retrieval → generation), so make sure `OPENAI_API_KEY` is set. The Chroma vector store at `./chroma_db` is built from `india_tourism_dataset.json` automatically on first start (or run `python ingest.py --rebuild`). To use "near me" questions, share your location with the bot first.

## Deploying to Render

1. In Render, choose **New → Blueprint** and select this repository (it reads `render.yaml`).
2. Fill in `TELEGRAM_BOT_TOKEN`, `OPENAI_API_KEY` and `TELEGRAM_WEBHOOK_SECRET` (letters, digits, `_` and `-` only).
3. Deploy. On startup the server builds the knowledge base and registers the Telegram webhook at `https://<your-service>.onrender.com/webhook` automatically (using Render's `RENDER_EXTERNAL_URL`), so `set_webhook.py` isn't needed.

Notes: Render's disk is wiped on every deploy and restart, so the vector store is rebuilt each time (100 small embeddings, a fraction of a cent). On the free plan the service sleeps after ~15 minutes idle; the first message after that takes up to a minute while it wakes. Conversation history and shared locations are in memory, so they reset when it sleeps.

## Design notes & trade-offs

- **Telegram over WhatsApp:** WhatsApp's Business API requires Meta business verification and pre-approved templates for any message sent outside a 24-hour user-initiated window, which would block proactive notifications entirely. Telegram has no such restriction, making it a faster path to a working prototype. Migrating later just means writing a `whatsapp_client.py` with the same `send_message()` / webhook shape as `telegram_client.py`.
- **Security:** every incoming webhook request is validated against `TELEGRAM_WEBHOOK_SECRET` before any processing happens. Skipping this would let anyone who discovers the public URL send fake messages and burn through the OpenAI API quota.
- **Rate limiting:** enforced per user via `MAX_MESSAGES_PER_USER_PER_MINUTE`. The current implementation is in-memory, which is fine for a single-instance demo but would need to move to Redis (or similar shared store) to work correctly across multiple server instances.
- **Conversation memory:** `agent_interface.py` keeps chat history in a plain in-memory dictionary, the same trade-off as rate limiting above — it resets on restart and doesn't scale across instances, but it's simple and sufficient for prototyping the multi-turn contextualization behavior.
- **Grounded generation:** every prompt in `RAG_Pipeline.py` explicitly forbids the model from inventing destinations, prices, or facts not present in the retrieved context, and instructs it to say so when information is missing — prioritizing trustworthiness over completeness.

## Roadmap ideas

- Move conversation history from the in-memory `_conversation_history` dict to a persistent, shared store (e.g. Redis or a database) so it survives restarts and works across multiple server instances.
- Move rate limiting to the same kind of shared store for multi-instance deployments.
- Add a `whatsapp_client.py` to support WhatsApp alongside Telegram.
- Expand the tourism knowledge base and add an ingestion pipeline for new destinations.
- Add automated tests for the query router and the nearby-distance ranking logic.

---

*No license file is currently included in this repository — add one (e.g. MIT) if you intend for others to reuse this code.*
