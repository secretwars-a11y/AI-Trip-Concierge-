from RAG_Pipeline import answer_query
import time
from typing import Dict, List

"""
agent_interface.py

This is the ONE file the person building Module B needs to fill in.
Module C (this messaging layer) never talks to the LLM or the JSON
dataset directly -- it only ever calls `get_agent_response()` below.

That separation matters: it means Module C and Module B can be built,
tested, and demoed independently, and whoever owns Module B can swap
out the internals (change models, change RAG strategy, add tool
calling) without touching a single line of the bot/webhook code.

Replace the body of get_agent_response() with a real call into your
LLM + RAG pipeline. Until then, this stub lets you fully test the
Telegram bot end-to-end with fake but plausible responses.
"""

from typing import Dict, List


# Very small in-memory conversation history, keyed by Telegram chat_id.
# Module B's real implementation will likely replace this with
# whatever session/state store it uses (this is here so Module C has
# *something* to pass along, and so you can see the shape of the data
# Module B should expect).
_conversation_history: Dict[int, List[Dict[str, str]]] = {}


def get_agent_response(chat_id: int, user_message: str) -> str:

    history = _conversation_history.setdefault(chat_id, [])

    # Handle /start without sending it to RAG
    if user_message.strip().lower() in ("/start", "start"):

        reply = (
            "Hey! I'm your trip concierge for this stay. "
            "Ask me about food, things to do, destinations, "
            "or anything about your trip."
        )

        history.append({
            "role": "user",
            "content": user_message
        })

        history.append({
            "role": "assistant",
            "content": reply
        })

        return reply

    # Add current user message to history
    history.append({
        "role": "user",
        "content": user_message
    })

    try:

        start_time = time.time()

        response = answer_query(
            query=user_message,
            conversation_history=history[:-1]
        )

        print(f"RAG pipeline took: {time.time() - start_time:.2f} seconds")     

        reply = response.content

    except Exception as e:

        print(f"Module B error: {e}")

        reply = (
            "Sorry, I ran into a problem while processing "
            "your request. Please try again."
        )

    # Store assistant response
    history.append({
        "role": "assistant",
        "content": reply
    })

    return reply
