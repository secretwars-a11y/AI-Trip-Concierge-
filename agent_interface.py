import time
from typing import Dict, List, Optional, Tuple

from RAG_Pipeline import answer_query

MAX_HISTORY_MESSAGES = 20  # keep memory bounded on small servers

_conversation_history: Dict[int, List[Dict[str, str]]] = {}
_user_locations: Dict[int, Tuple[float, float]] = {}


def set_user_location(chat_id: int, lat: float, lon: float) -> str:
    _user_locations[chat_id] = (lat, lon)
    return (
        "Got your location 📍 Now ask me something like "
        "\"What can I visit near me?\""
    )


def get_agent_response(chat_id: int, user_message: str) -> str:

    history = _conversation_history.setdefault(chat_id, [])

    if user_message.strip().lower() in ("/start", "start"):
        reply = (
            "Hey! I'm your trip concierge for this stay. "
            "Ask me about food, things to do, destinations, "
            "or anything about your trip. Share your location "
            "if you want suggestions near you."
        )
        history.append({"role": "user", "content": user_message})
        history.append({"role": "assistant", "content": reply})
        del history[:-MAX_HISTORY_MESSAGES]
        return reply

    history.append({"role": "user", "content": user_message})

    lat, lon = _user_locations.get(chat_id, (None, None))

    try:
        start_time = time.time()
        response = answer_query(
            query=user_message,
            conversation_history=history[:-1],
            user_lat=lat,
            user_lon=lon,
        )
        print(f"RAG pipeline took: {time.time() - start_time:.2f} seconds")

        reply = getattr(response, "content", response)
        if not isinstance(reply, str) or not reply.strip():
            reply = "Sorry, I couldn't find an answer to that."

    except Exception as e:
        print(f"Module B error: {e!r}")
        reply = (
            "Sorry, I ran into a problem while processing "
            "your request. Please try again."
        )

    history.append({"role": "assistant", "content": reply})
    del history[:-MAX_HISTORY_MESSAGES]

    return reply
