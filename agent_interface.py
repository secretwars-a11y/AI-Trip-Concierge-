from RAG_Pipeline import answer_query
import time
from typing import Dict, List
from typing import Dict, List

_conversation_history: Dict[int, List[Dict[str, str]]] = {}


def get_agent_response(chat_id: int, user_message: str) -> str:

    history = _conversation_history.setdefault(chat_id, [])

    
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

    
    history.append({
        "role": "assistant",
        "content": reply
    })

    return reply
