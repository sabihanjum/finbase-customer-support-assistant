"""In-memory conversation history and follow-up query rewriting.

Conversation history is used SOLELY to resolve conversational references (e.g.,
"What about senior citizens?" or "And after 24 months?") into standalone search
queries. It is never treated as a source of financial facts — every answer still
performs a fresh knowledge-base retrieval and grounded generation.
"""

from __future__ import annotations

import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from app.config import settings


@dataclass
class ChatTurn:
    role: str  # "user" | "assistant"
    content: str
    timestamp: float = field(default_factory=time.time)


_FOLLOWUP_PATTERNS = re.compile(
    r"^(what about|how about|and for|and what|and if|and after|and before|"
    r"what if|is it|does it|are they|can i also|for senior|for them|in that case|"
    r"after \d+|before \d+|within \d+|for metal|for luxe|for neo|for physical|"
    r"same for|what else|tell me more)\b",
    re.I,
)


def is_likely_followup(question: str) -> bool:
    """Heuristic detecting elliptical questions that depend on prior context."""
    q = question.strip()
    if len(q.split()) <= 6:
        return True
    if _FOLLOWUP_PATTERNS.search(q):
        return True
    if re.search(r"\b(it|its|that|this|those|these|them|they)\b", q, re.I) and len(q.split()) <= 10:
        return True
    return False


def heuristic_rewrite(question: str, history: List[ChatTurn]) -> str:
    """Fallback standalone query rewriter when no LLM key is configured."""
    if not history or not is_likely_followup(question):
        return question
    last_user = next((t.content for t in reversed(history) if t.role == "user"), "")
    if not last_user:
        return question
    return f"{last_user} {question}".strip()


class ConversationMemory:
    """Thread-safe bounded LRU session store for multi-turn chat sessions."""

    def __init__(self, max_sessions: int = 200, max_turns: int | None = None) -> None:
        self.max_sessions = max_sessions
        self.max_messages = (max_turns or settings.MAX_HISTORY_TURNS) * 2
        self._sessions: OrderedDict[str, List[ChatTurn]] = OrderedDict()
        self._lock = threading.Lock()

    def get_history(self, conversation_id: Optional[str]) -> List[ChatTurn]:
        if not conversation_id:
            return []
        with self._lock:
            turns = self._sessions.get(conversation_id, [])
            if conversation_id in self._sessions:
                self._sessions.move_to_end(conversation_id)
            return list(turns)

    def append(self, conversation_id: Optional[str], user_msg: str, assistant_msg: str) -> None:
        if not conversation_id:
            return
        with self._lock:
            if conversation_id not in self._sessions:
                self._sessions[conversation_id] = []
                while len(self._sessions) > self.max_sessions:
                    self._sessions.popitem(last=False)
            turns = self._sessions[conversation_id]
            turns.append(ChatTurn(role="user", content=user_msg))
            turns.append(ChatTurn(role="assistant", content=assistant_msg))
            if len(turns) > self.max_messages:
                self._sessions[conversation_id] = turns[-self.max_messages :]
            self._sessions.move_to_end(conversation_id)

    def clear(self, conversation_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(conversation_id, None) is not None

    def active_sessions(self) -> int:
        with self._lock:
            return len(self._sessions)


conversation_memory = ConversationMemory()
