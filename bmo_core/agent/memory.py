"""
Histórico de conversa em memória com janela deslizante.
"""

from collections import deque
from typing import Deque, Dict, List


class ConversationMemory:
    """Guarda apenas os últimos turnos da conversa ativa para manter o contexto recente."""

    def __init__(self, max_turns: int = 12):
        self.max_turns = max(0, int(max_turns))
        maxlen = self.max_turns * 2 if self.max_turns > 0 else 0
        self._messages: Deque[Dict[str, str]] = deque(maxlen=maxlen if maxlen > 0 else None)

    def add_turn(self, user_text: str, assistant_text: str) -> None:
        if self.max_turns <= 0:
            return
        self._messages.append({"role": "user", "content": user_text})
        self._messages.append({"role": "assistant", "content": assistant_text})

    def get_messages(self) -> List[Dict[str, str]]:
        if self.max_turns <= 0:
            return []
        return list(self._messages)

    def clear(self) -> None:
        self._messages.clear()

    def __len__(self) -> int:
        return len(self._messages)
