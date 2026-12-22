from collections import deque
from time import monotonic


class Conversation:
    def __init__(self):
        self._turns = deque(maxlen=6)
        self._last = None

    def clear(self):
        self._turns.clear()
        self._last = None

    def history(self) -> list[dict]:
        if self._last is not None and monotonic() >= self._last + 90 * 60:
            self.clear()
        return list(self._turns)

    def remember(self, question: str, result: dict, reference_time: str):
        self.history()
        self._turns.append({"question": question, "status": result["status"],
                            "answer": result["text"][:4000], "reference_time": reference_time})
        self._last = monotonic()
