"""Simple caps so one visitor, or a busy day, can't run up the model bill.

The daily count lives in memory, so it restarts when the app does. It is a
seat belt, not a guarantee: keep a spending limit on the model account too.
"""

from __future__ import annotations

import os
import threading
from datetime import datetime, timezone

MAX_QUESTION_CHARS = 600
MAX_PER_VISIT = int(os.environ.get("MAX_QUESTIONS_PER_VISIT", "25"))
MAX_PER_DAY = int(os.environ.get("MAX_QUESTIONS_PER_DAY", "300"))


class DailyLimit:
    def __init__(self, limit: int = MAX_PER_DAY):
        self.limit = limit
        self._day = None
        self._used = 0
        self._lock = threading.Lock()

    def take(self) -> bool:
        """Use one question from today's allowance. False if none are left."""
        today = datetime.now(timezone.utc).date()
        with self._lock:
            if today != self._day:
                self._day, self._used = today, 0
            if self._used >= self.limit:
                return False
            self._used += 1
            return True
