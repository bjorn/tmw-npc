"""Two-tier reply rate limiter.

Limits how often the bot may speak at all (``min_interval`` between any
two replies) and how often a single sender may trigger a reply
(``sender_cooldown``). The clock is injectable so tests do not sleep.
"""

import time


class RateLimiter:
    def __init__(self, min_interval: float = 5.0,
                 sender_cooldown: float = 60.0, clock=time.monotonic):
        self.min_interval = min_interval
        self.sender_cooldown = sender_cooldown
        self.clock = clock
        # -inf so the very first reply is allowed even on a clock that
        # starts at 0 (e.g. a just-booted monotonic or a test clock).
        self._last_global = float('-inf')
        self._last_sender: dict[str, float] = {}

    def retry_after(self, sender: str | None = None,
                    cooldown: float | None = None) -> float:
        """Seconds until a reply is allowed. 0.0 means allowed now.

        ``cooldown`` overrides ``sender_cooldown`` for this check, e.g.
        a shorter cooldown for whispers.
        """
        now = self.clock()
        wait = self._last_global + self.min_interval - now
        if sender is not None:
            last = self._last_sender.get(sender)
            if last is not None:
                cd = self.sender_cooldown if cooldown is None else cooldown
                wait = max(wait, last + cd - now)
        return max(0.0, wait)

    def allow(self, sender: str | None = None,
              cooldown: float | None = None) -> bool:
        """True when a reply to ``sender`` may be sent right now."""
        return self.retry_after(sender, cooldown) <= 0.0

    def consume(self, sender: str | None = None) -> None:
        """Record that a reply is being sent now."""
        now = self.clock()
        self._last_global = now
        if sender is not None:
            self._last_sender[sender] = now
