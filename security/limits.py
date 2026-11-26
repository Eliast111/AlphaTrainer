"""Rate limiter em janela deslizante, em memória ou partilhado via SQLite."""
import threading, time, sqlite3, os
from contextlib import closing
from pathlib import Path
from collections import defaultdict, deque

class RateLimitError(RuntimeError):
    pass

class RateLimiter:
    def __init__(self, limit=60, window_seconds=60, max_actors=10000, clock=None, storage_path=None):
        if (not isinstance(limit, int) or isinstance(limit, bool) or limit < 1
                or not isinstance(window_seconds, (int, float)) or isinstance(window_seconds, bool)
                or window_seconds <= 0 or not isinstance(max_actors, int) or max_actors < 1):
            raise ValueError("Configuracao de limite invalida.")
        self.limit = limit
        self.window = float(window_seconds)
        self.max_actors = max_actors
        self.clock = clock or time.monotonic
        self.storage_path = Path(storage_path) if storage_path else None
        self._events = defaultdict(deque)
        self._lock = threading.RLock()
        if self.storage_path:
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            with closing(self._connect()) as db:
                db.execute("CREATE TABLE IF NOT EXISTS rate_events (actor TEXT NOT NULL, event_time REAL NOT NULL)")
                db.execute("CREATE INDEX IF NOT EXISTS idx_rate_actor_time ON rate_events(actor, event_time)")
            try:
                os.chmod(self.storage_path, 0o600)
            except OSError:
                pass

    def _connect(self):
        db = sqlite3.connect(str(self.storage_path), timeout=15, isolation_level=None)
        db.execute("PRAGMA busy_timeout=15000")
        return db

    def check(self, actor):
        if not isinstance(actor, str) or not actor:
            raise ValueError("Identidade invalida.")
        now = self.clock()
        cutoff = now - self.window
        if self.storage_path:
            with closing(self._connect()) as db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("DELETE FROM rate_events WHERE event_time <= ?", (cutoff,))
                count = db.execute("SELECT COUNT(*) FROM rate_events WHERE actor = ?", (actor,)).fetchone()[0]
                if count >= self.limit:
                    db.execute("ROLLBACK")
                    raise RateLimitError("Limite de utilizacao excedido.")
                actors = db.execute("SELECT COUNT(DISTINCT actor) FROM rate_events").fetchone()[0]
                if actors >= self.max_actors:
                    db.execute("DELETE FROM rate_events WHERE actor IN (SELECT actor FROM rate_events GROUP BY actor ORDER BY MAX(event_time) ASC LIMIT ?)", (max(1, actors - self.max_actors + 1),))
                db.execute("INSERT INTO rate_events(actor, event_time) VALUES (?, ?)", (actor, now))
                db.execute("COMMIT")
                return count + 1
        with self._lock:
            events = self._events.get(actor)
            if events is None:
                if len(self._events) >= self.max_actors:
                    oldest = min(self._events, key=lambda key: self._events[key][-1] if self._events[key] else float("-inf"))
                    del self._events[oldest]
                events = self._events[actor]
            while events and now - events[0] >= self.window:
                events.popleft()
            if len(events) >= self.limit:
                raise RateLimitError("Limite de utilizacao excedido.")
            events.append(now)
            return len(events)
