"""Private rolling log of inference HTTP attempts, independent of chat history."""

import json
import logging
import os
import sqlite3
from contextlib import closing
from pathlib import Path

log = logging.getLogger(__name__)


class ApiLog:
    def __init__(self, directory, secrets):
        self.path = Path(directory) / 'requests.sqlite3'
        self.secrets = {s for s in secrets if s}

    def redact(self, text):
        # Raw JSON may escape a credential, including within serialized tool arguments.
        for secret in sorted(self.secrets, key=len, reverse=True):
            forms = {secret}
            for _ in range(2):
                forms |= {json.dumps(s, ensure_ascii=ascii_only)[1:-1]
                          for s in forms for ascii_only in (True, False)}
            for form in sorted(forms, key=len, reverse=True):
                text = text.replace(form, '[redacted]')
        return text

    def record(self, kind, attempt, started, latency_ms, status, request, response, error):
        try:
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            fd = os.open(self.path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
            try:
                os.fchmod(fd, 0o600)
            finally:
                os.close(fd)
            with closing(sqlite3.connect(self.path)) as db, db:
                db.execute('PRAGMA secure_delete=ON')
                db.execute('CREATE TABLE IF NOT EXISTS requests (id INTEGER PRIMARY KEY, '
                           'turn TEXT, attempt INTEGER, started REAL, latency_ms INTEGER, '
                           'status INTEGER, request TEXT, response TEXT, error TEXT)')
                db.execute('INSERT INTO requests VALUES (NULL,?,?,?,?,?,?,?,?)',
                           (kind, attempt, started, latency_ms, status, self.redact(request),
                            self.redact(response) if response is not None else None, error))
                db.execute('DELETE FROM requests WHERE id <= (SELECT MAX(id)-100 FROM requests)')
        except (OSError, sqlite3.Error) as exc:
            log.warning('API debug record unavailable (%s)', type(exc).__name__)
