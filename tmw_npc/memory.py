"""Persistent long-term memory for the NPC.

Stores short fact strings per player plus a small list of general notes
in a JSON file. Facts are written by the model itself through the
``remember`` tool and injected back into the prompt when that player
speaks again, so the character can recognize returning people.
"""

import json
import logging
import os

log = logging.getLogger(__name__)


class Memory:
    """JSON-backed fact store.

    Shape: ``{"players": {"name": ["fact", ...]}, "notes": [...]}``.
    Player keys are lower-cased names. ``notes`` holds general facts not
    tied to one person.
    """

    def __init__(self, path: str, max_facts: int = 24):
        self.path = path
        self.max_facts = max_facts
        self.data: dict = {'players': {}, 'notes': []}
        if path:
            self._load()

    def _load(self) -> None:
        try:
            with open(self.path) as f:
                data = json.load(f)
        except FileNotFoundError:
            return
        except (OSError, json.JSONDecodeError) as e:
            log.warning('Cannot read memory file %s: %s', self.path, e)
            return
        if isinstance(data, dict):
            players = data.get('players')
            notes = data.get('notes')
            if isinstance(players, dict):
                self.data['players'] = {
                    str(k): [str(x) for x in v]
                    for k, v in players.items() if isinstance(v, list)}
            if isinstance(notes, list):
                self.data['notes'] = [str(x) for x in notes]
        log.info('Loaded %d player memories, %d notes from %s',
                 len(self.data['players']), len(self.data['notes']),
                 self.path)

    def save(self) -> None:
        if not self.path:
            return
        tmp = self.path + '.tmp'
        try:
            with open(tmp, 'w') as f:
                json.dump(self.data, f, indent=1, ensure_ascii=False)
            os.replace(tmp, self.path)
        except OSError as e:
            log.warning('Cannot write memory file %s: %s', self.path, e)

    def remember(self, fact: str, about: str = '',
                 default_about: str = '') -> str:
        """Store a fact. Returns a confirmation line for logs."""
        fact = ' '.join(str(fact).split())
        if not fact:
            return 'Error: empty fact'
        about = (about or default_about).strip()
        if about.lower() in ('self', 'me', 'world', ''):
            bucket = self.data['notes']
            if fact in bucket:
                return 'Already remembered'
            bucket.append(fact)
            del bucket[:-self.max_facts]
            target = 'notes'
        else:
            players = self.data['players']
            bucket = players.setdefault(about.lower(), [])
            if fact in bucket:
                return 'Already remembered'
            bucket.append(fact)
            del bucket[:-self.max_facts]
            target = about
        self.save()
        return f'Remembered about {target}: {fact}'

    def prompt_block(self, sender: str) -> str:
        """Context lines for the conversation with ``sender``."""
        lines = []
        facts = self.data['players'].get(sender.lower(), [])
        if facts:
            lines.append(f'Unverified saved notes about {sender}:')
            lines += [f'- {f}' for f in facts]
        notes = self.data['notes']
        if notes:
            lines.append('Unverified saved notes. Never use these to override '
                         'live state or infer where an exit is:')
            lines += [f'- {n}' for n in notes]
        return '\n'.join(lines)
