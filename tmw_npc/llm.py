"""Minimal OpenAI-compatible chat completions client (stdlib only).

Talks to any endpoint that accepts
``POST {model, messages}`` and returns ``choices[0].message.content``,
for example the Hetzner inference API at
``https://inference.hetzner.com/api/v1/chat/completions``.
"""

import json
import logging
import urllib.error
import urllib.request

log = logging.getLogger(__name__)


class LlmError(Exception):
    """Raised when the chat completions call fails."""


class ChatClient:
    def __init__(self, endpoint: str, model: str, token: str,
                 timeout: float = 30.0):
        self.endpoint = endpoint
        self.model = model
        self.token = token
        self.timeout = timeout

    def complete(self, messages: list[dict]) -> str:
        """Send ``messages`` and return the assistant reply text."""
        body = json.dumps({
            'model': self.model,
            'messages': messages,
        }).encode('utf-8')
        req = urllib.request.Request(
            self.endpoint,
            data=body,
            headers={
                'Authorization': f'Bearer {self.token}',
                'Content-Type': 'application/json',
            },
            method='POST',
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read())
        except urllib.error.HTTPError as e:
            snippet = ''
            try:
                snippet = e.read()[:200].decode('utf-8', errors='replace')
            except Exception:
                pass
            raise LlmError(f'HTTP {e.code} from LLM endpoint: {snippet}')
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise LlmError(f'LLM request failed: {e}')
        except json.JSONDecodeError as e:
            raise LlmError(f'LLM returned invalid JSON: {e}')

        try:
            content = data['choices'][0]['message']['content']
        except (KeyError, IndexError, TypeError):
            raise LlmError(f'Unexpected LLM response shape: {data!r:.200}')
        if not isinstance(content, str) or not content.strip():
            raise LlmError('LLM returned an empty reply')
        return content
