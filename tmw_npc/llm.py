"""Minimal OpenAI-compatible chat completions client (stdlib only).

Talks to any endpoint that accepts
``POST {model, messages, tools?}`` and returns
``choices[0].message`` with ``content`` and optionally ``tool_calls``,
for example the Hetzner inference API at
``https://inference.hetzner.com/api/v1/chat/completions``.
"""

import json
import logging
import urllib.error
import urllib.request
from dataclasses import dataclass, field

log = logging.getLogger(__name__)


class LlmError(Exception):
    """Raised when the chat completions call fails."""


@dataclass
class ToolCall:
    """One tool call requested by the model."""
    id: str
    name: str
    arguments: dict
    arguments_ok: bool = True  # False when the JSON args did not parse


@dataclass
class Completion:
    """Parsed assistant message from a chat completion."""
    content: str                      # may be '' when only tools called
    tool_calls: list = field(default_factory=list)
    message: dict = field(default_factory=dict)  # raw, for follow-ups


def parse_completion(data: dict) -> Completion:
    """Extract content and tool calls from a completion response."""
    try:
        message = data['choices'][0]['message']
    except (KeyError, IndexError, TypeError):
        raise LlmError(f'Unexpected LLM response shape: {data!r:.200}')
    if not isinstance(message, dict):
        raise LlmError(f'Unexpected LLM message shape: {message!r:.200}')

    content = message.get('content') or ''
    tool_calls = []
    for tc in message.get('tool_calls') or []:
        try:
            fn = tc['function']
            raw_args = fn.get('arguments') or ''
            try:
                args = json.loads(raw_args) if raw_args else {}
                args_ok = isinstance(args, dict)
                args = args if args_ok else {}
            except json.JSONDecodeError:
                args, args_ok = {}, False
            tool_calls.append(ToolCall(
                id=tc.get('id') or f'call_{len(tool_calls)}',
                name=fn.get('name') or '',
                arguments=args, arguments_ok=args_ok))
        except (KeyError, TypeError, AttributeError):
            log.warning('Skipping malformed tool call: %r', tc)

    if not tool_calls and not content.strip():
        raise LlmError('LLM returned an empty reply')
    return Completion(content=content, tool_calls=tool_calls,
                      message=message)


class ChatClient:
    def __init__(self, endpoint: str, model: str, token: str,
                 timeout: float = 30.0, disable_thinking: bool = False):
        self.endpoint = endpoint
        self.model = model
        self.token = token
        self.timeout = timeout
        self.disable_thinking = disable_thinking

    def complete(self, messages: list[dict],
                 tools: list[dict] | None = None) -> Completion:
        """Send ``messages`` (and optional tool specs) and return the reply."""
        payload = {
            'model': self.model,
            'messages': messages,
        }
        if tools:
            payload['tools'] = tools
        if self.disable_thinking:
            # Qwen3 spends hundreds of hidden reasoning tokens before
            # answering; that turns a chat reply into a 15-30s wait.
            payload['chat_template_kwargs'] = {'enable_thinking': False}
        body = json.dumps(payload).encode('utf-8')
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

        return parse_completion(data)
