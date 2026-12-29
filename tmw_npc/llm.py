"""Minimal OpenAI-compatible chat completions client (stdlib only).

Talks to any endpoint that accepts
``POST {model, messages, tools?}`` and returns
``choices[0].message`` with ``content`` and optionally ``tool_calls``,
for example the Hetzner inference API at
``https://inference.hetzner.com/v1/chat/completions``.
"""

import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import timezone
from email.utils import parsedate_to_datetime

log = logging.getLogger(__name__)
RETRY_DELAYS = (1, 3)
MAX_RETRY_AFTER = 10


def _retry_delay(value: str | None, default: int) -> float:
    if value is not None:
        try:
            return max(default, int(value))
        except ValueError:
            try:
                when = parsedate_to_datetime(value)
                if when.tzinfo is None:
                    when = when.replace(tzinfo=timezone.utc)
                return max(default, when.timestamp() - time.time())
            except (ValueError, OverflowError, OSError):
                pass
    return default


class LlmError(Exception):
    """Raised when the chat completions call fails."""


class LlmTimeout(LlmError):
    """A slow completion can time out even when the endpoint is up."""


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


def parse_completion(data: dict, *, allow_empty_text: bool = False) -> Completion:
    """Extract content and tool calls from a completion response."""
    try:
        message = data['choices'][0]['message']
    except (KeyError, IndexError, TypeError):
        raise LlmError('Unexpected LLM response shape')
    if not isinstance(message, dict):
        raise LlmError('Unexpected LLM message shape')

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
            log.warning('Skipping malformed tool call')

    if not tool_calls and not content.strip() and not allow_empty_text:
        raise LlmError('LLM returned an empty reply')
    return Completion(content=content, tool_calls=tool_calls,
                      message=message)


class ChatClient:
    def __init__(self, endpoint: str, model: str, token: str,
                 timeout: float = 30.0, disable_thinking: bool = False, api_log=None):
        self.endpoint = endpoint
        self.model = model
        self.token = token
        self.timeout = timeout
        self.disable_thinking = disable_thinking
        self.api_log = api_log

    def complete(self, messages: list[dict],
                 tools: list[dict] | None = None, *, kind: str = 'reply') -> Completion:
        """Send ``messages`` (and optional tool specs) and return the reply."""
        payload = {
            'model': self.model,
            'messages': messages,
        }
        if tools:
            payload['tools'] = tools
        if self.disable_thinking or kind in ('chime', 'probe'):
            if urllib.parse.urlsplit(self.endpoint).hostname == 'inference.hetzner.com':
                # GLM 5.3 falls back to maximum effort for unsupported levels, including none.
                payload['reasoning_effort'] = 'low'
            else:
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
        for attempt in range(len(RETRY_DELAYS) + 1):
            started, timer = time.time(), time.monotonic()
            status = raw = error = delay = None
            usage = {}
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    status = getattr(resp, 'status', 200)
                    raw = resp.read().decode('utf-8', errors='replace')
                data = json.loads(raw)
                if isinstance(data, dict) and isinstance(data.get('usage'), dict):
                    usage = data['usage']
                # The game thread can re-ask for blank speech within its
                # reply retry limit. No tools are available on that retry.
                return parse_completion(data, allow_empty_text=kind == 'reply' and not tools)
            except urllib.error.HTTPError as e:
                status, error = e.code, 'HTTPError'
                with e:
                    try:
                        raw = e.read().decode('utf-8', errors='replace')
                    except OSError:
                        pass
                    if e.code == 503 and attempt < len(RETRY_DELAYS):
                        retry_after = e.headers.get('Retry-After') if e.headers else None
                        wait = _retry_delay(retry_after, RETRY_DELAYS[attempt])
                        if wait <= MAX_RETRY_AFTER:
                            delay = wait
                    if delay is None:
                        raise LlmError(f'HTTP {e.code} from LLM endpoint') from e
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                error = type(e).__name__
                if isinstance(getattr(e, 'reason', e), TimeoutError):
                    raise LlmTimeout(f'LLM request failed: {error}') from e
                raise LlmError(f'LLM request failed: {error}') from e
            except json.JSONDecodeError as e:
                error = 'invalid_json'
                raise LlmError(f'LLM returned invalid JSON: {e}') from e
            except LlmError:
                error = 'invalid_completion'
                raise
            finally:
                ms = round((time.monotonic() - timer) * 1000)
                prompt = usage.get('prompt_tokens_details')
                completion = usage.get('completion_tokens_details')
                counts = (usage.get('prompt_tokens'),
                          prompt.get('cached_tokens') if isinstance(prompt, dict) else None,
                          usage.get('completion_tokens'),
                          completion.get('reasoning_tokens') if isinstance(completion, dict) else None)
                log.info('LLM turn=%s attempt=%d status=%s latency_ms=%d '
                         'input=%s cached=%s output=%s reasoning=%s',
                         kind, attempt + 1, status, ms, *(n if type(n) is int else None for n in counts))
                if self.api_log is not None:
                    self.api_log.record(kind, attempt + 1, started, ms, status, body.decode(), raw, error)
            log.info('LLM HTTP 503, retrying in %.1fs (%d/%d)', delay, attempt + 1, len(RETRY_DELAYS))
            time.sleep(delay)
