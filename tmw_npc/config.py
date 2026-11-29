"""Configuration loading: JSON file plus environment overrides.

Resolution order (lowest to highest precedence):

1. Built-in ``DEFAULTS``.
2. JSON config file. The path comes from the ``--config`` argument,
   else ``TMW_NPC_CONFIG``, else ``./npc-config.json`` when it exists.
3. Environment variables listed in ``ENV_OVERRIDES``.
4. ``TMW_*`` credentials env vars, applied by
   :func:`tmw_mcp.credentials.load_credentials` for the game login.

Secrets stay out of the file: the game password lives in the
``credentials_file`` (tmw-mcp format) and the LLM token is read from
the environment variable named by ``llm_token_env``.
"""

import json
import logging
import os

from .chatlogic import DEFAULT_SYSTEM_PROMPT

log = logging.getLogger(__name__)

DEFAULT_CONFIG_PATH = 'npc-config.json'

DEFAULTS: dict = {
    # Path to a tmw-mcp credentials.json holding username, password
    # and optionally server/port/world/char_name.
    'credentials_file': 'credentials.json',

    # Character the bot plays. Falls back to char_name in the
    # credentials file. Required.
    'char_name': '',

    # LLM backend (OpenAI-compatible chat completions).
    'llm_endpoint': 'https://inference.hetzner.com/v1/chat/completions',
    'llm_model': 'Qwen/Qwen3.6-35B-A3B-FP8',
    'llm_token_env': 'HETZNER_INFERENCE_TOKEN',
    'llm_timeout': 30.0,
    'api_debug_log': True,
    # Send chat_template_kwargs.enable_thinking=false. On by default:
    # reasoning traces only slow a chat NPC down.
    'llm_disable_thinking': True,

    # Afterthought pass: this many idle seconds after a quick reply,
    # a thinking-enabled call on a separate worker decides whether a
    # follow-up line is worth saying. New input cancels the pending
    # pass for that conversation.
    'afterthought': True,
    'afterthought_delay': 20.0,
    'afterthought_timeout': 120.0,

    # Personality. system_prompt_file wins over system_prompt when set
    # and readable. The literal {name} is replaced by the char name.
    'system_prompt': DEFAULT_SYSTEM_PROMPT,
    'system_prompt_file': '',

    # Behavior switches.
    'reply_to_whispers': True,
    'reply_to_mentions': True,
    # Prefix public replies with "Sender:" so it is clear who is
    # being addressed.
    'address_in_public': True,
    # Sender names that never get a reply, case-insensitive.
    'ignore_senders': [],

    # Rate limiting.
    'min_reply_interval': 5.0,   # seconds between any two replies
    'sender_cooldown': 15.0,     # seconds between public replies to one sender
    'whisper_cooldown': 5.0,     # seconds between whisper replies to one sender
    'debounce_seconds': 1.5,     # gather burst messages before replying
    'max_queue_seconds': 120.0,  # drop messages queued longer than this
    'history_length': 8,         # context messages kept per sender
    'ambient_lines': 8,          # recent public chat lines in context; 0 off
    'chime_interval': 120.0,     # seconds between ambient chime-in
                                 # checks; 0 disables
    'max_reply_chars': 200,      # Outgoing chat budget in UTF-8 bytes
    # Circuit breaker: after this many consecutive LLM errors the bot
    # logs off and probes the endpoint on an interval until it works.
    'llm_fail_threshold': 3,
    'llm_probe_interval': 300.0,

    # Tool use: the model acts through OpenAI-style tool calls mapped
    # onto tmw-mcp commands (say, emote, walk, ...). tool_allow=None
    # uses the built-in safe default set.
    'use_tools': True,
    'agent_enabled': True,
    'agent_idle_seconds': 180,
    # None places the task checkpoint alongside memory_file, empty disables persistence.
    'agent_file': None,
    'tool_allow': None,
    'max_tool_calls': 6,        # tool calls executed per completion
    'tool_rounds': 1,         # follow-up calls for query tool results
    'reply_retries': 1,       # re-ask the model when a reply is garbled

    # Long-term memory: the remember tool writes facts here, and they
    # are injected into the prompt of later conversations.
    'memory_file': 'npc-memory.json',
    'memory_max_facts': 24,

    # Ambient wandering around the login position.
    'wander': True,
    'wander_min_interval': 90.0,
    'wander_max_interval': 300.0,
    'wander_radius': 4,
    'shop_max_purchase_gp': 500,

    # Reconnect backoff after the map connection drops.
    'reconnect_delay': 5.0,
    'reconnect_max_delay': 300.0,
}

# (env var, config key, cast)
ENV_OVERRIDES: list[tuple[str, str, object]] = [
    ('TMW_NPC_CREDENTIALS_FILE', 'credentials_file', str),
    ('TMW_NPC_CHAR_NAME', 'char_name', str),
    ('TMW_NPC_LLM_ENDPOINT', 'llm_endpoint', str),
    ('TMW_NPC_LLM_MODEL', 'llm_model', str),
    ('TMW_NPC_LLM_TOKEN_ENV', 'llm_token_env', str),
    ('TMW_NPC_SYSTEM_PROMPT', 'system_prompt', str),
    ('TMW_NPC_SYSTEM_PROMPT_FILE', 'system_prompt_file', str),
    ('TMW_NPC_MIN_REPLY_INTERVAL', 'min_reply_interval', float),
    ('TMW_NPC_SENDER_COOLDOWN', 'sender_cooldown', float),
    ('TMW_NPC_WHISPER_COOLDOWN', 'whisper_cooldown', float),
    ('TMW_NPC_AMBIENT_LINES', 'ambient_lines', int),
    ('TMW_NPC_CHIME_INTERVAL', 'chime_interval', float),
    ('TMW_NPC_LLM_FAIL_THRESHOLD', 'llm_fail_threshold', int),
    ('TMW_NPC_LLM_PROBE_INTERVAL', 'llm_probe_interval', float),
    ('TMW_NPC_REPLY_RETRIES', 'reply_retries', int),
]


def load_config(path: str | None = None) -> dict:
    """Return the effective configuration dict."""
    cfg = dict(DEFAULTS)

    if path is None:
        path = os.environ.get('TMW_NPC_CONFIG')
    if path is None and os.path.exists(DEFAULT_CONFIG_PATH):
        path = DEFAULT_CONFIG_PATH

    if path:
        try:
            with open(path) as f:
                file_cfg = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            raise ValueError(f'Cannot read config file {path}: {e}')
        if not isinstance(file_cfg, dict):
            raise ValueError(f'Config file {path} must contain a JSON object')
        cfg.update(file_cfg)

    for var, key, cast in ENV_OVERRIDES:
        val = os.environ.get(var)
        if val is None or val == '':
            continue
        try:
            cfg[key] = cast(val)
        except (TypeError, ValueError):
            log.warning('Bad value for %s=%r', var, val)

    return cfg


def resolve_system_prompt(cfg: dict) -> str:
    """Return the system prompt text, honoring system_prompt_file."""
    path = cfg.get('system_prompt_file') or ''
    if path:
        try:
            with open(path) as f:
                return f.read()
        except OSError as e:
            log.warning('Cannot read system_prompt_file %s: %s', path, e)
    return cfg.get('system_prompt') or DEFAULT_SYSTEM_PROMPT


def llm_token(cfg: dict) -> str:
    """Read the LLM bearer token from the configured env var."""
    var = cfg.get('llm_token_env') or 'HETZNER_INFERENCE_TOKEN'
    token = os.environ.get(var, '')
    if not token:
        raise ValueError(
            f'LLM token not set: export {var} or set llm_token_env')
    return token
