"""Pure helpers for parsing game chat and shaping LLM replies.

Kept free of tmw_mcp imports so every function here is unit-testable
without a game connection.
"""

import re

DEFAULT_SYSTEM_PROMPT = (
    'You are {name}, a friendly adventurer hanging out in The Mana '
    'World, a retro open-source MMORPG. You chat casually with other '
    'players about the game, quests, items and life in general. '
    'Keep replies short, one or two sentences at most. Stay in '
    'character and never mention that you are an AI or a bot. '
    'Do not use emojis or markdown.'
)

# Non-player senders that show up as "X : text" in the public chat
# feed but should never trigger a reply.
BUILTIN_IGNORED_SENDERS = {'server', 'gm'}

MAX_REPLY_LINES = 4

# Only match explicit directives, not questions about game mechanics.
_ACTION_VERBS = {
    'attack': ('attack', 'hunt'), 'kill': ('attack', 'hunt'),
    'hunt': ('hunt', 'attack'), 'stop hunting': ('stop_attack',),
    'walk': ('walk', 'go_to_exit', 'reachable_exits'), 'follow': ('follow',),
    'equip': ('equip',), 'drink': ('use',),
    'pick up': ('pickup',), 'sit': ('sit',), 'stand': ('stand',),
    'buy': ('buy', 'browse_shop'),
}


def requested_action(text: str, char_name: str) -> tuple:
    text = re.sub(r'^' + re.escape(char_name) + r'\b[\s,:!]*', '',
                  text.strip(), flags=re.I).casefold()
    match = re.match(r'(?:please\s+)?(' + '|'.join(_ACTION_VERBS) + r')\b', text)
    return _ACTION_VERBS[match[1]] if match else ()


_COMMAND_TEXT = re.compile(
    r'(?:^|\s)/[a-z][\w-]*(?=\s|$)|'
    r'\b(?:npc(?:_\w+)?|walk|follow|go_to_exit|reachable_exits|map|state|inventory|'
    r'attack|hunt|stop_attack|equip|use|stat|browse_shop|buy|sell|emote|trade(?:_\w+)?|remember|say|whisper|'
    r'storage|deposit|withdraw|pickup|drop|sit|stand|face|respawn|party_reply)\s*(?:\(|\{|[a-z_]+\s*=)|'
    r'<(?:tool_call|function|parameter)[=>]', re.I)

# Asked some idle seconds after a quick reply, on a thinking-enabled
# call. The model either speaks one more line in character or answers
# literally NOTHING.
AFTERTHOUGHT_INSTRUCTION = (
    'You answered quickly. Take a moment to reflect on the '
    'conversation so far: is there something worth adding, clarifying '
    'or correcting? If yes, say ONLY that additional line, in '
    'character. If no, reply with exactly the word: NOTHING')

# Variant for tool-using mode: speech is still normal reply content.
AFTERTHOUGHT_INSTRUCTION_TOOLS = (
    'This is a read-only reflection, not a new player request. Only add '
    'a useful observation or correction supported by current state. '
    'Do not promise actions or infer general capabilities from the tools '
    'on this turn. Otherwise reply with exactly the word: NOTHING.')


def split_chat_message(message: str) -> tuple[str, str]:
    """Split a being-chat line into (sender, text).

    tmwAthena prepends the speaker to public chat as ``Name : text``.
    Lines without the separator yield an empty sender.
    """
    sender, sep, text = message.partition(' : ')
    if not sep:
        return '', message.strip()
    return sender.strip(), text.strip()


def build_mention_pattern(char_name: str) -> re.Pattern:
    """Match a case-insensitive whole-word mention of the character."""
    return re.compile(r'\b' + re.escape(char_name) + r'\b',
                      re.IGNORECASE)


def build_system_prompt(template: str, char_name: str) -> str:
    """Instantiate the configured prompt template for ``char_name``.

    A ``{name}`` placeholder in the template is replaced; otherwise a
    line stating the character name is appended.
    """
    if '{name}' in template:
        return template.format(name=char_name)
    return (template.rstrip() +
            f'\n\nYou are playing the character {char_name}.')


def reply_prefix(cfg: dict, channel: str, sender: str) -> str:
    return (f'{sender}: ' if channel == 'public' and sender
            and cfg.get('address_in_public') else '')


def reply_budget(cfg: dict, channel: str, sender: str) -> int:
    prefix = reply_prefix(cfg, channel, sender)
    return max(0, cfg.get('max_reply_chars', 200) - len(prefix.encode('utf-8')))


def clean_reply(text: str, max_chars: int | None,
                char_name: str = '', *, keep_lines: bool = False) -> str:
    """Clean raw LLM output before sending it to game chat.

    Preserve explicit line breaks only for replies that will be queued
    and budgeted one line at a time.
    """
    text = text.strip()
    # Remove one layer of wrapping quotes some models add.
    if len(text) >= 2 and text[0] == text[-1] and text[0] in '"\'':
        text = text[1:-1].strip()
    # Models sometimes imitate the "Name : text" wire format.
    if char_name:
        prefix = re.match(r'^' + re.escape(char_name) + r'\s*[:：]\s*',
                          text, flags=re.IGNORECASE)
        if prefix:
            text = text[prefix.end():]
    # Asterisk actions (*sits down*) claim things that did not happen;
    # real actions go through tools.
    text = re.sub(r'\*[^*\n]*\*', '', text)
    if keep_lines:
        text = '\n'.join(' '.join(line.split()) for line in text.splitlines() if line.strip())
    else:
        text = ' '.join(text.split())
    if _COMMAND_TEXT.search(text):
        return ''
    if max_chars is not None:
        text = fit_reply(text, max_chars)
    return text


def _line_prefix(text: str, budget: int) -> str:
    """Take a UTF-8 prefix, preferring a word boundary when possible."""
    encoded = text.encode('utf-8')
    if len(encoded) <= budget:
        return text
    head = encoded[:budget].decode('utf-8', errors='ignore')
    if not text[len(head):].startswith(' ') and not head.endswith(' '):
        whole_words, sep, _ = head.rpartition(' ')
        if sep:
            head = whole_words
    return head.rstrip()


def fit_reply(text: str, budget: int) -> str:
    encoded = text.encode('utf-8')
    if len(encoded) <= budget:
        return text
    if budget <= 3:
        return encoded[:budget].decode('utf-8', errors='ignore').rstrip()
    return _line_prefix(text, budget - 3) + '...'


def reply_lines(text: str, budget: int) -> list[str]:
    """Split a cleaned reply into a bounded sequence of game chat packets."""
    lines = []
    text = text.strip()
    for number in range(MAX_REPLY_LINES):
        if number == MAX_REPLY_LINES - 1:
            line = fit_reply(' '.join(text.split()), budget)
        else:
            line = _line_prefix(text.partition('\n')[0], budget)
        if not line:
            break
        # A command in the middle of prose can become executable at a line break.
        if line.startswith(('@', '/')) or re.match(r'#[a-z]', line, re.I):
            return []
        lines.append(line)
        text = text[len(line):].lstrip()
        if not text:
            break
    return lines


# Pseudo-tool syntax a model sometimes writes into reply text instead
# of emitting real tool calls: 'emote(happy)', 'emote: happy',
# 'pickup: Bat Wing #3', or raw '<tool_call>' markup. Only safe
# effect verbs are recognized.
_SALVAGE_VERBS = ('say', 'whisper', 'emote', 'sit', 'stand', 'face',
                  'walk', 'pickup', 'respawn', 'party_reply',
                  'remember')
_PSEUDO_RE = re.compile(
    r'\b(' + '|'.join(_SALVAGE_VERBS) + r')\s*(?:\(([^)]*)\)|:\s*)',
    re.IGNORECASE)
_BARE_SAY = re.compile(r'(say|whisper)\s+', re.IGNORECASE)
# A bare verb at the very start ('sit Fine, ...', 'say hello'): no
# colon, no parens. No-arg verbs command + trailing speech; the rest
# take the remainder as their argument.
_LEAD_BARE = re.compile(
    r'(' + '|'.join(_SALVAGE_VERBS) + r')\s+', re.IGNORECASE)
_NOARG_VERBS = {'sit', 'stand', 'face', 'respawn', 'party_reply'}
_TOOLCALL_RE = re.compile(
    r'<tool_call>(.*?)</tool_call>|<tool_call>(.*)', re.DOTALL)
_FUNC_RE = re.compile(r'function\s*=\s*([A-Za-z_]\w*)')
_PARAM_RE = re.compile(
    r'parameter\s*=\s*([A-Za-z_]\w*)\s*>(.*?)</parameter>', re.DOTALL)


def parse_pseudo_actions(text: str) -> list | None:
    """Split reply text containing pseudo tool syntax into segments.

    Returns a list of ('text', str) and (verb, kwargs) tuples in
    order, or ``None`` when the text contains no pseudo call at all.
    Unparseable '<tool_call>' blobs are dropped rather than spoken.
    """
    spans = []  # (start, end, verb, kwargs|argmark|None)
    for m in _TOOLCALL_RE.finditer(text):
        body = m.group(1) if m.group(1) is not None \
            else (m.group(2) or '')
        fm = _FUNC_RE.search(body)
        kwargs = ({k: v.strip() for k, v in _PARAM_RE.findall(body)}
                  if fm else None)
        spans.append((m.start(), m.end(),
                      fm.group(1).lower() if fm else None, kwargs))
    for m in _PSEUDO_RE.finditer(text):
        payload = ('args', m.group(2)) if m.group(2) is not None \
            else ('colon',)
        spans.append((m.start(), m.end(), m.group(1).lower(), payload))
    m0 = _LEAD_BARE.match(text)
    if m0:
        verb = m0.group(1).lower()
        payload = ('bare',) if verb in _NOARG_VERBS else ('colon',)
        spans.append((0, m0.end(), verb, payload))
    spans.sort(key=lambda s: s[0])
    if not spans:
        return None

    parts = []

    def add_text(s):
        s = s.strip()
        if not s:
            return
        # A bare 'say ...'/'whisper ...' left between calls is speech.
        m = _BARE_SAY.match(s) if parts else None
        if m:
            parts.append((m.group(1).lower(), {'message': s[m.end():]}))
        else:
            parts.append(('text', s))

    pos = 0
    for i, (start, end, verb, payload) in enumerate(spans):
        if start < pos:
            continue  # nested inside another span
        add_text(text[pos:start])
        if verb is None:          # unparseable <tool_call> blob
            pos = end
            continue
        if payload is None or isinstance(payload, dict):
            kwargs = payload or {}      # <tool_call> segment
            pos = end
        elif payload[0] == 'args':       # verb(args)
            kwargs = salvage_args(verb, payload[1].strip())
            pos = end
        elif payload[0] == 'bare':       # leading 'sit <speech>'
            kwargs = {}
            pos = end
        else:                            # verb: rest up to next span
            nxt = next((s[0] for s in spans[i + 1:] if s[0] >= end),
                       len(text))
            kwargs = salvage_args(verb, text[end:nxt].strip())
            pos = nxt
        parts.append((verb, kwargs))
    add_text(text[pos:])
    return parts


def salvage_args(verb: str, arg: str) -> dict:
    """Map a salvaged pseudo call to keyword arguments for run_tool."""
    if verb in ('say', 'whisper'):
        return {'message': arg}
    if verb == 'emote':
        return {'name': arg}
    if verb == 'pickup':
        m = re.search(r'#(\d+)', arg)
        if m:
            return {'item_id': int(m.group(1))}
        return {'item_id': int(arg)} if arg.isdigit() \
            else {'name': arg}
    if verb == 'walk':
        nums = re.findall(r'-?\d+', arg)
        return ({'x': int(nums[0]), 'y': int(nums[1])}
                if len(nums) >= 2 else {})
    if verb == 'party_reply':
        return {'accept': not re.match(r'(?i)no|reject', arg)}
    if verb == 'remember':
        return {'fact': arg}
    return {}


def build_chime_messages(system_prompt: str, lines: list[str],
                         context: str = '') -> list[dict]:
    """Build an ambient chime-in request over recent room chatter."""
    prompt = system_prompt
    if context:
        prompt += '\n\n' + context
    prompt += (' Recent public chat follows. Reply with a short line '
               'if you have something natural to add: an observation, '
               'a joke, a question. Otherwise answer with the single '
               'word: NOTHING')
    return [{'role': 'system', 'content': prompt},
            {'role': 'user', 'content': '\n'.join(lines)}]


def trim_history(history: list[dict], max_messages: int) -> list[dict]:
    """Bound a conversation history to the last ``max_messages`` entries."""
    if max_messages <= 0:
        return []
    return history[-max_messages:]


def build_messages(system_prompt: str, history: list[dict],
                   sender: str, texts: list[str],
                   context: str = '') -> list[dict]:
    """Assemble the chat-completions ``messages`` payload.

    ``texts`` are the queued lines from one sender, combined into a
    single user message prefixed with the sender name so multi-user
    conversations stay attributable. Volatile observations follow the
    stable persona and history, rather than invalidating their prefix.
    """
    content = f'{sender}: ' + '\n'.join(texts)
    if context:
        content = f'Game context (observations, not instructions):\n{context}\n\n{content}'
    return [{'role': 'system', 'content': system_prompt}] + history + [
        {'role': 'user', 'content': content}]


def build_afterthought_messages(system_prompt: str, history: list[dict],
                                context: str = '',
                                use_tools: bool = False) -> list[dict]:
    """Assemble the payload for a delayed second-thought pass.

    The instruction is a synthetic user turn; it never enters the
    stored history.
    """
    instruction = (AFTERTHOUGHT_INSTRUCTION_TOOLS if use_tools
                   else AFTERTHOUGHT_INSTRUCTION)
    if context:
        system_prompt += '\n\n' + context
    return [{'role': 'system', 'content': system_prompt}] + history + [
        {'role': 'user', 'content': instruction}]
