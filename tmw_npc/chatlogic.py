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

# Asked some idle seconds after a quick reply, on a thinking-enabled
# call. The model either speaks one more line in character or answers
# literally NOTHING.
AFTERTHOUGHT_INSTRUCTION = (
    'You answered quickly. Take a moment to reflect on the '
    'conversation so far: is there something worth adding, clarifying '
    'or correcting? If yes, say ONLY that additional line, in '
    'character. If no, reply with exactly the word: NOTHING')

# Variant for tool-using mode: the extra line goes through say.
AFTERTHOUGHT_INSTRUCTION_TOOLS = (
    'You answered quickly. Take a moment to reflect on the '
    'conversation so far: is there something worth adding, clarifying '
    'or correcting? If yes, say it with the say tool (you may add an '
    'emote). If no, make no tool calls and reply with exactly the '
    'word: NOTHING')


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


def clean_reply(text: str, max_chars: int,
                char_name: str = '') -> str:
    """Make raw LLM output safe to send as one chat line.

    Strips surrounding quotes, a echoed ``OwnName:`` prefix, collapses
    newlines and whitespace, and truncates to ``max_chars``.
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
    text = ' '.join(text.split())
    if len(text) > max_chars:
        text = text[:max_chars].rstrip()
    return text


# Pseudo-tool syntax a model sometimes writes into reply text instead
# of emitting real tool calls: 'emote(happy) say hi', 'emote: happy',
# 'pickup: Bat Wing #3'. Only safe effect verbs are recognized.
_SALVAGE_VERBS = ('say', 'whisper', 'emote', 'sit', 'stand', 'face',
                  'walk', 'pickup', 'respawn', 'party_reply',
                  'remember')
_PSEUDO_RE = re.compile(
    r'\b(' + '|'.join(_SALVAGE_VERBS) + r')\s*(?:\(([^)]*)\)|:\s*)',
    re.IGNORECASE)
_BARE_SAY = re.compile(r'(say|whisper)\s+', re.IGNORECASE)


def parse_pseudo_actions(text: str) -> list | None:
    """Split reply text containing pseudo tool syntax into segments.

    Returns a list of (verb, arg) and ('text', str) tuples in order,
    or ``None`` when the text contains no pseudo call at all.
    """
    matches = list(_PSEUDO_RE.finditer(text))
    if not matches:
        return None
    parts = []

    def add_segment(seg):
        # A bare 'say ...'/'whisper ...' left between calls is speech.
        if seg[0] == 'text' and parts:
            m = _BARE_SAY.match(seg[1])
            if m:
                parts.append((m.group(1).lower(), seg[1][m.end():]))
                return
        parts.append(seg)

    pos = 0
    for i, m in enumerate(matches):
        head = text[pos:m.start()].strip()
        if head:
            add_segment(('text', head))
        verb = m.group(1).lower()
        if m.group(2) is not None:      # verb(args)
            arg = m.group(2).strip()
            pos = m.end()
        else:                            # verb: rest up to next call
            end = matches[i + 1].start() if i + 1 < len(matches) \
                else len(text)
            arg = text[m.end():end].strip()
            pos = end
        parts.append((verb, arg))
    tail = text[pos:].strip()
    if tail:
        add_segment(('text', tail))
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
    conversations stay attributable. ``context`` (e.g. remembered
    facts) is folded into the system message; some endpoints reject
    any system message that is not the first and only one.
    """
    content = f'{sender}: ' + '\n'.join(texts)
    if context:
        system_prompt += '\n\n' + context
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
