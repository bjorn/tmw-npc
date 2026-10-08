"""Tool surface for the NPC: schemas for the LLM plus dispatch.

Specs come from ``tmw_mcp.commands.TOOL_SPECS`` (shared with the MCP
server) filtered to an allowlist, plus a local ``remember`` tool handled
by the bot's memory store. Execution goes through
``tmw_mcp.commands.execute_tool_command`` against our own GameClient, on
the game thread.
"""

import logging

from tmw_mcp.commands import TOOL_SPECS, execute_tool_command
from tmw_mcp.items import item_name

from .chatlogic import clean_reply

log = logging.getLogger(__name__)

# Emote names -> ids from the client-data emotes.xml.
EMOTES = {
    'disgust': 0, 'surprise': 1, 'happy': 2, 'sad': 3, 'evil': 4,
    'wink': 5, 'angel': 6, 'blush': 7, 'tongue': 8, 'grin': 9,
    'upset': 10, 'perturbed': 11, 'speech': 12, 'blah': 13,
    'meow': 100, 'laugh': 101, 'cheerful': 102, 'love': 103,
    'money': 104, 'sleep': 105, 'rest': 106, 'bothered': 107,
    'afraid': 108, 'dead': 109, 'suspicious': 110, 'melancholy': 111,
    'facepalm': 112, 'angry': 113, 'headache': 114, 'bored': 115,
    'swear': 116, 'heart': 117, 'empty': 118, 'halloween': 119,
    'vicious': 120, 'joyful': 121, 'clever': 122, 'shy': 123,
    'alien': 124, 'troll': 125, 'pain': 126, 'tears': 127,
    'curious': 128,
}

# Commands safe for a social NPC. Excludes anything that can move items
# or zeny (trade/drop/use/buy/sell), combat, NPC dialogs, stats,
# 'online' (its packet polling would eat chat events meant for the
# main loop), and 'follow' (it is driven by tmw-mcp's run_auto_behaviors
# tick, which this loop does not run, so it would silently do nothing
# and could drag the NPC across maps).
# Commands safe for a social NPC. 'say' is deliberately absent: the
# model speaks through message content anyway, and advertising it
# only produced empty say({}) calls roughly half the time.
DEFAULT_TOOL_ALLOW = [
    'emote', 'sit', 'stand', 'face', 'walk', 'pickup', 'equip',
    'respawn', 'party_reply', 'state', 'inventory', 'map', 'remember',
]

# Commands whose results carry information the model may want to react
# to; their outputs are fed back for one follow-up turn.
QUERY_TOOLS = {'state', 'inventory', 'map'}

REMEMBER_SPEC = {
    'name': 'remember',
    'command': 'remember',
    'description': 'Store a fact worth remembering long-term, e.g. '
                   'something a player told you about themselves.',
    'parameters': {
        'type': 'object',
        'properties': {
            'fact': {'type': 'string',
                     'description': 'The fact to remember'},
            'about': {'type': 'string',
                      'description': 'Who or what it is about (a player '
                                     'name; omit for the current speaker, '
                                     'use "self" for general notes)'},
        },
        'required': ['fact'],
    },
}

_SPECS = {s['name']: s for s in TOOL_SPECS}

# Appended to the system prompt when tool use is enabled.
TOOL_USAGE_NOTE = (
    'You act in the game world by calling tools, but you speak in '
    'your normal reply text; it goes to the person you are talking '
    'to, so never prefix their name or write "say:" yourself. '
    'Physical actions only happen through tools: to sit, stand, '
    'walk, pick something up or show an emote, call that tool; '
    'writing *sits* or emote(happy) in your reply does nothing. You '
    'can call several tools in one turn, and still write your spoken '
    'reply as text in the same answer. Never announce an action in '
    'text without calling its tool in the same turn. Always pass '
    'every required '
    'argument; a call with missing arguments does nothing.')

TOOL_MEMORY_NOTE = (
    'Use the remember tool to store facts worth keeping about people '
    'you talk to, and to update them when something changes.')


def build_tool_specs(allow: list[str] | None,
                     with_memory: bool = True) -> list[dict]:
    """Return OpenAI-format tool specs for the allowed commands."""
    names = DEFAULT_TOOL_ALLOW if not allow else allow
    out = []
    for name in names:
        if name == 'remember' and not with_memory:
            continue
        if name == 'remember':
            spec = dict(REMEMBER_SPEC)
        elif name == 'pickup':
            spec = {
                'name': 'pickup',
                'command': 'pickup',
                'description': 'Pick up an item off the ground, by '
                               'item_id from the nearby items list or '
                               'by name.',
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'item_id': {'type': 'integer',
                                    'description': 'Item block id'},
                        'name': {'type': 'string',
                                 'description': 'Item name, e.g. '
                                                '"Bat Wing"'},
                    },
                },
            }
        elif name == 'equip':
            spec = {
                'name': 'equip',
                'command': 'equip',
                'description': 'Equip or unequip an inventory item, '
                               'by index from the inventory list or '
                               'by name.',
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'index': {'type': 'integer',
                                  'description': 'Inventory index'},
                        'name': {'type': 'string',
                                 'description': 'Item name, e.g. '
                                                '"Cotton Shirt"'},
                    },
                },
            }
        elif name == 'emote':
            spec = {
                'name': 'emote',
                'command': 'emote',
                'description': 'Show an emote sprite above your head.',
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'name': {'type': 'string',
                                 'enum': sorted(EMOTES),
                                 'description': 'Emote name'},
                    },
                    'required': ['name'],
                },
            }
        elif name in _SPECS:
            spec = _SPECS[name]
        else:
            log.warning('Unknown tool in tool_allow: %s', name)
            continue
        out.append({
            'type': 'function',
            'function': {
                'name': spec['name'],
                'description': spec['description'],
                'parameters': spec['parameters'],
            },
        })
    return out


def clamp_walk(client, kw: dict, radius: float) -> None:
    """Keep walk targets within ``radius`` tiles of the player."""
    px, py = client.player.x, client.player.y
    kw['x'] = int(max(px - radius, min(px + radius, kw['x'])))
    kw['y'] = int(max(py - radius, min(py + radius, kw['y'])))


def run_tool(client, name: str, args: dict, *, channel: str,
             sender: str, cfg: dict, remember=None) -> str:
    """Execute one model-requested tool call. Returns a result string.

    ``remember`` is a callable(fact, about) -> str for the memory store.
    """
    args = dict(args)

    if name == 'remember':
        if remember is None:
            return 'Error: memory disabled'
        return remember(args.get('fact', ''), args.get('about', ''))

    if name == 'say':
        message = clean_reply(str(args.get('message', '')),
                              cfg.get('max_reply_chars', 200),
                              cfg.get('char_name', ''))
        if not message:
            return 'Error: empty message'
        if channel == 'whisper':
            args = {'target': sender, 'message': message}
            cmd = 'whisper'
        else:
            if cfg.get('address_in_public'):
                message = f'{sender}: {message}'
            # The prefix comes out of the same chat line budget.
            max_chars = cfg.get('max_reply_chars', 200)
            if len(message) > max_chars:
                message = message[:max_chars].rstrip()
            args = {'message': message}
            cmd = 'say'
    elif name == 'emote':
        emote_id = EMOTES.get(str(args.get('name', '')).lower())
        if emote_id is None:
            return (f'Error: unknown emote {args.get("name")!r}; '
                    f'valid: {", ".join(sorted(EMOTES))}')
        args = {'emote_id': emote_id}
        cmd = 'emote'
    elif name == 'walk':
        try:
            kw = {'x': int(args.get('x', 0)), 'y': int(args.get('y', 0))}
        except (ValueError, TypeError) as e:
            return f'Error: invalid walk coordinates: {e}'
        clamp_walk(client, kw, cfg.get('walk_clamp_radius', 30))
        args = kw
        cmd = 'walk'
    elif name == 'pickup':
        # Accept an item name instead of a bare id, and refuse ids for
        # items that are not actually on the floor; queue_pickup would
        # otherwise report a pickup that never happens.
        iid = args.get('item_id')
        want = str(args.get('name', '')).lower()
        if iid is None:
            it = next((i for i in client.floor_items.values()
                       if item_name(i.name_id).lower() == want), None)
            if it is None:
                return (f'Error: no visible floor item named '
                        f'{args.get("name")!r}')
            iid = it.block_id
        else:
            try:
                iid = int(iid)
            except (ValueError, TypeError):
                return f'Error: invalid item_id {iid!r}'
            if not any(i.block_id == iid
                       for i in client.floor_items.values()):
                return f'Error: no visible floor item with id {iid}'
        args = {'item_id': iid}
        cmd = 'pickup'
    elif name == 'equip':
        index = args.get('index')
        if index is None:
            want = str(args.get('name', '')).lower()
            it = next((i for i in client.inventory.values()
                       if item_name(i.name_id).lower() == want), None)
            if it is None:
                return (f'Error: no inventory item named '
                        f'{args.get("name")!r}')
            # inventory is keyed by index; find the matching key.
            index = next(k for k, v in client.inventory.items()
                         if v is it)
        else:
            try:
                index = int(index)
            except (ValueError, TypeError):
                return f'Error: invalid index {index!r}'
            if index not in client.inventory:
                return f'Error: no inventory item at index {index}'
        args = {'index': index}
        cmd = 'equip'
    elif name == 'whisper':
        # The sender is fixed by the conversation; models cannot
        # redirect whispers to someone else.
        args['target'] = sender
        args['message'] = clean_reply(str(args.get('message', '')),
                                      cfg.get('max_reply_chars', 200),
                                      cfg.get('char_name', ''))
        cmd = 'whisper'
    else:
        spec = _SPECS.get(name)
        if spec is None:
            return f'Error: unknown tool {name}'
        cmd = spec['command']

    try:
        return execute_tool_command(client, cmd, args)
    except Exception as e:
        return f'Error: {name} failed: {e}'
