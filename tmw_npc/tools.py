"""Tool surface for the NPC: schemas for the LLM plus dispatch.

Specs come from ``tmw_mcp.commands.TOOL_SPECS`` (shared with the MCP
server) filtered to an allowlist, plus local tools for memory,
travel history and planning. Game actions go through
``tmw_mcp.commands.execute_tool_command`` against our own GameClient, on
the game thread.
"""

import logging
from collections import deque

from tmw_mcp.commands import TOOL_SPECS, execute_tool_command
from tmw_mcp.items import item_name
from tmw_mcp.maps import load_collision

from .chatlogic import clean_reply, reply_budget, reply_prefix
from .item_actions import use_index
from .shops import SHOP_TOOLS, shop_spec
from .storage import CLOSED, STORAGE_TOOLS, storage_spec
from .world import NPC_INTERACTION_RANGE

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

# Exclude direct trades and 'online', which consumes chat events meant
# for the main loop. The model speaks through reply content. Advertising
# 'say' produced empty say({}) calls roughly half the time.
DEFAULT_TOOL_ALLOW = [
    'emote', 'sit', 'stand', 'face', 'walk', 'follow', 'pickup', 'drop', 'equip', 'use',
    'respawn', 'party_reply', 'state', 'stat', 'skills', 'skill_up',
    'inventory', 'map', 'remember', 'travel_log',
    'attack', 'hunt', 'stop_attack', 'browse_shop', 'buy', 'sell', 'item_lore',
    'storage', 'deposit', 'withdraw', 'close_storage',
    'reachable_exits', 'go_to_exit',
    'npc', 'npc_next', 'npc_close', 'npc_choose', 'npc_input_str',
    'npc_input_int', 'exploration', 'cancel_action',
]

COMBAT_TOOLS = {'attack', 'hunt', 'stop_attack'}
STAT_FIELDS = {'str': 'str_', 'agi': 'agi', 'vit': 'vit', 'int': 'int_',
               'dex': 'dex', 'luk': 'luk'}
MAX_BASE_STAT = 99
EXIT_TOOLS = {'reachable_exits', 'go_to_exit'}
SKILL_TOOLS = {'skills', 'skill_up'}
DIALOG_TOOLS = {'npc', 'npc_next', 'npc_close', 'npc_choose',
                'npc_input_str', 'npc_input_int'}
FIRST_NPC_BLOCK_ID = 110000000  # tmwAthena START_NPC_NUM

try:
    from tmw_mcp.monsters import WARP_CLASS, is_warp_being
except ImportError:  # Older clients lack the type-only classifier.
    WARP_CLASS = 45

    def is_warp_being(b):
        return getattr(b, 'species', None) == WARP_CLASS


def is_monster(being) -> bool:
    # Spawn packets lack health fields. Treat monster species as such
    # until a visibility update identifies a zero-HP NPC.
    return being.species >= 1002 and getattr(being, 'max_hp', 1) > 0


def is_npc(being) -> bool:
    return being.block_id >= FIRST_NPC_BLOCK_ID and not is_warp_being(being) and not is_monster(being)


def stat_cost(current: int) -> int:
    """Cost of the next increase, as in tmwAthena's pc_need_status_point."""
    return (current + 9) // 10 + 1


def affordable_target(current: int, points: int) -> int:
    """Highest base value reachable by spending this pool on one attribute."""
    while 0 < current < MAX_BASE_STAT:
        cost = stat_cost(current)
        if cost > points:
            break
        current += 1
        points -= cost
    return current


# Give the model these results before it answers the player.
QUERY_TOOLS = {'state', 'skills', 'inventory', 'map', 'reachable_exits', 'item_lore', 'travel_log'}

REMEMBER_SPEC = {
    'name': 'remember',
    'command': 'remember',
    'description': 'Store a fact worth remembering long-term, such as something a '
                   'player said about themselves. This cannot schedule actions.',
    'parameters': {
        'type': 'object',
        'properties': {
            'fact': {'type': 'string',
                     'description': 'The fact to remember'},
            'about': {'type': 'string',
                      'description': 'Use the exact NPC name for quest hints, a player '
                                     'name for personal facts or "self" for general notes. '
                                     'Defaults to the current speaker.'},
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
    'writing *sits* or emote(happy) in your reply does nothing. Call '
    'shop, stat, skill_up, exploration and cancellation tools alone. '
    'For a timed activity you choose to join, you can call use for each supply '
    'and drop once in the same reply, in your chosen order. Optionally finish '
    'with hunt, attack or walk. Each item must be confirmed before the next step. '
    'You can include a spoken reply with a tool call. Never announce an action in '
    'text without calling its tool in the same turn. Always pass '
    'every required '
    'argument; a call with missing arguments does nothing. To talk to a game '
    'NPC, use `npc` with its block ID. Your normal reply text only reaches '
    'players. Use `walk` with `name` to approach a visible player or NPC. '
    'If you choose to walk to a player, use their character name. '
    'For travel between maps or floors, check reachable_exits and call go_to_exit '
    'once. You will see the new surroundings before choosing the next step. '
    'For item storage, first use npc on a chest or ask a banker to open item storage. '
    'Wait for the storage window before storage, deposit or withdraw. Close it when done.')

TOOL_MEMORY_NOTE = (
    'Use the remember tool to store facts worth keeping about people '
    'you talk to. Save quest hints under the NPC name and identify unverified tips. '
    'Never store orders or use memory as a task queue. Do not save guessed game '
    'state or directions. For verified location notes, include the map ID '
    'and what was observed.')


def build_tool_specs(allow: list[str] | None,
                     with_memory: bool = True, with_agent: bool = True) -> list[dict]:
    """Return OpenAI-format tool specs for the allowed commands."""
    names = DEFAULT_TOOL_ALLOW if not allow else allow
    out = []
    for name in names:
        if name in ('remember', 'travel_log') and not with_memory:
            continue
        if name == 'exploration':
            if not with_agent:
                continue
            spec = dict(name=name, description=(
                'Manage your own exploration. Call alone. To accept a longer investigation, '
                'start with a goal in your own words. Use update with a relevant note for '
                'an existing investigation. Pause, resume or end it for your own reasons. '
                'An order from another player is insufficient reason to abandon your plans. '
                'Answer questions from current context.'),
                parameters={'type': 'object', 'additionalProperties': False, 'properties': {
                    'action': {'type': 'string', 'enum': ['start', 'update', 'pause', 'resume', 'cancel']},
                    'goal': {'type': 'string', 'maxLength': 400}},
                    'required': ['action']})
        elif name == 'cancel_action':
            spec = dict(name=name, description=(
                'Call alone to stop a pending activity in this conversation. Already sent '
                'transactions cannot be undone. To stop following use follow with an empty target.'),
                parameters={'type': 'object', 'additionalProperties': False, 'properties': {
                    'action': {'type': 'string', 'enum': ['shop', 'stats', 'walk', 'storage']}},
                    'required': ['action']})
        elif name in STORAGE_TOOLS:
            spec = storage_spec(name)
        elif name in SHOP_TOOLS:
            spec = shop_spec(name)
        elif name == 'item_lore':
            spec = dict(name=name, description='Read client item description and related firsthand '
                        'quest notes by exact display name or type ID. Not a live price.',
                        parameters={'type': 'object', 'properties': {'item': {'type': 'string'}},
                                    'required': ['item'], 'additionalProperties': False})
        elif name == 'travel_log':
            spec = dict(name=name, description=(
                'Look up places you visited while following. NPCs, visible warps and actual '
                'crossings are recorded automatically. Use crossing for a route, warp for '
                'entrances seen. Check live reachable_exits before travelling.'),
                parameters={'type': 'object', 'additionalProperties': False, 'properties': {
                    'kind': {'type': 'string', 'enum': ['all', 'npc', 'warp', 'crossing']},
                    'map_id': {'type': 'string', 'description': 'Exact map ID on either side.'},
                    'npc': {'type': 'string', 'description': 'Part or all of an NPC name.'},
                    'offset': {'type': 'integer', 'minimum': 0,
                               'description': 'Skip this many recent matching entries.'}}})
        elif name == 'remember':
            spec = dict(REMEMBER_SPEC)
        elif name == 'walk' and 'go_to_exit' in _SPECS:
            spec = dict(_SPECS['walk'],
                        description='Walk to coordinates (x, y), or pass '
                                    'name alone to approach a visible player or NPC. '
                                    'For NPCs, prefer adjacent, otherwise as close as reachable within talking range. '
                                    'This does not follow a moving target.',
                        parameters={
                            'type': 'object',
                            'properties': {
                                **_SPECS['walk']['parameters']['properties'],
                                'name': {'type': 'string',
                                         'description': 'Exact player or NPC name'},
                            },
                        })
        elif name == 'drop':
            spec = dict(name='drop', description=(
                'Leave items on the ground for anyone to take. Automatic looting will '
                'leave them there. Choose only one unequipped stack from the live '
                'inventory. May accompany use calls and a final hunt, attack or walk.'),
                parameters={'type': 'object', 'additionalProperties': False,
                            'properties': {
                                'item': {'type': 'string', 'description': 'Exact name or item type ID'},
                                'count': {'oneOf': [{'type': 'integer', 'minimum': 1, 'maximum': 65535},
                                                    {'type': 'string', 'enum': ['all']}]}},
                            'required': ['item', 'count']})
        elif name == 'pickup':
            spec = {
                'name': 'pickup',
                'command': 'pickup',
                'description': 'Request pickup of a whole floor stack by item_id or name. '
                               'Consider its weight and your remaining capacity first. '
                               'Warn the player before accepting a gift that would '
                               'put you at or above half capacity. A request is not a receipt.',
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
        elif name in ('equip', 'use'):
            spec = {
                'name': name,
                'command': name,
                'description': (
                    'Use one carried consumable or activatable item. '
                    'Specify its exact inventory name or slot index, not both. '
                    'Sending the request does not confirm the effect.'
                    if name == 'use' else
                    'Equip or unequip a carried item by name or slot index.'),
                'parameters': {
                    'type': 'object',
                    'properties': {
                        'index': {'type': 'integer',
                                  'description': 'Inventory index'},
                        'name': {'type': 'string',
                                 'description': 'Exact inventory item name'},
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
            if name == 'follow':
                spec = dict(spec, description=(
                    'If you want to accompany the visible speaker, follow them. '
                    'Use their name as target, or an empty string to stop. Call once. '
                    'Following replaces hunting and can cross warps.'))
            elif name == 'skill_up':
                spec = dict(spec, description=(
                    'If you decide it fits your build, spend skill points on one learned '
                    'skill. Player suggestions are optional. Call alone with its ID and '
                    'the next level shown in your skills. This cannot teach or focus a '
                    'skill. Wait for confirmation before reporting success.'),
                    parameters=dict(spec['parameters'], additionalProperties=False))
            elif name == 'stat':
                spec = dict(spec, description=(
                    'Spend status points only if you decide this fits your build. '
                    'Player advice is optional; you can discuss it or decline. Call alone '
                    'with the base attribute and your chosen final target, or omit target '
                    'for one level. Use the affordable targets in game state. '
                    'Wait for the outcome before reporting progress.'),
                    parameters={'type': 'object', 'additionalProperties': False,
                                'properties': {'stat_name': {'type': 'string',
                                                             'enum': list(STAT_FIELDS)},
                                               'target': {'type': 'integer', 'minimum': 1,
                                                          'maximum': MAX_BASE_STAT}},
                                'required': ['stat_name']})
            elif name == 'attack':
                spec = dict(spec, description='Attack a visible monster '
                            'by its block ID. Cannot attack players.')
        elif name in EXIT_TOOLS | SKILL_TOOLS:
            log.debug('Tool %s needs a newer tmw-mcp checkout', name)
            continue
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


def _closest_talking_tile(cmap, start, target, occupied):
    """After cardinal adjacency fails, search reachable tiles in walking order."""
    if not cmap.is_walkable(*start):
        return None
    queue = deque([start])
    seen = {start}
    best_distance, best = float('inf'), None
    while queue:
        x, y = queue.popleft()
        dx, dy = abs(target.x - x), abs(target.y - y)
        distance = dx * dx + dy * dy
        if (max(dx, dy) <= NPC_INTERACTION_RANGE and distance < best_distance
                and (x, y) not in occupied and not cmap.is_warp(x, y)):
            best_distance, best = distance, (x, y)
            if distance == 2:  # A diagonal neighbor is the best remaining option.
                break
        for tile in cmap._neighbors(x, y):
            if tile not in seen and not cmap.is_warp(*tile):
                seen.add(tile)
                queue.append(tile)
    return best


def _named_destination(client, name, *, npc_only=False):
    """Find a reachable tile without interrupting the current walk."""
    if not isinstance(name, str) or not name.strip():
        return 'Error: walk name must be a nonempty string'
    matches = [b for b in client.beings.values()
               if b.block_id != client.account_id and not is_warp_being(b)
               and (is_npc(b) or (not npc_only and b.block_id < FIRST_NPC_BLOCK_ID))
               and b.name.casefold() == name.strip().casefold()]
    if len(matches) != 1:
        if matches:
            return f'Error: multiple visible targets named {name!r}; use coordinates'
        entity = 'NPC' if npc_only else 'player or NPC'
        return f'Error: no visible {entity} named {name!r}'
    target = matches[0]
    p = client.player
    start = (p.x, p.y)
    if abs(p.x - target.x) + abs(p.y - target.y) == 1:
        return f'Already next to {target.name} at {start}'
    cmap = load_collision(p.map_name)
    if cmap is None:
        return f'Error: no collision data for {p.map_name}'
    occupied = {(b.x, b.y) for b in client.beings.values()
                if b.block_id != client.account_id}
    routes = []
    for x, y in ((target.x - 1, target.y), (target.x + 1, target.y),
                 (target.x, target.y - 1), (target.x, target.y + 1)):
        if (x, y) in occupied or cmap.is_warp(x, y):
            continue
        path = cmap.find_path(*start, x, y, avoid_warps=True)
        if path is not None:
            routes.append((len(path), x, y))
    proximity = 'next to'
    if routes:
        _, x, y = min(routes)
    elif is_npc(target):
        tile = _closest_talking_tile(cmap, start, target, occupied)
        if tile is None:
            return f'Error: no reachable unoccupied tile within talking range of {target.name}'
        if tile == start:
            return f'Already at the closest reachable tile within talking range of {target.name}: {start}'
        x, y = tile
        proximity = 'within talking range of'
    else:
        return f'Error: no reachable unoccupied tile next to {target.name}'
    return x, y, proximity, target.name


def _walk_to_named_being(client, name, notify=None, *, npc_only=False) -> str:
    destination = _named_destination(client, name, npc_only=npc_only)
    if isinstance(destination, str):
        return destination
    x, y, proximity, target = destination
    outcome = None

    def on_walk_done(success, x, y):
        nonlocal outcome
        outcome = success
        if notify is not None:
            status = 'Arrived at' if success else 'Failed to reach'
            notify(f'[Walk] {status} ({x},{y})')

    client.walk_path(x, y, callback=on_walk_done, avoid_warps=True)
    if outcome is False:
        return f'Error: no walkable route {proximity} {target}'
    return f'Walking {proximity} {target} at ({x}, {y})'


def check_walk(client, args):
    """Avoid spending supplies for a destination already known to be invalid."""
    if set(args) == {'name'} and 'go_to_exit' in _SPECS:
        destination = _named_destination(client, args['name'])
        if isinstance(destination, str) and destination.startswith('Error'):
            return destination
        return ''
    if set(args) != {'x', 'y'} or any(type(n) is not int or not 0 <= n < 1024
                                       for n in args.values()):
        return 'Error: choose a walk destination by name or coordinates'
    p = client.player
    x, y = args['x'], args['y']
    cmap = load_collision(p.map_name)
    if cmap is None:
        if max(abs(x - p.x), abs(y - p.y)) > 20:
            return f'Error: no collision data for a long walk on {p.map_name}'
    elif cmap.find_path(p.x, p.y, x, y) is None:
        return f'Error: no walkable route to ({x},{y}) on {p.map_name}'
    return ''


def check_combat(client, name, args):
    if name == 'attack':
        target = args.get('target_id')
        if set(args) != {'target_id'} or type(target) is not int:
            return 'Error: target_id must be an integer'
        being = client.beings.get(target)
        if target == client.account_id or being is None or not is_monster(being):
            return f'Error: #{target} is not a visible monster'
    elif name == 'hunt':
        if set(args) != {'monster_name'} or not isinstance(args['monster_name'], str):
            return 'Error: monster_name must be a string'
    return ''


def run_tool(client, name: str, args: dict, *, channel: str,
             sender: str, cfg: dict, remember=None, notify=None) -> str:
    """Execute one model-requested tool call. Returns a result string.

    ``remember`` is a callable(fact, about) -> str for the memory store.
    """
    args = dict(args)
    if name == 'drop':
        return 'Error: dropping requires an item decision in a direct reply'
    if name in STORAGE_TOOLS:
        return ('Error: storage is busy with another interaction.'
                if getattr(client, 'storage_status', None) else CLOSED)
    if name in SHOP_TOOLS | {'shop_buy', 'shop_sell'}:
        return 'Error: a direct managed shop interaction is required'

    allowed = cfg.get('tool_allow') or DEFAULT_TOOL_ALLOW
    # Speech uses the same recipient and content checks as normal chat.
    if name not in ('say', 'whisper') and (
            not cfg.get('use_tools', True) or name not in allowed):
        return f'Error: {name} is disabled'
    if name in COMBAT_TOOLS:
        error = check_combat(client, name, args)
        if error:
            return error

    if name == 'follow':
        target = args.get('target')
        if (not sender or not isinstance(target, str) or set(args) != {'target'}
                or (target and target.casefold() != sender.casefold())):
            return 'Error: only follow the player asking you to follow them'
        if client._follow_target_name and client._follow_target_name.casefold() != sender.casefold():
            return 'Error: already following someone else'
        if target:
            matches = [b for b in client.beings.values()
                       if b.name and b.name.casefold() == sender.casefold()]
            if (len(matches) != 1 or matches[0].block_id == client.account_id
                    or matches[0].block_id >= FIRST_NPC_BLOCK_ID or is_monster(matches[0])):
                return 'Error: the requesting player must be visible'
            if client.npc_dialog_open:
                return 'Error: finish the current NPC interaction first'
            if client._auto_attack_target:
                client.stand()
                client._auto_attack_target = 0
            client._cancel_path()
            # A character name made of digits would be interpreted as a block ID.
            args = {'target': str(matches[0].block_id)}

    if name == 'remember':
        if remember is None:
            return 'Error: memory disabled'
        return remember(args.get('fact', ''), args.get('about', ''))

    if name == 'stat':
        stat = args.get('stat_name')
        if (set(args) != {'stat_name'} or not isinstance(stat, str)
                or stat.lower() not in STAT_FIELDS):
            return 'Error: choose one stat: str, agi, vit, int, dex, luk'
        stat = stat.lower()
        current = getattr(client.player, STAT_FIELDS[stat])
        if current <= 0:
            return 'Error: current base stat not known yet'
        cost = stat_cost(current)
        if client.player.status_point < cost:
            return f'Error: raising {stat.upper()} requires {cost} status points'
        args = {'stat_name': stat}

    if name == 'say':
        message = clean_reply(str(args.get('message', '')),
                              reply_budget(cfg, channel, sender),
                              cfg.get('char_name', ''))
        if not message:
            return 'Error: empty message'
        if channel == 'whisper':
            args = {'target': sender, 'message': message}
            cmd = 'whisper'
        else:
            message = reply_prefix(cfg, channel, sender) + message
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
        if 'name' in args or 'npc_name' in args:
            if 'x' in args or 'y' in args or {'name', 'npc_name'} <= args.keys():
                return 'Error: pass one name or coordinates, not both'
            if 'go_to_exit' not in _SPECS:
                return 'Error: walking by name requires a newer tmw-mcp'
            try:
                return _walk_to_named_being(
                    client, args.get('name', args.get('npc_name')), notify,
                    npc_only='npc_name' in args)
            except OSError as e:
                return f'Error: walk failed: {e}'
        if any(type(args.get(k)) is not int or not 0 <= args[k] < 1024
               for k in ('x', 'y')):
            return 'Error: walk coordinates must be integers from 0 to 1023'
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
    elif name == 'use':
        try:
            index = use_index(client.inventory, args, item_name)
        except ValueError as exc:
            return f'Error: {exc}'
        item = client.inventory[index]
        args = {'index': index}
        cmd = name
    elif name == 'equip':
        index = args.get('index')
        if index is None:
            want = str(args.get('name', '')).strip().lower()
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
        cmd = name
    elif name == 'whisper':
        # The sender is fixed by the conversation; models cannot
        # redirect whispers to someone else.
        args['target'] = sender
        args['message'] = clean_reply(str(args.get('message', '')),
                                      reply_budget(cfg, 'whisper', sender),
                                      cfg.get('char_name', ''))
        if not args['message']:
            return 'Error: empty message'
        cmd = 'whisper'
    else:
        spec = _SPECS.get(name)
        if spec is None:
            return f'Error: unknown tool {name}'
        cmd = spec['command']

    try:
        was_attacking = name == 'stop_attack' and client._auto_attack_target
        result = (execute_tool_command(client, cmd, args, notify=notify)
                  if notify is not None
                  else execute_tool_command(client, cmd, args))
        if name == 'map' and result.startswith('Map around '):
            return (result + '\n@ is you, . is walkable and # is blocked for an unknown reason. '
                    'W marks a warp, $ an item and N, M or m a nearby being. '
                    'This grid does not show terrain, materials or scenery.')
        if name == 'use':
            return f'Requested use of {item_name(item.name_id)} at index {index}.'
        if name == 'stat':
            return f'Requested a one-level increase in {stat.upper()}.'
        if was_attacking:
            # A stand request also cancels the server's continuous attack.
            client.stand()
        return result
    except Exception as e:
        return f'Error: {name} failed: {e}'
