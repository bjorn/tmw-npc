"""Unit tests for tool specs, dispatch, llm parsing, and memory."""

import io
import json
import os
import queue
import struct
import sys
import tempfile
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tmw_mcp.commands import TOOL_SPECS
from tmw_mcp.game import Being, FloorItem, GameClient, SP_ZENY
from tmw_mcp.maps import CollisionMap
from tmw_mcp.packets import (BeingNameResponse, BeingRemove, BeingSpawn, ChangeMap,
                             ChatMessage, InventoryAdd, InventoryRemove,
                             NpcChoice, NpcClose, NpcMessage, NpcNext, PlayerStop,
                             WalkResponse, build_name_request, build_walk,
                             build_npc_click, build_npc_close,
                             build_npc_menu_choice, build_npc_next, parse_packet)

from tmw_npc.agent import TaskLoop
from tmw_npc.chatlogic import build_mention_pattern
from tmw_npc.config import DEFAULTS
from tmw_npc.llm import ChatClient, LlmError, ToolCall, parse_completion
from tmw_npc.memory import Memory
from tmw_npc.npc import LlmJob, LlmResult, NpcBot
from tmw_npc.ratelimit import RateLimiter
from tmw_npc.travel import TravelLog
from tmw_npc.tools import (
    DEFAULT_TOOL_ALLOW,
    EMOTES,
    EXIT_TOOLS,
    SKILL_TOOLS,
    affordable_target,
    build_tool_specs,
    run_tool,
)


def completion_data(message: dict) -> dict:
    return {'choices': [{'message': message}]}


def tool_call(name, args, call_id='c1'):
    return {'id': call_id, 'type': 'function',
            'function': {'name': name,
                         'arguments': args if isinstance(args, str)
                         else json.dumps(args)}}


class StubClient:
    """Duck-typed stand-in for the bits of GameClient tools touch."""

    def __init__(self):
        self.calls = []
        self.account_id = 100
        self.player = SimpleNamespace(x=50, y=50, map_name='test',
                                      hp=50, max_hp=100, base_level=2,
                                      base_exp=40, next_base_exp=100,
                                      zeny=135, status_point=60, skill_point=0, weight=0, max_weight=22500,
                                      str_=5, agi=5, vit=5, int_=5, dex=5, luk=5)
        self._auto_attack_target = 0
        self._hunt_type = ''
        self._follow_target_name = ''
        self.beings = {}
        self.floor_items = {}
        self.inventory = {}
        self.skills = None
        self.last_skill_raise = None
        self.npc_dialog_open = False
        self.storage_status = None
        self.map_conn = SimpleNamespace(send_packet=lambda *a: None)

    def nearby_beings(self, radius=20):
        return list(self.beings.values())

    def nearby_items(self, radius=20):
        return list(self.floor_items.values())

    def queue_pickup(self, item_id):
        self.calls.append(('pickup', item_id))

    def cancel_pickups(self):
        pass

    def quit_cleanly(self):
        self.calls.append(('quit',))

    def say(self, message):
        self.calls.append(('say', message))

    def whisper(self, target, message):
        self.calls.append(('whisper', target, message))

    def emote(self, emote_id):
        self.calls.append(('emote', emote_id))

    def walk_path(self, x, y, callback=None, *, avoid_warps=False):
        self.calls.append(('walk', x, y, 'avoid_warps') if avoid_warps
                          else ('walk', x, y))

    def sit(self):
        self.calls.append(('sit',))

    def stand(self):
        self.calls.append(('stand',))

    def attack(self, target, continuous=False):
        self.calls.append(('attack', target, continuous))


CFG = {'address_in_public': True,
       'max_reply_chars': 50, 'char_name': 'Npc'}


class ParseCompletionTest(unittest.TestCase):
    def test_plain_content(self):
        comp = parse_completion(completion_data({'content': 'hi'}))
        self.assertEqual(comp.content, 'hi')
        self.assertEqual(comp.tool_calls, [])

    def test_tool_calls(self):
        msg = {'content': None,
               'tool_calls': [tool_call('say', {'message': 'hey'}),
                              tool_call('emote', {'name': 'happy'},
                                        'c2')]}
        comp = parse_completion(completion_data(msg))
        self.assertEqual(comp.content, '')
        self.assertEqual([t.name for t in comp.tool_calls],
                         ['say', 'emote'])
        self.assertEqual(comp.tool_calls[0].arguments,
                         {'message': 'hey'})
        self.assertTrue(comp.tool_calls[0].arguments_ok)

    def test_bad_arguments(self):
        msg = {'tool_calls': [tool_call('say', '{oops')]}
        comp = parse_completion(completion_data(msg))
        self.assertFalse(comp.tool_calls[0].arguments_ok)

    def test_empty_reply_raises(self):
        with self.assertRaises(LlmError):
            parse_completion(completion_data({'content': ''}))

    def test_tool_call_without_content_is_not_empty(self):
        msg = {'content': '',
               'tool_calls': [tool_call('sit', {})]}
        comp = parse_completion(completion_data(msg))
        self.assertEqual(len(comp.tool_calls), 1)


class BuildToolSpecsTest(unittest.TestCase):
    def test_default_allow(self):
        specs = build_tool_specs(None)
        names = [s['function']['name'] for s in specs]
        available = {s['name'] for s in TOOL_SPECS}
        unavailable = (EXIT_TOOLS | SKILL_TOOLS) - available
        self.assertEqual(names, [name for name in DEFAULT_TOOL_ALLOW
                                 if name not in unavailable])
        for s in specs:
            self.assertEqual(s['type'], 'function')
            self.assertIn('description', s['function'])

    def test_emote_uses_name_enum(self):
        spec = next(s for s in build_tool_specs(None)
                    if s['function']['name'] == 'emote')
        prop = spec['function']['parameters']['properties']['name']
        self.assertIn('happy', prop['enum'])

    def test_remember_gated_by_memory(self):
        self.assertIn('remember', [s['function']['name']
                                   for s in build_tool_specs(None)])
        self.assertNotIn(
            'remember',
            [s['function']['name']
             for s in build_tool_specs(None, with_memory=False)])

    def test_travel_log_respects_memory_and_the_allowlist(self):
        for memory, allow, enabled in ((True, None, True), (False, None, False),
                                       (True, ['follow'], False), (True, ['travel_log'], True)):
            with self.subTest(memory=memory, allow=allow), tempfile.TemporaryDirectory() as directory:
                path = os.path.join(directory, 'memory.json') if memory else ''
                cfg = dict(DEFAULTS, char_name='Npc', memory_file=path, tool_allow=allow,
                           api_debug_log=False, agent_enabled=False)
                with patch('tmw_npc.npc.llm_token', return_value='test-token'), \
                        patch('tmw_npc.npc.password_for_safety_check', return_value=''):
                    bot = NpcBot(cfg)
                self.assertEqual('travel_log' in [t['function']['name'] for t in bot.tools], enabled)
                self.assertEqual(bot.travel is not None, enabled)
                self.assertEqual(os.listdir(directory), [])

    def test_exploration_controls_require_enabled_planner_and_allowlist(self):
        for tools in (build_tool_specs(None, with_agent=False), build_tool_specs(['walk'])):
            self.assertNotIn('exploration', [t['function']['name'] for t in tools])
        specs = {t['function']['name']: t['function']['parameters'] for t in build_tool_specs(None)}
        self.assertIn('max_total_gp', specs['buy']['required'])
        self.assertEqual(set(specs['drop']['required']), {'item', 'count'})

    def test_unknown_tool_skipped(self):
        specs = build_tool_specs(['say', 'nonsense'])
        self.assertEqual([s['function']['name'] for s in specs],
                         ['say'])

    def test_follow_is_separate_from_walking(self):
        self.assertIn('follow', [s['function']['name'] for s in build_tool_specs(None)])
        self.assertNotIn('follow', [s['function']['name'] for s in build_tool_specs(['walk'])])

    def test_inventory_and_storage_slots_are_distinct_from_item_ids(self):
        parameters = {s['function']['name']: s['function']['parameters']
                      for s in build_tool_specs(None)}
        for action in ('sell', 'deposit', 'withdraw'):
            spec = parameters[action]
            self.assertEqual(spec['properties']['index']['type'], 'integer')
            self.assertIn('count', spec['required'])
            self.assertNotIn('item', spec['required'])
        self.assertNotIn('index', parameters['buy']['properties'])


class RunToolTest(unittest.TestCase):
    def setUp(self):
        self.client = StubClient()

    def test_map_identifies_blocked_tiles_without_guessing_the_terrain(self):
        self.client.player.x = self.client.player.y = 1
        cmap = CollisionMap('test', 3, 3, [[True, True, False] for _ in range(3)])
        with patch('tmw_mcp.commands.load_collision', return_value=cmap):
            result = run_tool(self.client, 'map', {'radius': 1}, channel='whisper',
                              sender='Alice', cfg=CFG)
        self.assertIn('.@#', result)
        self.assertIn('# is blocked', result)

    def test_combat_tools_target_monsters_and_stop(self):
        self.client.beings = {
            7: SimpleNamespace(species=1002, max_hp=50),
            8: SimpleNamespace(species=7, max_hp=50),
        }
        kwargs = dict(channel='public', sender='Alice', cfg=CFG)
        for target in (True, 8, 9):
            result = run_tool(self.client, 'attack', {'target_id': target},
                              **kwargs)
            self.assertTrue(result.startswith('Error'))
        self.assertEqual(self.client.calls, [])
        run_tool(self.client, 'hunt', {'monster_name': 'Bat'}, **kwargs)
        self.assertEqual(self.client._hunt_type, 'Bat')
        run_tool(self.client, 'attack', {'target_id': 7}, **kwargs)
        self.assertEqual(self.client._auto_attack_target, 7)
        run_tool(self.client, 'stop_attack', {}, **kwargs)
        self.assertEqual(self.client.calls, [('attack', 7, True), ('stand',)])
        self.assertEqual(self.client._hunt_type, '')
        self.assertEqual(self.client._auto_attack_target, 0)

    def test_say_public_prefixes_sender(self):
        result = run_tool(self.client, 'say', {'message': 'hi'},
                          channel='public', sender='Alice', cfg=CFG)
        self.assertEqual(result, 'Said: Alice: hi')
        self.assertEqual(self.client.calls, [('say', 'Alice: hi')])

    def test_whisper_command_filter_preserves_recipient_restriction(self):
        for message in ('/trade Bob', 'hello'):
            run_tool(self.client, 'whisper', {'target': 'Bob', 'message': message},
                     channel='public', sender='Alice', cfg=CFG)
        self.assertEqual(self.client.calls, [('whisper', 'Alice', 'hello')])

    def test_say_whisper_maps_to_whisper(self):
        result = run_tool(self.client, 'say', {'message': 'psst'},
                          channel='whisper', sender='Alice', cfg=CFG)
        self.assertTrue(result.startswith('Whispered to Alice'))
        self.assertEqual(self.client.calls,
                         [('whisper', 'Alice', 'psst')])

    def test_say_truncates_to_max_reply_chars(self):
        long_msg = 'word ' * 30
        run_tool(self.client, 'say', {'message': long_msg},
                 channel='public', sender='Alice', cfg=CFG)
        # The whole line, sender prefix included, fits max_reply_chars.
        sent = self.client.calls[0][1]
        self.assertLessEqual(len(sent), 50)

    def test_say_strips_echoed_name_prefix(self):
        run_tool(self.client, 'say', {'message': 'Npc: hello there'},
                 channel='whisper', sender='Alice', cfg=CFG)
        self.assertEqual(self.client.calls,
                         [('whisper', 'Alice', 'hello there')])

    def test_emote_name_to_id(self):
        result = run_tool(self.client, 'emote', {'name': 'Happy'},
                          channel='public', sender='A', cfg=CFG)
        self.assertEqual(result, f'Emote {EMOTES["happy"]}')
        self.assertEqual(self.client.calls, [('emote', 2)])

    def test_emote_unknown(self):
        result = run_tool(self.client, 'emote', {'name': 'nope'},
                          channel='public', sender='A', cfg=CFG)
        self.assertTrue(result.startswith('Error'))
        self.assertEqual(self.client.calls, [])

    def test_walk_preserves_far_destination(self):
        with patch('tmw_mcp.commands.load_collision', return_value=object()):
            run_tool(self.client, 'walk', {'x': 120, 'y': 90},
                     channel='public', sender='A', cfg=CFG)
        self.assertEqual(self.client.calls, [('walk', 120, 90)])

    @unittest.skipUnless('go_to_exit' in {s['name'] for s in TOOL_SPECS},
                         'requires warp-aware walking in tmw-mcp')
    def test_walk_to_npc_selects_reachable_adjacent_tile(self):
        npc_id = 110000001
        self.client.beings = {
            npc_id: SimpleNamespace(block_id=npc_id, species=154, max_hp=0,
                                    name='Sorfina', x=53, y=50),
            101: SimpleNamespace(block_id=101, name='Sorfina', x=53, y=49),
        }
        cmap = CollisionMap('test', 56, 53, [[True] * 56 for _ in range(53)],
                            [(52, 50, 1, 1)])
        cmap.data[50][54] = False
        with patch('tmw_npc.tools.load_collision', return_value=cmap):
            result = run_tool(self.client, 'walk', {'npc_name': 'sorfina'},
                              channel='public', sender='A', cfg=CFG)
        self.assertEqual(result, 'Walking next to Sorfina at (53, 51)')
        self.assertEqual(self.client.calls, [('walk', 53, 51, 'avoid_warps')])

    def test_npc_walk_uses_closest_reachable_free_nonwarp_tile(self):
        npc_id = 110000001
        self.client.beings = {
            npc_id: SimpleNamespace(block_id=npc_id, species=154, max_hp=0,
                                    name='Cooky', x=55, y=50),
            101: SimpleNamespace(block_id=101, name='Visitor', x=53, y=51),
        }
        # A counter separates the room from Cooky's walkable side. The
        # closest tile on our side is a warp; another visitor blocks one tie.
        cmap = CollisionMap('test', 58, 54, [[x != 54 for x in range(58)]
                                             for _ in range(54)], [(53, 50, 1, 1)])
        with patch('tmw_npc.tools.load_collision', return_value=cmap):
            result = run_tool(self.client, 'walk', {'name': 'Cooky'},
                              channel='public', sender='A', cfg=CFG)
            self.assertEqual(self.client.calls, [('walk', 53, 49, 'avoid_warps')])
            self.assertIn('within talking range', result)
            self.client.beings[npc_id].x = 70
            result = run_tool(self.client, 'walk', {'name': 'Cooky'},
                              channel='public', sender='A', cfg=CFG)
            self.assertIn('Error: no reachable unoccupied tile within talking range', result)
            self.assertEqual(len(self.client.calls), 1)

    @unittest.skipUnless('go_to_exit' in {s['name'] for s in TOOL_SPECS},
                         'requires warp-aware walking in tmw-mcp')
    def test_walk_by_name_approaches_player_or_npc(self):
        cmap = CollisionMap('test', 56, 53, [[True] * 56 for _ in range(53)], [])
        for block_id, name, species in ((101, 'Iziron', 0), (110000001, 'Sorfina', 154)):
            with self.subTest(name=name):
                self.client.beings = {
                    block_id: SimpleNamespace(block_id=block_id, species=species,
                                              max_hp=0, name=name, x=53, y=50),
                }
                self.client.calls.clear()
                with patch('tmw_npc.tools.load_collision', return_value=cmap):
                    result = run_tool(self.client, 'walk', {'name': name.lower()},
                                      channel='public', sender='A', cfg=CFG)
                self.assertEqual(result, f'Walking next to {name} at (52, 50)')
                self.assertEqual(self.client.calls, [('walk', 52, 50, 'avoid_warps')])

    def test_walk_rejects_mixed_target_arguments(self):
        result = run_tool(self.client, 'walk', {'npc_name': 'Sorfina', 'x': 53},
                          channel='public', sender='A', cfg=CFG)
        self.assertTrue(result.startswith('Error:'))
        self.assertEqual(self.client.calls, [])

    def test_exit_tools_follow_custom_allowlist(self):
        for name in EXIT_TOOLS:
            result = run_tool(self.client, name, {}, channel='public',
                              sender='A', cfg={**CFG, 'tool_allow': ['map']})
            self.assertEqual(result, f'Error: {name} is disabled')

    @unittest.skipUnless(EXIT_TOOLS <= {s['name'] for s in TOOL_SPECS},
                         'requires tmw-mcp with exit tools')
    def test_can_walk_to_an_exit_returned_by_shared_tools(self):
        client = GameClient()
        client.player.map_name = 'test'
        cmap = CollisionMap('test', 42, 1, [[True] * 42], [(41, 0, 1, 1)])
        with patch('tmw_mcp.commands.load_collision', return_value=cmap), \
                patch('tmw_mcp.maps.load_collision', return_value=cmap), \
                patch.object(client, '_walk_step') as step:
            exits = run_tool(client, 'reachable_exits', {}, channel='public',
                             sender='A', cfg=CFG)
            self.assertIn('(41, 0): 41 steps', exits)
            result = run_tool(client, 'go_to_exit', {'x': 41, 'y': 0},
                              channel='public', sender='A', cfg=CFG)
            self.assertTrue(result.startswith('Walking to exit'))
            step.assert_called_once_with(20, 0)
            self.assertEqual(client._path_queue, [(40, 0), (41, 0)])

    def test_pickup_by_name(self):
        self.client.floor_items = {
            1: SimpleNamespace(block_id=501, name_id=999, amount=1,
                               x=51, y=50)}
        with patch('tmw_npc.tools.item_name', return_value='Bat Wing'):
            result = run_tool(self.client, 'pickup',
                              {'name': 'bat wing'},
                              channel='public', sender='A', cfg=CFG)
        self.assertTrue(result.startswith('Picking up'))
        self.assertEqual(self.client.calls, [('pickup', 501)])

    def test_pickup_unknown_id(self):
        result = run_tool(self.client, 'pickup', {'item_id': 12345},
                          channel='public', sender='A', cfg=CFG)
        self.assertTrue(result.startswith('Error'))
        self.assertEqual(self.client.calls, [])

    def test_pickup_known_id(self):
        self.client.floor_items = {
            1: SimpleNamespace(block_id=77, name_id=1, amount=1,
                               x=51, y=50)}
        run_tool(self.client, 'pickup', {'item_id': 77},
                 channel='public', sender='A', cfg=CFG)
        self.assertEqual(self.client.calls, [('pickup', 77)])

    def test_equip_by_name(self):
        self.client.inventory = {
            2: SimpleNamespace(name_id=999, amount=1, equipped=False)}
        with patch('tmw_npc.tools.item_name',
                   return_value='Cotton Shirt'):
            result = run_tool(self.client, 'equip',
                              {'name': 'cotton shirt'},
                              channel='public', sender='A', cfg=CFG)
        self.assertEqual(result, 'Equipping item at index 2')

    def test_equip_bad_index(self):
        result = run_tool(self.client, 'equip', {'index': 9},
                          channel='public', sender='A', cfg=CFG)
        self.assertTrue(result.startswith('Error'))

    def test_use_validated_inventory_slot_only(self):
        self.client.inventory = {
            2: SimpleNamespace(name_id=999, amount=1, item_type=0),
            3: SimpleNamespace(name_id=998, amount=1, item_type=5)}
        self.client.map_conn.send_packet = self.client.calls.append
        with patch('tmw_npc.tools.item_name', side_effect={999: 'Potion', 998: 'Shirt'}.get):
            for args in ({'name': 'potion'}, {'index': 2}):
                self.assertIn('Requested use of Potion', run_tool(
                    self.client, 'use', args, channel='public', sender='A', cfg=CFG))
            for args in ({'name': 'Missing'}, {'index': 3}, {'index': 7},
                         {'index': True}, {'name': 'Potion', 'index': 3}):
                self.assertTrue(run_tool(self.client, 'use', args, channel='public',
                                         sender='A', cfg=CFG).startswith('Error'))
            for tool in ('use', 'trade_request'):
                self.assertIn('disabled', run_tool(self.client, tool, {'index': 2},
                              channel='public', sender='A', cfg={**CFG, 'tool_allow': ['map']}))
        self.assertEqual(self.client.calls, [struct.pack('<HHI', 0xa7, 2, 0)] * 2)

    def test_walk_bad_coordinates(self):
        result = run_tool(self.client, 'walk', {'x': 'abc', 'y': 1},
                          channel='public', sender='A', cfg=CFG)
        self.assertTrue(result.startswith('Error'))
        self.assertEqual(self.client.calls, [])

    def test_unknown_tool(self):
        result = run_tool(self.client, 'hack', {},
                          channel='public', sender='A', cfg=CFG)
        self.assertTrue(result.startswith('Error'))

    def test_remember_disabled(self):
        result = run_tool(self.client, 'remember',
                          {'fact': 'x', 'about': 'Alice'},
                          channel='public', sender='Alice', cfg=CFG)
        self.assertTrue(result.startswith('Error'))

    def test_remember(self):
        seen = []

        def remember(fact, about):
            seen.append((fact, about))
            return 'ok'

        run_tool(self.client, 'remember',
                 {'fact': 'likes cats', 'about': 'Alice'},
                 channel='public', sender='Alice', cfg=CFG,
                 remember=remember)
        self.assertEqual(seen, [('likes cats', 'Alice')])


class HandleResultTest(unittest.TestCase):
    """_handle_result must emit one tool message per call, in order."""

    def _bot(self, max_tool_calls=2):
        bot = NpcBot.__new__(NpcBot)
        bot.cfg = {**DEFAULTS, 'max_tool_calls': max_tool_calls}
        bot.char_name = 'Npc'
        bot.memory = None
        bot.password = None
        bot.client = StubClient()
        bot._last_zeny = bot.client.player.zeny
        bot._pending_stat = None
        bot._pending_skill = None
        bot._shop = None
        bot._walk_turn = None
        bot._walk_sequence = 0
        bot._dialog = None
        bot._dialog_sequence = 0
        bot.tools = build_tool_specs(None)
        bot._reset_combat_summary()
        bot.llm_slow = None
        bot.histories = {}
        bot._recent_events = deque(maxlen=24)
        bot._ambient = deque(maxlen=8)
        bot.mention = build_mention_pattern('Npc')
        bot.ignored = {'npc'}
        bot.pending = {}
        bot._replying = {}
        bot._llm_errors = 0
        bot._offline = False
        bot._relogin = False
        bot._next_probe = 0.0
        bot._ambient_total = 0
        bot._ambient_seen = 0
        bot._chime_at = 0.0
        bot._afterthoughts = {}
        bot._continuations = {}
        bot.rate = RateLimiter()
        bot._generation = 0
        bot.system_prompt = bot.persona_prompt = 'You are Npc.'
        bot._jobs = queue.Queue()
        bot._slow_jobs = queue.Queue()
        bot._results = queue.Queue()
        bot._llm_pending = 0
        return bot

    def _chat_reply(self, bot, tool=None, args=None, reply='All right.'):
        """Let the model answer the next buffered message without using the network."""
        bot.cfg.update(debounce_seconds=0, whisper_cooldown=0, sender_cooldown=0)
        bot.rate.min_interval = 0
        bot._dispatch_pending()
        job = bot._jobs.get_nowait()
        self.assertEqual(job.kind, 'reply')
        if tool:
            self.assertIn(tool, {t['function']['name'] for t in job.tools})
        bot._results.put(self._text_result(
            key=job.key, sender=job.sender, channel=job.channel, generation=job.generation,
            user_text=job.user_text, reply=reply, tools=job.tools, messages=job.messages,
            tool_calls=[ToolCall('chosen', tool, args)] if tool else []))
        with patch.object(bot, '_send_reply', return_value=True):
            bot._drain_results()
        return job

    def _skill_bot(self):
        if not SKILL_TOOLS <= {s['name'] for s in TOOL_SPECS}:
            self.skipTest('skill tools require a newer tmw-mcp')
        bot, client, sent, _ = self._planning_bot()
        client.player.status_point = 80
        client.player.skill_point = 2
        data = (struct.pack('<HH', 0x010f, 78)
                + struct.pack('<6H24xB', 339, 0, 0, 1, 0, 0, 0)
                + struct.pack('<6H24xB', 352, 0, 5, 2, 0, 0, 1))
        bot.handle_event(*client._handle_packet(parse_packet(0x010f, data)))
        return bot, client, sent

    def test_skill_suggestions_are_chat_and_can_be_declined(self):
        bot, client, sent = self._skill_bot()
        text = 'skill_up 352 3 or save the points?'
        bot._queue_text('w:Alice', 'whisper', 'Alice', text)
        with patch('tmw_mcp.skills.skill_name', side_effect={352: 'Speed', 339: 'Focusing'}.get):
            job = self._chat_reply(bot, reply='I want to save those points.')
        prompt = job.messages[-1]['content']
        self.assertIn(text, prompt)
        self.assertIn('unspent stat points: 80', prompt)
        self.assertIn('Unspent skill points: 2', prompt)
        self.assertIn('[352] Speed level 2 (focused), level 3 costs 2 points', prompt)
        self.assertIn('[339] Focusing level 1, cannot raise with points', prompt)
        self.assertIsNone(bot._pending_skill)
        self.assertEqual(sent, [])

    def test_skill_request_reports_only_server_confirmed_progress(self):
        bot, client, sent = self._skill_bot()
        bot._queue_text('w:Alice', 'whisper', 'Alice', 'Would Speed help?')
        self._chat_reply(bot, 'skill_up', {'skill_id': 352, 'level': 3}, reply='I reached level 8!')
        self.assertEqual(sent, [struct.pack('<HH', 0x0112, 352)])
        self.assertNotIn('level 8', str(bot.histories))
        with patch.object(client, 'whisper') as whisper, \
                patch('tmw_npc.npc.skill_name', return_value='Speed'):
            bot._check_skill_result()
            client._handle_packet(parse_packet(0x010e, struct.pack('<5HB', 0x010e, 352, 3, 0, 0, 1)))
            bot._check_skill_result()
            whisper.assert_not_called()
            client._handle_packet(parse_packet(0x00b0, struct.pack('<HHI', 0x00b0, 12, 0)))
            bot._check_skill_result()
            bot._check_skill_result()
            whisper.assert_called_once_with('Alice', 'I raised Speed to level 3. I have 0 skill points left.')
        self.assertIsNone(bot._pending_skill)
        self.assertEqual(client.player.status_point, 80)
        self.assertEqual(len(sent), 1)
        self.assertIn('level 3', bot.histories['w:Alice'][-1]['content'])
        self.assertIn('Unspent skill points: 0', bot._prompt_context('Alice'))

    def test_skill_timeout_does_not_repeat_or_announce_success(self):
        bot, client, sent = self._skill_bot()
        call = ToolCall('up', 'skill_up', {'skill_id': 352, 'level': 3})
        bot._handle_result(self._text_result(tool_calls=[call], reply='Done!'))
        bot._tick_agent()
        self.assertTrue(bot._slow_jobs.empty())
        client.last_skill_raise.deadline = 0
        with patch.object(client, 'whisper') as whisper:
            bot._check_skill_result()
            bot._check_skill_result()
            self.assertIn('could not confirm', whisper.call_args.args[-1])
            whisper.assert_called_once()
        self.assertEqual(sent, [struct.pack('<HH', 0x0112, 352)])
        self.assertEqual(client.player.skill_point, 2)

    def test_skill_increase_requires_a_standalone_offered_direct_decision(self):
        call = ToolCall('up', 'skill_up', {'skill_id': 352, 'level': 3})
        for kind in ('chime', 'afterthought', 'npc_range', 'agent', 'walk_result'):
            with self.subTest(kind=kind):
                bot, client, sent = self._skill_bot()
                self.assertNotIn('skill_up', [s['function']['name'] for s in bot._background_tools()])
                bot._handle_result(self._text_result(kind=kind, reply='', tool_calls=[call]))
                self.assertFalse(sent)
        for change in (dict(tools=[]), dict(generation=-1), dict(busy=True),
                       dict(allowed=['skills']), dict(extra=True)):
            with self.subTest(change=change):
                bot, client, sent = self._skill_bot()
                client.npc_dialog_open = change.pop('busy', False)
                bot.cfg['tool_allow'] = change.pop('allowed', None)
                calls = [call, ToolCall('look', 'skills', {})] if change.pop('extra', False) else [call]
                with patch.object(client, 'whisper'):
                    bot._handle_result(self._text_result(reply='', tool_calls=calls, **change))
                self.assertFalse(sent)
                self.assertIsNone(bot._pending_skill)

    def test_skills_lookup_is_read_only_and_returns_to_the_model(self):
        bot, client, sent = self._skill_bot()
        bot._handle_result(self._text_result(reply='I have no points.', tool_calls=[
            ToolCall('look', 'skills', {})]))
        job = bot._jobs.get_nowait()
        self.assertIn('Unspent skill points: 2', job.messages[-2]['content'])
        self.assertNotIn('I have no points.', str(job.messages))
        self.assertEqual(sent, [])

    def test_stat_request_waits_for_server_confirmation(self):
        bot = self._bot()
        packets = []
        bot.client.map_conn.send_packet = packets.append
        res = self._text_result(user_text='Npc: increase your LUK to 6',
                                reply='I raised LUK.', tools=bot.tools,
                                tool_calls=[ToolCall(id='stat', name='stat',
                                                     arguments={'stat_name': 'luk'})])
        bot._handle_result(res)
        bot._check_stat_result()
        self.assertEqual(packets, [struct.pack('<HHB', 0xbb, 0x12, 0)])
        self.assertFalse(bot.client.calls)
        bot.client.player.luk = 6
        bot.client.player.status_point = 58
        bot._check_stat_result()
        bot._check_stat_result()
        job = bot._jobs.get_nowait()
        self.assertEqual(job.messages[-1]['content'], 'LUK increased from 5 to 6. 58 status points left.')
        self.assertIsNone(job.tools)
        bot._handle_result(self._text_result(kind=job.kind, messages=job.messages,
                                             reply='A little luck never hurts. My LUK is 6 now.'))
        self.assertEqual(bot.client.calls, [('whisper', 'Alice', 'A little luck never hurts. My LUK is 6 now.')])

    def test_stat_timeout_does_not_resend_or_claim_success(self):
        bot = self._bot()
        packets = []
        bot.client.map_conn.send_packet = packets.append
        res = self._text_result(reply='', user_text='increase your INT', tools=bot.tools, tool_calls=[
            ToolCall(id='stat', name='stat', arguments={'stat_name': 'int'})])
        bot._handle_result(res)
        bot._pending_stat.deadline = 0
        bot._check_stat_result()
        self.assertEqual(len(packets), 1)
        job = bot._jobs.get_nowait()
        bot._handle_result(self._text_result(kind=job.kind, messages=job.messages, error='unavailable'))
        self.assertIn('could not confirm', bot.client.calls[-1][-1])

    def test_stat_refuses_invalid_or_unaffordable_requests(self):
        bot = self._bot()
        bot.client.player.status_point = 1
        packets = []
        bot.client.map_conn.send_packet = packets.append
        for args in ({'stat_name': 'luk'}, {'stat_name': 'speed'},
                     {'stat_name': 'luk', 'amount': 20}):
            self.assertTrue(run_tool(bot.client, 'stat', args, channel='public',
                                     sender='Alice', cfg=bot.cfg).startswith('Error:'))
        self.assertFalse(packets)
        self.assertNotIn('stat', [t['function']['name'] for t in bot._background_tools()])

    def test_affordable_stat_targets_include_price_steps_and_cap(self):
        for current, points, expected in [(0, 100, 0), (1, 0, 1), (10, 4, 11),
                                          (10, 5, 12), (1, 169, 45), (1, 170, 46),
                                          (1, 91, 31), (98, 1000, 99)]:
            with self.subTest(current=current, points=points):
                self.assertEqual(affordable_target(current, points), expected)

    def test_stat_decisions_use_the_remaining_pool_after_each_confirmed_target(self):
        bot, client, sent, _ = self._planning_bot()
        client.player.luk = client.player.dex = 1
        client.player.status_point = 261
        for attr, code, target, costs, left in [
                ('luk', 0x12, 46, [2, 3, 4, 5, 6], 91),
                ('dex', 0x11, 31, [2, 3, 4], 1)]:
            bot._queue_text('w:Alice', 'whisper', 'Alice', 'How about the next quest requirement?')
            job = self._chat_reply(bot, 'stat', {'stat_name': attr, 'target': target})
            context = job.messages[-1]['content']
            if attr == 'luk':
                self.assertIn('LUK 2 to 59', context)
            else:
                self.assertIn('LUK 46', context)
                self.assertIn('DEX 2 to 31', context)
                self.assertIn('unspent stat points: 91', context)
            for before in range(1, target):
                self.assertEqual(sent, [struct.pack('<HHB', 0xbb, code, 0)])
                sent.clear()
                balance = client.player.status_point - costs[(before - 1) // 10]
                for field, value in [(9, balance), (code, before + 1)]:
                    packet = parse_packet(0xb0, struct.pack('<HHI', 0xb0, field, value))
                    bot.handle_event(*client._handle_packet(packet))
                    bot._check_stat_result()
                    if field == 9:
                        self.assertFalse(sent)
            self.assertFalse(sent)
            self.assertIsNone(bot._pending_stat)
            report = bot._jobs.get_nowait()
            self.assertEqual(report.kind, 'stat_result')
            self.assertEqual(report.messages[-1]['content'],
                             f'{attr.upper()} increased from 1 to {target}. {left} status points left.')

    def test_stat_target_advances_on_confirmations_and_stops_at_target(self):
        bot = self._bot()
        packets = []
        bot.client.map_conn.send_packet = packets.append
        bot._handle_result(self._text_result(user_text='Maybe toughen up a bit?',
                           tool_calls=[ToolCall(id='s', name='stat', arguments={'stat_name': 'vit', 'target': 8})]))
        for value, count in [(5, 1), (6, 2), (6, 2), (7, 3), (8, 3)]:
            bot.client.player.vit = value
            bot._check_stat_result()
            self.assertEqual(len(packets), count)
        self.assertIsNone(bot._pending_stat)
        self.assertIn('VIT increased from 5 to 8.', bot._jobs.get_nowait().messages[-1]['content'])
        self.assertTrue(bot._jobs.empty())

    def test_stat_target_timeout_reports_only_confirmed_progress(self):
        bot = self._bot()
        bot.client.map_conn.send_packet = lambda packet: None
        bot._handle_result(self._text_result(user_text='raise VIT to 10',
                           tool_calls=[ToolCall(id='s', name='stat', arguments={'stat_name': 'vit', 'target': 10})]))
        bot.client.player.vit = 6
        bot._check_stat_result()
        bot._pending_stat.deadline = 0
        bot._check_stat_result()
        self.assertEqual(bot._jobs.get_nowait().messages[-1]['content'],
                         'VIT increased from 5 to 6. I could not confirm the next increase.')

    def test_stat_advice_can_be_declined_without_retry(self):
        bot = self._bot()
        bot._handle_result(self._text_result(user_text='Npc, increase your VIT to 20',
                                             reply='I want to save my points for DEX.'))
        self.assertIsNone(bot._pending_stat)
        self.assertTrue(bot._jobs.empty())
        self.assertIn('save my points', bot.client.calls[-1][-1])

    def test_stat_cancellation_is_a_decision_before_the_next_increase(self):
        for cancel in (True, False):
            with self.subTest(cancel=cancel):
                bot = self._bot()
                bot._handle_result(self._text_result(
                    reply='', tool_calls=[ToolCall('raise', 'stat', {'stat_name': 'vit', 'target': 8})]))
                bot._queue_text('w:Alice', 'whisper', 'Alice', 'cancel stats')
                self.assertEqual(bot._pending_stat.target, 8)
                bot.client.player.vit = 6
                bot._check_stat_result()
                self.assertEqual(bot._pending_stat.last_confirmed, 5)
                if cancel:
                    self._chat_reply(bot, 'cancel_action', {'action': 'stats'})
                else:
                    self._chat_reply(bot, reply="I still want more vitality.")
                bot._check_stat_result()
                if cancel:
                    self.assertIsNone(bot._pending_stat)
                else:
                    self.assertEqual(bot._pending_stat.last_confirmed, 6)

    def _storage_bot(self):
        bot = self._bot()
        c = bot.client = GameClient()
        packets = []
        c.map_conn = SimpleNamespace(send_packet=packets.append)
        c.beings[110000001] = SimpleNamespace(
            block_id=110000001, species=111, max_hp=0, name='Storage#hurns', x=0, y=1)
        c.inventory[27] = SimpleNamespace(name_id=727, amount=4, equipped=0)

        def receive(code, fmt='', *args):
            data = struct.pack('<H' + fmt, code, *args)
            bot.handle_event(*c._handle_packet(parse_packet(code, data)))

        return bot, packets, receive

    def test_item_and_stat_questions_and_requests_go_to_the_model(self):
        for text in ('Npc, store 2 Itens in storage', 'withdraw all Boots', 'list storage',
                     'Npc, raise vitality to 8', 'Npc sell 3 Diamond Powders at Potions',
                     'drop all Itens', 'buy a Potion', 'what did you sell?',
                     'list item IDs and quantities', 'what is the item id of Boots?',
                     'how many pairs of Boots do you carry?'):
            with self.subTest(text=text):
                bot, sent, _ = self._storage_bot()
                bot.cfg['debounce_seconds'] = 0
                bot._queue_text('w:Alice', 'whisper', 'Alice', text)
                bot._dispatch_pending()
                job = bot._jobs.get_nowait()
                self.assertEqual(job.user_text, text)
                self.assertIn(text, job.messages[-1]['content'])
                self.assertFalse(sent)
                self.assertIsNone(bot._item_turn)
                self.assertIsNone(bot._shop)

    def _storage_call(self, bot, action, **args):
        bot._dispatch_dialog()
        job = bot._jobs.get_nowait()
        self.assertIn(action, [t['function']['name'] for t in job.tools])
        self._dialog_reply(bot, job, ToolCall(id='c', name=action, arguments=args))
        return job

    def _open_storage(self):
        bot, sent, receive = self._storage_bot()
        call = ToolCall(id='c', name='npc', arguments={'npc_id': 110000001})
        bot._handle_result(self._text_result(reply='', user_text='Could you stash a couple of those?',
                                             tool_calls=[call]))
        self.assertEqual(sent, [build_npc_click(110000001)])
        receive(0xf2, 'HH', 0, 500)
        return bot, sent, receive

    def _shorts(self, client, slots, *, storage=False):
        code = 0xa6 if storage else 0xa4
        data = struct.pack('<HH', code, 4 + 20 * len(slots)) + b''.join(
            struct.pack('<HHB15x', idx, 610, 5) for idx in slots)
        client._handle_packet(parse_packet(code, data))

    @patch('tmw_npc.storage.item_name', side_effect={610: 'Jeans Shorts', 727: 'Iten'}.__getitem__)
    def test_inventory_and_storage_can_be_inspected_together_before_a_transfer(self, _):
        inventory = ToolCall('bag', 'inventory', {})
        for calls in [(ToolCall('chest', 'storage', {}), inventory),
                      (inventory, ToolCall('chest', 'storage', {'item': 'jeans shorts'}))]:
            with self.subTest(calls=calls):
                bot, sent, receive = self._open_storage()
                self._shorts(bot.client, (3,), storage=True)
                receive(0xf4, 'HIH11x', 4, 1, 727)
                receive(0xf2, 'HH', 2, 500)
                bot._dispatch_dialog()
                self._dialog_reply(bot, bot._jobs.get_nowait(), *calls)
                self.assertEqual(sent[1:], [])
                self.assertEqual(bot._dialog.steps, 1)
                self.assertIsNone(bot._dialog.storage.pending)
                job = self._storage_call(bot, 'deposit', index=27, count=2)
                context = job.messages[-1]['content']
                self.assertIn('[slot 27; item ID 727]', context)
                self.assertIn('Jeans Shorts (item ID 610, slot 3)', context)
                self.assertEqual('Iten (item ID 727, slot 4)' in context,
                                 calls[0].name == 'storage')
                self.assertEqual(sent[1:], [struct.pack('<HHI', 0xf3, 27, 2)])
                receive(0xf4, 'HIH11x', 4, 2, 727)
                receive(0xaf, 'HH', 27, 2)
                job = self._storage_call(bot, 'close_storage')
                self.assertIn('Deposited 2 x Iten', job.messages[-1]['content'])
                self.assertEqual(sent[-1], b'\xf7\x00')

    def test_storage_never_executes_part_of_a_mixed_decision(self):
        inventory = ToolCall('bag', 'inventory', {})
        deposit = ToolCall('put', 'deposit', {'index': 27, 'count': 1})
        withdraw = ToolCall('take', 'withdraw', {'index': 3, 'count': 1})
        close = ToolCall('end', 'close_storage', {})
        for calls in [(deposit, inventory), (inventory, withdraw), (deposit, withdraw),
                      (close, inventory), (deposit, close)]:
            with self.subTest(calls=calls):
                bot, sent, _ = self._open_storage()
                self._shorts(bot.client, (3,), storage=True)
                bot._dispatch_dialog()
                self._dialog_reply(bot, bot._jobs.get_nowait(), *calls)
                self.assertEqual(sent[1:], [])
                self.assertFalse(bot._dialog.storage.results)
                self.assertIsNone(bot._dialog.storage.pending)
                job = self._storage_call(bot, 'close_storage')
                self.assertIn('No calls ran', job.messages[-1]['content'])
                self.assertEqual(sent[1:], [b'\xf7\x00'])

    def test_storage_respects_the_tool_limit_and_bounds_repeated_invalid_turns(self):
        bot, sent, receive = self._open_storage()
        bot.cfg['max_tool_calls'] = 1
        for attempt in range(3):
            self.assertFalse(sent[1:])
            bot._dispatch_dialog()
            job = bot._jobs.get_nowait()
            self.assertIn('Call one tool per turn', job.messages[0]['content'])
            self.assertEqual('No calls ran' in job.messages[-1]['content'], attempt > 0)
            self._dialog_reply(bot, job, ToolCall('bag', 'inventory', {}),
                               ToolCall('chest', 'storage', {}))
        self.assertEqual(sent[1:], [b'\xf7\x00'])
        receive(0xf8)
        report = bot._jobs.get_nowait()
        self.assertIn('Repeated incompatible storage actions', report.messages[-1]['content'])
        self.assertNotIn('Carried weight', report.messages[-1]['content'])

    def test_storage_checks_every_call_before_using_any_tool(self):
        for bad in (ToolCall('bad', 'storage', {}, arguments_ok=False),
                    ToolCall('bad', 'drop', {'item': '727', 'count': 1})):
            with self.subTest(bad=bad):
                bot, sent, _ = self._open_storage()
                bot._dispatch_dialog()
                with patch('tmw_npc.npc.run_tool') as run:
                    self._dialog_reply(bot, bot._jobs.get_nowait(),
                                       ToolCall('bag', 'inventory', {}), bad)
                    run.assert_not_called()
                self.assertEqual(sent[1:], [b'\xf7\x00'])
                self.assertIsNone(bot._dialog.storage.pending)

    @patch('tmw_npc.storage.item_name', side_effect={610: 'Jeans Shorts', 727: 'Iten'}.__getitem__)
    def test_one_storage_decision_moves_28_pairs_and_waits_for_each_slot(self, _):
        bot, sent, receive = self._open_storage()
        self._shorts(bot.client, range(30, 60))
        bot.client.inventory[31].equipped = 1
        self._storage_call(bot, 'deposit', item='Jeans Shorts', count=28)
        slots = [idx for idx in range(30, 59) if idx != 31]
        for destination, idx in enumerate(slots, 1):
            bot._dispatch_dialog()
            self.assertTrue(bot._jobs.empty())
            self.assertEqual(len(sent), destination + 1)
            self.assertEqual(sent[-1], struct.pack('<HHI', 0xf3, idx, 1))
            receive(0xf4, 'HIH11x', destination, 1, 610)
            receive(0xf2, 'HH', destination, 500)
            bot._dispatch_dialog()
            self.assertEqual(len(sent), destination + 1)
            receive(0xaf, 'HH', idx, 1)
        self.assertEqual(set(bot.client.inventory), {27, 31, 59})
        self.assertEqual(len(bot.client.storage), 28)
        self.assertEqual(bot._dialog.steps, 1)
        job = self._storage_call(bot, 'close_storage')
        self.assertIn('Deposited 28 x Jeans Shorts from 28 inventory slots.',
                      job.messages[-1]['content'])

    @patch('tmw_npc.storage.item_name', return_value='Jeans Shorts')
    def test_withdraw_all_waits_for_the_matching_storage_slot(self, _):
        bot, sent, receive = self._open_storage()
        self._shorts(bot.client, (8, 3, 5), storage=True)
        self._storage_call(bot, 'withdraw', item='610', count='all')
        for i, idx in enumerate((3, 5, 8), 1):
            bot._dispatch_dialog()
            self.assertEqual(sent[-1], struct.pack('<HHI', 0xf5, idx, 1))
            self.assertEqual(len(sent), i + 1)
            receive(0xf6, 'HI', idx, 1)
            receive(0xf6, 'HI', idx, 1)
        job = self._storage_call(bot, 'close_storage')
        self.assertIn('Withdrew 3 x Jeans Shorts from 3 storage slots.', job.messages[-1]['content'])

    @patch('tmw_npc.storage.item_name', return_value='Jeans Shorts')
    def test_bulk_deposit_preflights_quantity_item_and_capacity(self, _):
        bot, sent, receive = self._open_storage()
        self._shorts(bot.client, (30, 31, 32))
        bot.client.inventory[31].equipped = 1
        for args in (dict(item='610', count=3), dict(item='610', count=True),
                     dict(index=30, count=2), dict(item='Jeans Shorts', count=2)):
            self._storage_call(bot, 'deposit', **args)
            self.assertIsNone(bot._dialog.storage.pending)
        receive(0xf2, 'HH', 499, 500)
        self._storage_call(bot, 'deposit', item='610', count=2)
        self.assertEqual(len(sent), 1)
        self.assertIn('storage slots', bot._dialog.storage.results[-1])

    @patch('tmw_npc.storage.item_name', return_value='Jeans Shorts')
    def test_bulk_deposit_stops_on_changed_slot_interruption_or_missing_receipt(self, _):
        for change in ('replaced', 'equipped', 'interrupted', 'timeout', 'closed'):
            with self.subTest(change=change):
                bot, sent, receive = self._open_storage()
                self._shorts(bot.client, (30, 31, 32))
                self._storage_call(bot, 'deposit', item='610', count='all')
                receive(0xf4, 'HIH11x', 1, 1, 610)
                receive(0xaf, 'HH', 30, 1)
                if change == 'replaced':
                    bot.client.inventory[31].name_id = 777
                elif change == 'equipped':
                    bot.client.inventory[31].equipped = 1
                elif change == 'interrupted':
                    bot._queue_text('w:Alice', 'whisper', 'Alice', 'Please stop.')
                    self.assertFalse(bot._dialog.storage.closing)
                    self._chat_reply(bot, 'cancel_action', {'action': 'storage'})
                elif change == 'timeout':
                    bot._dispatch_dialog()
                    receive(0xf4, 'HIH11x', 1, 1, 610)
                    receive(0xaf, 'HH', 30, 1)
                    bot._dialog.deadline = 0
                if change != 'closed':
                    bot._dispatch_dialog()
                    self.assertEqual(sent[-1], b'\xf7\x00')
                receive(0xf8)
                report = bot._jobs.get_nowait().messages[-1]['content']
                self.assertIn('Deposited 1 x Jeans Shorts from inventory slot 30.', report)
                self.assertEqual('Unconfirmed deposit' in report, change == 'timeout')
                requests = [p for p in sent if p[:2] == b'\xf3\x00']
                self.assertEqual(len(requests), 2 if change == 'timeout' else 1)

    def test_bulk_deposit_interrupted_while_waiting_for_server(self):
        for reason in ('warp', 'death', 'stop'):
            with self.subTest(reason=reason):
                bot, sent, receive = self._open_storage()
                client = bot.client
                self._shorts(client, (30, 31))
                self._storage_call(bot, 'deposit', item='610', count=2)
                with self.assertRaises(ValueError):
                    bot._dialog.storage.request(client, 'deposit', {'index': 31, 'count': 1})
                receive(0xf4, 'HIH11x', 1, 1, 610)
                if reason == 'warp':
                    bot.handle_event(*client._handle_packet(ChangeMap('other', 1, 0)))
                elif reason == 'death':
                    bot.handle_event(*client._handle_packet(BeingRemove(client.account_id, reason=1)))
                else:
                    bot._queue_text('w:Alice', 'whisper', 'Alice', 'Please stop.')
                    self.assertFalse(bot._dialog.storage.closing)
                    self._chat_reply(bot, 'cancel_action', {'action': 'storage'})
                receive(0xaf, 'HH', 30, 1)
                bot._dispatch_dialog()
                if reason != 'warp':
                    self.assertTrue(bot._dialog.storage.closing)
                    receive(0xf8)
                    report = bot._jobs.get_nowait().messages[-1]['content']
                    self.assertIn('Deposited 1 x ', report)
                    self.assertIn('Remaining transfers cancelled.', report)
                self.assertIsNone(bot._dialog)
                self.assertEqual([p for p in sent if p[:2] == b'\xf3\x00'],
                                 [struct.pack('<HHI', 0xf3, 30, 1)])

    @patch('tmw_npc.storage.item_name', return_value='Iten')
    def test_storage_multiple_transfers_and_server_feedback(self, _):
        bot, sent, receive = self._open_storage()
        job = self._storage_call(bot, 'deposit', item='Iten', count=2)
        self.assertIn('stash a couple', job.messages[-1]['content'])
        self.assertEqual(sent[1:], [struct.pack('<HHI', 0xf3, 27, 2)])
        bot._dispatch_dialog()
        self.assertTrue(bot._jobs.empty())
        receive(0xf4, 'HIH11x', 1, 2, 727)
        receive(0xf2, 'HH', 1, 500)
        receive(0xaf, 'HH', 27, 2)
        job = self._storage_call(bot, 'storage')
        self.assertIn('Deposited 2 x Iten from inventory slot 27.', job.messages[-1]['content'])
        job = self._storage_call(bot, 'withdraw', item='727', count='all')
        self.assertIn('Storage 1/500: 2 x Iten', job.messages[-1]['content'])
        self.assertEqual(sent[-1], struct.pack('<HHI', 0xf5, 1, 2))
        receive(0xf6, 'HI', 2, 2)
        bot._dispatch_dialog()
        self.assertTrue(bot._jobs.empty())
        receive(0xf6, 'HI', 1, 2)
        job = self._storage_call(bot, 'close_storage')
        self.assertIn('Withdrew 2 x Iten from storage slot 1.', job.messages[-1]['content'])
        self.assertEqual(sent[-1], b'\xf7\x00')
        receive(0xf8)
        report = bot._jobs.get_nowait()
        self.assertEqual(report.kind, 'storage_result')
        events = report.messages[-1]['content']
        self.assertLess(events.index('Item storage opened.'), events.index('Deposited 2 x Iten'))
        self.assertLess(events.index('Withdrew 2 x Iten from storage slot 1.'),
                        events.index('Item storage closed after a client request.'))
        self.assertFalse(bot.client.npc_dialog_open)
        self.assertIsNone(bot._dialog)

    def test_server_closure_discards_outstanding_inspection_without_guessing_a_timeout(self):
        bot, sent, receive = self._open_storage()
        bot._dispatch_dialog()
        job = bot._jobs.get_nowait()
        receive(0xf8)
        self._dialog_reply(bot, job, ToolCall('bag', 'inventory', {}),
                           ToolCall('chest', 'storage', {}))
        report = bot._jobs.get_nowait()
        self.assertEqual(report.kind, 'storage_result')
        self.assertIn('The server closed item storage without a client request.',
                      report.messages[-1]['content'])
        self.assertFalse(sent[1:])
        self.assertTrue(bot._jobs.empty())

    @patch('tmw_npc.storage.item_name', side_effect={1201: 'Knife', 727: 'Iten'}.__getitem__)
    def test_storage_resolves_duplicate_gear_by_source_slot(self, _):
        bot, sent, receive = self._open_storage()
        receive(0xa4, 'HHHB15xHHB15x', 44, 6, 1201, 4, 7, 1201, 4)
        receive(0xa6, 'HHHB15xHHB15x', 44, 1, 1201, 4, 2, 1201, 4)
        self._storage_call(bot, 'storage')
        job = self._storage_call(bot, 'deposit', item='Knife', count=1)
        self.assertIn('slot 1', job.messages[-1]['content'])
        self.assertIn('slot 2', job.messages[-1]['content'])
        job = self._storage_call(bot, 'deposit', item='727', index=6, count=1)
        self.assertIn('Matches in slots 6, 7.', job.messages[-1]['content'])
        self._storage_call(bot, 'withdraw', index=True, count=1)
        bot.client.inventory[7].equipped = 1
        self._storage_call(bot, 'deposit', index=7, count=1)
        self.assertEqual(len(sent), 1)
        self._storage_call(bot, 'deposit', index=6, count='all')
        self.assertEqual(sent[-1], struct.pack('<HHI', 0xf3, 6, 1))
        receive(0xf4, 'HIH11x', 3, 1, 1201)
        receive(0xaf, 'HH', 6, 1)
        self._storage_call(bot, 'withdraw', index=2, item='1201', count=1)
        self.assertEqual(sent[-1], struct.pack('<HHI', 0xf5, 2, 1))
        receive(0xf6, 'HI', 2, 1)
        self.assertIsNone(bot._dialog.storage.pending)
        self.assertEqual(len(sent), 3)

    def test_closed_storage_returns_recovery_advice_to_model(self):
        bot, sent, _ = self._storage_bot()
        bot.client.beings.clear()
        call = ToolCall(id='c', name='storage', arguments={})
        bot._handle_result(self._text_result(reply='', tool_calls=[call]))
        job = bot._jobs.get_nowait()
        self.assertIn('banker', job.messages[-2]['content'])
        self.assertFalse(sent)

    def test_storage_discards_decision_after_requester_interruption(self):
        bot, sent, receive = self._open_storage()
        bot._dispatch_dialog()
        job = bot._jobs.get_nowait()
        bot._queue_text('w:Alice', 'whisper', 'Alice', 'Actually, hold on.')
        call = ToolCall(id='c', name='deposit', arguments={'item': '727', 'count': 1})
        self._dialog_reply(bot, job, call)
        self.assertFalse(sent[1:])
        self._chat_reply(bot, 'cancel_action', {'action': 'storage'})
        self.assertEqual(sent[1:], [b'\xf7\x00'])
        receive(0xf8)
        self.assertIsNone(bot._dialog)

    def test_conversation_does_not_close_or_repeat_an_accepted_storage_transfer(self):
        bot, sent, receive = self._open_storage()
        self._shorts(bot.client, (30, 31))
        self._storage_call(bot, 'deposit', item='610', count=2)
        bot._queue_text('w:Alice', 'whisper', 'Alice', 'Is there much room left?')
        receive(0xf4, 'HIH11x', 1, 1, 610)
        receive(0xaf, 'HH', 30, 1)
        bot._dispatch_dialog()
        self.assertEqual(sent[1:], [struct.pack('<HHI', 0xf3, 30, 1)])
        self._chat_reply(bot, reply='Plenty.')
        bot._dispatch_dialog()
        self.assertEqual(sent[1:], [struct.pack('<HHI', 0xf3, i, 1) for i in (30, 31)])

    def test_storage_without_a_request_closes_without_moving_items(self):
        bot, sent, receive = self._storage_bot()
        receive(0xf2, 'HH', 0, 500)
        receive(0xf8)
        self.assertEqual(sent, [b'\xf7\x00'])
        self.assertTrue(bot._jobs.empty())

    def test_expired_storage_decision_closes_without_sending_a_transfer(self):
        bot, sent, receive = self._open_storage()
        bot._dispatch_dialog()
        bot._dialog.deadline = 0
        self._dialog_reply(bot, bot._jobs.get_nowait(),
                           ToolCall('put', 'deposit', {'index': 27, 'count': 1}))
        self.assertEqual(sent[1:], [b'\xf7\x00'])
        receive(0xf8)
        self.assertIn('Timed out waiting for a storage decision',
                      bot._jobs.get_nowait().messages[-1]['content'])

    @patch('tmw_npc.storage.item_name', return_value='Iten')
    def test_storage_failure_and_timeout_do_not_repeat(self, _):
        bot, sent, receive = self._open_storage()
        self._storage_call(bot, 'deposit', item='Iten', count=5)
        job = self._storage_call(bot, 'deposit', item='Iten', count=1)
        self.assertIn('No transfer sent', job.messages[-1]['content'])
        bot._dialog.deadline = 0
        bot._dispatch_dialog()
        self._dialog_reply(bot, job, ToolCall(id='c', name='deposit', arguments={'item': 'Iten', 'count': 1}))
        self.assertEqual(sent[1:], [struct.pack('<HHI', 0xf3, 27, 1), b'\xf7\x00'])
        receive(0xf8)
        report = bot._jobs.get_nowait().messages[-1]['content']
        self.assertIn('Unconfirmed deposit', report)
        self.assertIn('Timed out waiting for a transfer receipt', report)

    def test_banker_storage_with_and_without_close2(self):
        for close_first in (False, True):
            bot, sent, npc_id = self._open_menu()
            c = bot.client
            c.npc_choices = ['Open my storage', 'Deposit', 'Withdraw', 'Nevermind']
            self._storage_call(bot, 'npc_choose', choice=1)
            if close_first:
                close = struct.pack('<HIH8x', 0x212, npc_id, 5)
                bot.handle_event(*c._handle_packet(parse_packet(0x212, close)))
                bot._dispatch_dialog()
                self.assertEqual(sent[-1], build_npc_close(npc_id))
            bot.handle_event(*c._handle_packet(parse_packet(0xf2, struct.pack('<HHH', 0xf2, 0, 500))))
            self._storage_call(bot, 'storage')
            job = self._storage_call(bot, 'close_storage')
            self.assertIn('Storage 0/500', job.messages[-1]['content'])
            bot.handle_event(*c._handle_packet(parse_packet(0xf8, b'\xf8\x00')))
            self.assertEqual(bot._jobs.get_nowait().kind, 'storage_result')
            if not close_first:
                bot.handle_event(*c._handle_packet(NpcNext(npc_id=npc_id)))
                bot._dispatch_dialog()
                self.assertEqual(sent[-1], build_npc_next(npc_id))
                bot.handle_event(*c._handle_packet(NpcChoice(npc_id=npc_id, choices=c.npc_choices)))
                job = self._storage_call(bot, 'npc_choose', choice=4)
                self.assertIn('Item storage finished', job.messages[-1]['content'])
                bot.handle_event(*c._handle_packet(NpcClose(npc_id=npc_id)))
                bot._dispatch_dialog()
            self.assertIsNone(bot._dialog)
            self.assertFalse(c.npc_dialog_open)

    @patch('tmw_npc.npc.item_name', return_value='Iten')
    def test_chosen_drop_uses_type_id_not_slot_and_waits_for_removal(self, _):
        for name, count in (('Iten', 2), ('727', 'all')):
            bot, packets, _ = self._storage_bot()
            c = bot.client
            c.inventory[27].amount = 2
            call = ToolCall('offer', 'drop', {'item': name, 'count': count})
            res = self._text_result(user_text='Could you share those?', reply='Here!',
                                    tool_calls=[call])
            bot._handle_result(res)
            bot._handle_result(res)
            drops = [p for p in packets if p[:2] == b'\xa2\x00']
            self.assertEqual(drops, [struct.pack('<HHH', 0xa2, 27, 2)])
            self.assertFalse(bot._recent_events)
            bot.handle_event(*c._handle_packet(InventoryRemove(index=27, amount=2)))
            self.assertIn('confirmed removal of 2 x Iten', bot._recent_events[-1])
            self.assertIsNone(bot._item_turn)

    def test_invalid_or_stale_drop_never_sends_a_packet(self):
        for case in ('slot', 'equipped', 'ambiguous', 'missing', 'boolean', 'extra',
                     'zero', 'short', 'stale', 'background', 'batched', 'unoffered'):
            with self.subTest(case=case):
                bot, sent, _ = self._storage_bot()
                args = {'item': '727', 'count': 1}
                call = ToolCall('drop', 'drop', args)
                res = self._text_result(user_text='drop 1 Iten', reply='', tool_calls=[call])
                if case == 'slot':
                    args['item'] = '27'
                elif case == 'equipped':
                    bot.client.inventory[27].equipped = 1
                elif case == 'ambiguous':
                    bot.client.inventory[28] = bot.client.inventory[27]
                elif case == 'missing':
                    del args['count']
                elif case == 'extra':
                    args['index'] = 27
                elif case in ('boolean', 'zero', 'short'):
                    args['count'] = {'boolean': True, 'zero': 0, 'short': 5}[case]
                elif case == 'stale':
                    res.generation = -1
                elif case == 'background':
                    res.kind = 'afterthought'
                elif case == 'batched':
                    res.tool_calls.append(call)
                elif case == 'unoffered':
                    res.tools = []
                bot._handle_result(res)
                self.assertIsNone(bot._item_turn)
                self.assertFalse(any(p[:2] == b'\xa2\x00' for p in sent))

    def test_inventory_query_gives_the_model_the_whole_inventory(self):
        bot, sent, _ = self._storage_bot()
        for i in range(2, 26):
            bot.client.inventory[i] = SimpleNamespace(name_id=501, amount=1, equipped=0)
        bot._handle_result(self._text_result(
            user_text='How many Itens do you have?', reply='',
            tool_calls=[ToolCall('check', 'inventory', {})]))
        job = bot._jobs.get_nowait()
        self.assertIn('[slot 27; item ID 727]', job.messages[-2]['content'])
        self.assertFalse(sent)

    def test_invented_sale_claim_uses_confirmed_record(self):
        bot = self._bot()
        bot._handle_result(self._text_result(reply="I must've sold the Kid Book."))
        self.assertIn('no confirmed sale', bot.client.calls[-1][-1])

    def test_gold_events_use_packet_order_not_final_batch_balance(self):
        bot = self._bot()
        bot.client.player.zeny = 1100
        for value in (135, 1135, 1100):
            bot.handle_event('stat', SimpleNamespace(sp_type=SP_ZENY, value=value))
        self.assertEqual(list(bot._recent_events), [
            'Gold balance changed by +1000 gp to 1135 gp.',
            'Gold balance changed by -35 gp to 1100 gp.'])
        self.assertIn('Gold: 1100 gp; unspent stat points: 60',
                      bot._prompt_context('Alice'))

    def test_warps_reset_idle_wander_anchor_and_timer(self):
        bot = self._bot()
        bot.cfg.update(wander_min_interval=60, wander_max_interval=60)
        with patch('tmw_npc.npc.time.monotonic', return_value=5):
            for event, x in [('map_change', 112), ('map_server_change', 30)]:
                bot.client.player.x = x
                bot.handle_event(event, None)
                self.assertEqual(bot.home, (x, 50))
                self.assertEqual(bot.next_wander_at, 65)

    def test_idle_wander_does_not_cancel_a_queued_pickup(self):
        bot, client, packets, _ = self._planning_bot()
        bot.cfg.update(wander=True, wander_radius=0)
        bot.home = (5, 0)
        bot.next_wander_at = 0
        client.floor_items[7] = FloorItem(7, 610, 1, 1, 0)
        client.queue_pickup(7)
        with patch('tmw_mcp.maps.load_collision', return_value=None):
            bot._maybe_wander()
        client._advance_path()
        self.assertEqual(packets, [struct.pack('<HI', 0x9f, 7)])

    def test_player_verbs_do_not_override_the_models_reply(self):
        for verb in ('attack', 'kill', 'hunt', 'stop hunting', 'walk', 'follow',
                     'equip', 'drink', 'pick up', 'sit', 'stand', 'buy'):
            with self.subTest(verb=verb):
                bot = self._bot()
                reply = "I'd rather stay here."
                bot._handle_result(self._text_result(user_text=f'Npc, please {verb} now', reply=reply))
                self.assertEqual(bot.client.calls, [('whisper', 'Alice', reply)])
                self.assertTrue(bot._jobs.empty())

    def test_can_choose_a_different_tool_from_the_requested_action(self):
        bot = self._bot()
        bot._handle_result(self._text_result(
            user_text='Npc, attack that bat!', reply='I need to rest first.',
            tool_calls=[ToolCall('rest', 'sit', {})]))
        self.assertEqual(bot.client.calls, [('sit',), ('whisper', 'Alice', 'I need to rest first.')])
        self.assertTrue(bot._jobs.empty())

    def test_follow_tracks_requester_through_warp_until_stopped(self):
        bot, client, packets, _ = self._planning_bot()
        bot.cfg['debounce_seconds'] = 0
        bot.home = (0, 0)
        bot.next_wander_at = 0
        client.beings[123] = Being(123, 'Alice', x=6, y=0)
        client._hunt_type = 'Bat'
        client._auto_attack_target = 22

        def events():
            bot.handle_event(*client._handle_packet(ChatMessage(123, 'Alice : Npc, follow me!')))
            self.assertFalse(client._follow_target_name)
            self._chat_reply(bot, 'follow', {'target': 'Alice'})
            yield []
            self.assertEqual(client._follow_target_name, 'Alice')
            self.assertFalse(client._auto_attack_target or client._hunt_type)
            bot.agent.due = 0
            yield [client._handle_packet(BeingRemove(123, reason=3))]
            self.assertEqual(client._follow_state, 'warping')
            yield [client._handle_packet(ChangeMap('other', 2, 1))]
            yield [client._handle_packet(BeingSpawn(456, x=10, y=1))]
            self.assertIn(build_name_request(456), packets)
            yield [client._handle_packet(BeingNameResponse(456, 'Alice'))]
            self.assertEqual(client._follow_target_id, 456)
            self.assertEqual(move.call_args.args, (9, 1))
            bot.handle_event(*client._handle_packet(ChatMessage(456, 'Alice : Npc stop following me')))
            self.assertEqual(client._follow_target_name, 'Alice')
            self._chat_reply(bot, 'follow', {'target': ''})
            bot._relogin = True
            yield []

        stream = events()
        client.process_packets = lambda timeout: next(stream)
        maps = {'town': CollisionMap('town', 7, 1, [[True] * 7], warps=[(6, 0, 1, 1)]),
                'other': CollisionMap('other', 11, 2, [[True] * 11 for _ in range(2)])}
        with patch('tmw_mcp.maps.load_collision', side_effect=maps.get), \
                patch.object(client, 'walk_to') as move:
            bot._game_loop()
        self.assertEqual([call.args for call in move.call_args_list],
                         [(5, 0), (6, 0), (9, 1)])
        self.assertFalse(client._follow_target_name)
        self.assertTrue(bot._jobs.empty() and bot._slow_jobs.empty())

    def test_stop_following_finishes_only_the_step_already_sent(self):
        for corrected in (False, True):
            with self.subTest(corrected=corrected):
                bot, client, packets, _ = self._planning_bot()
                bot.cfg.update(debounce_seconds=0, wander=False)
                client.beings[123] = Being(123, 'Alice', x=6, y=0)

                def events():
                    bot.handle_event(*client._handle_packet(ChatMessage(123, 'Alice : Npc follow me')))
                    self._chat_reply(bot, 'follow', {'target': 'Alice'})
                    yield []
                    client._walk_arrival = float('inf')
                    yield [client._handle_packet(WalkResponse(x1=5, y1=0))]
                    bot.handle_event(*client._handle_packet(ChatMessage(123, 'Alice : Npc stop following')))
                    self._chat_reply(bot, 'follow', {'target': ''})
                    yield []
                    if corrected:
                        yield [client._handle_packet(PlayerStop(client.account_id, 2, 0))]
                    client._walk_arrival = 0
                    for _ in range(10):
                        yield []
                    bot._relogin = True
                    yield []

                stream = events()
                client.process_packets = lambda timeout: next(stream)
                bot._game_loop()
                self.assertEqual(packets.count(build_walk(5, 0)), 1)
                self.assertEqual(client.player.x, 2 if corrected else 5)
                self.assertIsNone(client._walk_dest)
                self.assertFalse(client._follow_target_name)

    def test_follow_records_sightings_and_crossings_without_new_decisions(self):
        bot, client, packets, npc_id = self._planning_bot()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        bot.travel = TravelLog(os.path.join(directory.name, 'travel.sqlite3'))
        bot.cfg.update(wander=False)
        client.beings[123] = Being(123, 'Alice', x=6, y=0)
        bot._queue_text('w:Alice', 'whisper', 'Alice', 'Want to come along?')
        self._chat_reply(bot, 'follow', {'target': 'Alice'})

        def events():
            yield [client._handle_packet(BeingSpawn(npc_id + 1, species=45, x=6)),
                   client._handle_packet(BeingRemove(123, reason=0))]
            self.assertEqual(client._follow_state, 'warping')
            yield [client._handle_packet(ChangeMap('other', 2, 1)),
                   client._handle_packet(BeingSpawn(npc_id + 2, species=100, x=7, y=1))]
            self.assertIn(build_name_request(npc_id + 2), packets)
            yield [client._handle_packet(BeingNameResponse(npc_id + 2, 'Banker')),
                   client._handle_packet(ChangeMap('cave', 5, 6))]
            bot._relogin = True
            yield []

        stream = events()
        client.process_packets = lambda timeout: next(stream)
        cmap = CollisionMap('town', 7, 1, [[True] * 7], warps=[(6, 0, 1, 1)])
        with patch('tmw_mcp.maps.load_collision', return_value=cmap), \
                patch.object(client, 'walk_to') as move:
            bot._game_loop()
        move.assert_called_once_with(6, 0)
        self.assertEqual(client._follow_target_name, 'Alice')
        self.assertTrue(bot._jobs.empty() and bot._slow_jobs.empty())
        self.assertFalse(bot.agent.goal)
        history = TravelLog(bot.travel.path).lookup({})
        self.assertIn('Vincent', history)
        self.assertIn('Banker', history)
        self.assertIn('other (7, 1)', history)
        self.assertIn('town (6, 0) to other (2, 1)', history)
        self.assertIn('cave (5, 6)', history)
        self.assertNotIn('Alice', history)
        self.assertIn('Map changed to other at (2, 1).', bot._recent_events)
        self.assertIn('Map changed to cave at (5, 6).', bot._recent_events)

    def test_chat_and_planner_can_consult_follow_history_without_acting(self):
        bot, client, packets, _ = self._planning_bot()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        bot.travel = TravelLog(os.path.join(directory.name, 'travel.sqlite3'))
        client._follow_target_name = 'Alice'
        bot.travel.before_packets(client)
        bot.travel.record([])
        client._follow_target_name = ''
        bot._handle_result(self._text_result(
            reply='He was at the docks.',
            tool_calls=[ToolCall('check', 'travel_log', {'npc': 'Vincent'})]))
        followup = bot._jobs.get_nowait()
        self.assertNotIn('docks', str(followup.messages))
        self.assertIn('town (4, 0)', followup.messages[-2]['content'])
        self.assertFalse(packets)
        planner, _, sent, _ = self._planning_bot()
        planner.travel = TravelLog(bot.travel.path)
        self._decide(planner, 'travel_log', map_id='town')
        self.assertIn('Vincent', planner.agent.messages[-1]['content'])
        self.assertIn('town (4, 0)', planner.agent.messages[-1]['content'])
        self.assertFalse(sent or planner.agent.waiting)

    def test_follow_and_stop_are_conversation_even_when_debounced(self):
        bot, client, packets, _ = self._planning_bot()
        client.beings[123] = Being(123, 'Alice')
        bot._queue_text('w:Alice', 'whisper', 'Alice', 'follow me')
        bot._queue_text('w:Alice', 'whisper', 'Alice', 'stop following')
        job = self._chat_reply(bot, reply="I'll stay here.")
        self.assertEqual(job.user_text, 'follow me\nstop following')
        self.assertFalse(client._follow_target_name or packets)
        self.assertTrue(bot._jobs.empty())

    def test_only_a_new_message_in_the_same_conversation_supersedes_a_decision(self):
        for speaker in ('Alice', 'Bob'):
            with self.subTest(speaker=speaker):
                bot, c, _, _ = self._planning_bot()
                bot.cfg.update(debounce_seconds=0)
                c.beings[123] = Being(123, 'Alice', x=2)
                bot._queue_text('w:Alice', 'whisper', 'Alice', 'Would you join me?')
                bot._dispatch_pending()
                job = bot._jobs.get_nowait()
                bot._queue_text('w:' + speaker, 'whisper', speaker, 'Hang on.')
                bot._results.put(self._text_result(
                    generation=job.generation, user_text=job.user_text, reply='Sure.',
                    tool_calls=[ToolCall('go', 'follow', {'target': 'Alice'})]))
                bot._drain_results()
                self.assertEqual(c._follow_target_name, 'Alice' if speaker == 'Bob' else '')
                self.assertFalse(bot._replying)

    def test_follow_only_accepts_current_visible_speaker_and_yields_to_walk(self):
        bot, client, packets, _ = self._planning_bot()
        follow = ToolCall('follow', 'follow', {'target': 'Alice'})
        request = self._text_result(user_text='follow me to town', reply='', tool_calls=[follow])
        bot._handle_result(request)
        self.assertFalse(client._follow_target_name)
        client.beings[42] = Being(42, 'Alice', x=2)
        client.beings[43] = Being(43, 'Bob', x=3)
        for change in (dict(sender='Bob'), dict(kind='chime'), dict(generation=-1)):
            bot._handle_result(self._text_result(reply='', user_text='follow me',
                                                 tool_calls=[follow], **change))
            self.assertFalse(client._follow_target_name)
        bot._handle_result(request)
        self.assertEqual(client._follow_target_name, 'Alice')
        with patch('tmw_mcp.commands.load_collision', return_value=None), \
                patch('tmw_mcp.maps.load_collision', return_value=None):
            bot._handle_result(self._text_result(
                user_text='walk to (3,1)', reply='',
                tool_calls=[ToolCall('walk', 'walk', {'x': 3, 'y': 1})]))
        self.assertFalse(client._follow_target_name)
        self.assertEqual(client._path_goal, (3, 1))

    def _text_result(self, reply='emote(speech) say Born in 1981.',
                     **kw):
        base = dict(
            key='w:Alice', channel='whisper', sender='Alice',
            user_text='when was I born?', reply=reply,
            message={'role': 'assistant', 'content': reply},
            tools=build_tool_specs(None),
            messages=[{'role': 'user', 'content': 'Alice: born?'}],
        )
        base.update(kw)
        return LlmResult(**base)

    def _open_shop(self, action, text, *, distance=1, **kwargs):
        bot = self._bot()
        bot.client = GameClient()
        client = bot.client
        packets = []
        client.map_conn = SimpleNamespace(send_packet=packets.append)
        client.player.zeny = 120
        npc_id = 110000001
        client.beings[npc_id] = SimpleNamespace(
            block_id=npc_id, species=100, max_hp=0, name='Lena', x=0, y=distance)
        client.inventory[2] = SimpleNamespace(name_id=501, amount=4, equipped=0)
        args = {'shop': 'Lena', **kwargs}
        res = self._text_result(reply='Done!', user_text=text,
                                tool_calls=[ToolCall(id='c', name=action, arguments=args)])
        bot._handle_result(res)
        if bot._shop and distance == 1:
            self.assertEqual(packets, [build_npc_click(npc_id)])
            bot.handle_event('shop_choice', SimpleNamespace(npc_id=npc_id))
        return bot, packets

    def test_browse_quotes_without_transaction(self):
        bot, packets = self._open_shop('browse_shop', 'What does Lena sell?')
        with patch('tmw_npc.shops.item_name', return_value='Potion'):
            bot.handle_event('shop_buy_list', SimpleNamespace(
                items=[SimpleNamespace(price=20, name_id=501)]))
        self.assertIsNone(bot._shop)
        self.assertIn('Potion: 20', bot._recent_events[-1])
        self.assertFalse(any(p[:2] == b'\xc8\x00' for p in packets))

    def test_shop_walk_clicks_only_after_arrival(self):
        with patch('tmw_npc.npc.run_tool', return_value='Walking next to Lena') as walk:
            bot, packets = self._open_shop('browse_shop', 'browse Lena', distance=18)
        self.assertFalse(packets)
        self.assertEqual(walk.call_args.args[1:], ('walk', {'npc_name': 'Lena'}))
        bot.client.player.y = 4
        walk.call_args.kwargs['notify']('[Walk] Arrived at (0,3)')
        self.assertEqual(packets, [build_npc_click(110000001)])

    def test_sell_price_preview_preserves_item_warning(self):
        bot, packets = self._open_shop('browse_shop', 'What would Lena pay?', list='sell')
        with patch('tmw_npc.shops.item_name', return_value='Towel'), \
                patch('tmw_npc.shops.sale_warning', return_value=' [do not sell]'):
            bot.handle_event('shop_sell_list', SimpleNamespace(items=[{'index': 2, 'price': 5}]))
        self.assertIn('Towel: 5 [do not sell]', bot._recent_events[-1])
        self.assertFalse(any(p[:2] == b'\xc9\x00' for p in packets))

    def test_purchase_cannot_exceed_live_balance_or_configured_limit(self):
        for balance, limit in [(10, 500), (500, 10)]:
            bot, packets = self._open_shop('buy', 'buy a Potion', item='Potion', count=1, max_total_gp=100)
            bot.client.player.zeny = balance
            bot._shop.limit = limit
            with patch('tmw_npc.shops.item_name', return_value='Potion'):
                bot.handle_event('shop_buy_list', SimpleNamespace(
                    items=[SimpleNamespace(price=20, name_id=501)]))
            self.assertIn('Not purchased', bot._recent_events[-1])
            self.assertFalse(any(p[:2] == b'\xc8\x00' for p in packets))

    def test_chosen_sale_uses_live_stack_and_waits_for_server_not_player(self):
        for selector in ('DiamondPowder', '501'):
            bot, packets = self._open_shop('sell', 'Maybe Lena would take that powder off your hands?',
                                           shop='110000001', item=selector, count='all', distance=8)
            npc_id = 110000001
            self.assertEqual(packets, [build_npc_click(npc_id)])
            bot.handle_event('shop_choice', SimpleNamespace(npc_id=npc_id))
            bot.client.inventory[2].amount = 7
            with patch('tmw_npc.shops.item_name', return_value='Diamond Powder'):
                event = SimpleNamespace(items=[{'index': 2, 'price': 10}])
                bot.handle_event('shop_sell_list', event)
                bot.handle_event('shop_sell_list', event)
            self.assertEqual(len([p for p in packets if p[:2] == b'\xc9\x00']), 1)
            self.assertEqual(struct.unpack_from('<HH', packets[-1], 4), (2, 7))
            self.assertFalse(bot._recent_events)
            bot.handle_event('shop_sell_result', SimpleNamespace(fail=0))
            self.assertIn('Sold 7 x Diamond Powder from slot 2 for 70 gp at Lena.', bot._sale_record())

    def test_clear_sale_request_can_be_declined_without_a_retry(self):
        bot = self._bot()
        reply = 'I want to keep those for a quest.'
        for text in ('Npc sell 3 Diamond Powders at Potions',
                     'Npc talk to the Potions shop and sell all your powder'):
            bot._handle_result(self._text_result(user_text=text, reply=reply))
            self.assertIsNone(bot._shop)
            self.assertEqual(bot.client.calls[-1], ('whisper', 'Alice', reply))
            self.assertTrue(bot._jobs.empty())

    def test_purchase_uses_fresh_price_and_waits_for_ack(self):
        for price, outcome in [(25, 'Bought'), (26, 'Not purchased'), (61, 'Not purchased')]:
            with self.subTest(price=price):
                bot, packets = self._open_shop('buy', 'Could two potions help you?',
                                               item='Potion', count=2, max_total_gp=50)
                event = SimpleNamespace(items=[SimpleNamespace(price=price, name_id=501)])
                with patch('tmw_npc.shops.item_name', return_value='Potion'):
                    bot.handle_event('shop_buy_list', event)
                    bot.handle_event('shop_buy_list', event)
                orders = [p for p in packets if p[:2] == b'\xc8\x00']
                if price == 25:
                    self.assertEqual(len(orders), 1)
                    self.assertEqual(struct.unpack_from('<HH', orders[0], 4), (2, 501))
                    self.assertFalse(bot._recent_events)
                    bot.handle_event('shop_buy_result', SimpleNamespace(fail=0))
                else:
                    self.assertFalse(orders)
                self.assertTrue(bot._recent_events[-1].startswith(outcome))

    def test_shop_waits_for_a_decision_from_the_same_conversation(self):
        for cancel in (False, True):
            with self.subTest(cancel=cancel):
                bot, sent = self._open_shop('buy', 'Have you got enough potions?',
                                            item='501', count=1, max_total_gp=20)
                bot._queue_text('w:Alice', 'whisper', 'Alice', 'cancel order')
                bot.handle_event('shop_buy_list', SimpleNamespace(
                    items=[SimpleNamespace(price=20, name_id=501)]))
                bot._check_shop_timeout()
                self.assertEqual(bot._shop.phase, 'review')
                self.assertNotIn('shop', bot._cancellable('Bob', 'whisper'))
                if cancel:
                    self._chat_reply(bot, 'cancel_action', {'action': 'shop'})
                    self.assertIsNone(bot._shop)
                else:
                    self._chat_reply(bot, reply="I want one for the road.")
                bot._check_shop_timeout()
                self.assertEqual(sum(p[:2] == b'\xc8\x00' for p in sent), int(not cancel))
                self.assertNotIn('shop', bot._cancellable('Alice', 'whisper'))

    def test_price_review_timeout_skips_trade_without_disconnecting(self):
        bot, sent = self._open_shop('buy', 'Need anything?', item='501', count=1, max_total_gp=20)
        bot._queue_text('w:Alice', 'whisper', 'Alice', 'What about another shop?')
        bot.handle_event('shop_buy_list', SimpleNamespace(
            items=[SimpleNamespace(price=20, name_id=501)]))
        bot._shop.deadline = 0
        with patch.object(bot.client, 'quit_cleanly') as quit_client:
            bot._check_shop_timeout()
            quit_client.assert_not_called()
        self.assertIsNone(bot._shop)
        self.assertFalse(any(p[:2] == b'\xc8\x00' for p in sent))

    def test_sale_rechecks_slot_and_server_result(self):
        for change in ('missing', 'replaced', 'equipped', 'short', 'ambiguous', 'low_price', 'ok'):
            with self.subTest(change=change):
                bot, packets = self._open_shop('sell', 'sell 3 Potions to Lena',
                                               item='Potion', count=3, min_unit_gp=11 if change == 'low_price' else 0)
                inventory = bot.client.inventory
                if change == 'missing':
                    inventory.clear()
                elif change == 'replaced':
                    inventory[2].name_id = 777
                elif change == 'equipped':
                    inventory[2].equipped = 1
                elif change == 'short':
                    inventory[2].amount = 2
                elif change == 'ambiguous':
                    # The same display name can refer to two different item types.
                    inventory[3] = SimpleNamespace(name_id=777, amount=4, equipped=0)
                    bot._shop.slots[3] = inventory[3].name_id
                with patch('tmw_npc.shops.item_name', return_value='Potion'):
                    bot.handle_event('shop_sell_list', SimpleNamespace(
                        items=[{'index': idx, 'price': 10} for idx in (2, 3)]))
                orders = [p for p in packets if p[:2] == b'\xc9\x00']
                if change == 'ok':
                    self.assertEqual(len(orders), 1)
                    self.assertEqual(struct.unpack_from('<HH', orders[0], 4), (2, 3))
                    bot.handle_event('shop_sell_result', SimpleNamespace(fail=1))
                    self.assertIn('Server rejected sell', bot._recent_events[-1])
                else:
                    self.assertFalse(orders)

    @patch('tmw_npc.shops.item_name', return_value='Jeans Shorts')
    def test_sell_multiple_unequipped_copies_in_one_order(self, _):
        for count, wanted in ((28, 28), (14, 14), ('all', 29)):
            with self.subTest(count=count):
                bot, c, sent, npc_id = self._planning_bot()
                self._shorts(c, range(30, 60))
                c.inventory[31].equipped = 1
                args = {'shop': 'Vincent', 'item': 'Jeans Shorts', 'count': count}
                bot._handle_result(self._text_result(
                    reply='', user_text=f'sell {count} Jeans Shorts',
                    tool_calls=[ToolCall('sell', 'sell', args)]))
                bot.handle_event('shop_choice', SimpleNamespace(npc_id=npc_id))
                prices = struct.pack('<HH', 0xc7, 304) + b''.join(
                    struct.pack('<HII', idx, 1, idx) for idx in reversed(range(30, 60)))
                for _ in range(2):
                    bot.handle_event(*c._handle_packet(parse_packet(0xc7, prices)))
                slots = [idx for idx in range(30, 60) if idx != 31][:wanted]
                order = struct.pack('<HH', 0xc9, 4 + 4 * wanted) + b''.join(
                    struct.pack('<HH', idx, 1) for idx in slots)
                self.assertEqual(sent[2:], [order])
                self.assertFalse(bot._recent_events)
                bot.handle_event('shop_sell_result', SimpleNamespace(fail=0))
                self.assertIn(f'Sold {wanted} x Jeans Shorts from {wanted} slots '
                              f'for {sum(slots)} gp at Vincent.', bot._sale_record())

    def test_sell_splits_the_last_stack_and_rechecks_every_offer(self):
        for change in ('ok', 'missing', 'replaced', 'equipped', 'cheap', 'duplicate', 'short'):
            with self.subTest(change=change):
                bot, sent = self._open_shop('sell', 'sell 6', distance=8, item='501',
                                            count=6, min_unit_gp=10)
                c = bot.client
                c.inventory[4] = SimpleNamespace(name_id=501, amount=4, equipped=0)
                bot.handle_event('shop_choice', SimpleNamespace(npc_id=110000001))
                rows = [{'index': 4, 'price': 9 if change == 'cheap' else 10},
                        {'index': 2, 'price': 11}]
                if change == 'missing':
                    rows.pop(0)
                if change == 'duplicate':
                    rows.append(rows[1])
                if change == 'replaced':
                    c.inventory[4].name_id = 777
                if change == 'equipped':
                    c.inventory[4].equipped = 1
                if change == 'short':
                    c.inventory[4].amount = 1
                bot.handle_event('shop_sell_list', SimpleNamespace(items=rows))
                orders = [p for p in sent if p[:2] == b'\xc9\x00']
                expected = [struct.pack('<6H', 0xc9, 12, 2, 4, 4, 2)] if change == 'ok' else []
                self.assertEqual(orders, expected)

    def test_sell_one_of_several_knives_by_inventory_slot(self):
        bot, client, packets, npc_id = self._planning_bot()
        gear = struct.pack('<HH', 0xa4, 64) + b''.join(
            struct.pack('<HHB15x', index, 1201, 4) for index in (6, 7, 11))
        bot.handle_event(*client._handle_packet(parse_packet(0xa4, gear)))
        args = {'shop': 'Vincent', 'index': 6, 'count': 1}
        bot._handle_result(self._text_result(
            reply='', user_text='sell the knife in slot 6',
            tool_calls=[ToolCall('sell', 'sell', args)]))
        bot.handle_event('shop_choice', SimpleNamespace(npc_id=npc_id))
        prices = struct.pack('<HH', 0xc7, 34) + b''.join(
            struct.pack('<HII', index, 10, 10) for index in (11, 6, 7))
        for _ in range(2):
            bot.handle_event(*client._handle_packet(parse_packet(0xc7, prices)))
        self.assertEqual(packets, [build_npc_click(npc_id), struct.pack('<HIB', 0xc5, npc_id, 1),
                                   struct.pack('<HHHH', 0xc9, 8, 6, 1)])
        self.assertFalse(bot._recent_events)
        bot.handle_event('shop_sell_result', SimpleNamespace(fail=0))
        self.assertIn('Sold 1 x ', bot._sale_record())
        self.assertIn('from slot 6', bot._sale_record())

    def test_numeric_item_does_not_silently_select_a_slot(self):
        bot, packets = self._open_shop('sell', 'sell one', distance=8, item='6', count=1)
        bot.client.inventory[6] = SimpleNamespace(name_id=1201, equipped=0, amount=1)
        bot.handle_event('shop_choice', SimpleNamespace(npc_id=110000001))
        with patch('tmw_npc.shops.item_name', return_value='Knife'):
            bot.handle_event('shop_sell_list', SimpleNamespace(items=[{'index': 6, 'price': 25}]))
        self.assertFalse(any(p[:2] == b'\xc9\x00' for p in packets))
        self.assertIn('Slot 6 holds Knife (item ID 1201). No sale sent.', bot._recent_events[-1])

    def test_indexed_sale_never_falls_back_to_another_slot(self):
        for index in (2, True, 2.0, '2', None, 99):
            with self.subTest(index=index):
                bot, packets = self._open_shop('sell', 'sell one', distance=8,
                                               index=index, count=1)
                bot.client.inventory[3] = bot.client.inventory[2]
                bot.client.inventory[2] = SimpleNamespace(name_id=777, amount=1, equipped=0)
                bot.handle_event('shop_choice', SimpleNamespace(npc_id=110000001))
                bot.handle_event('shop_sell_list', SimpleNamespace(
                    items=[{'index': idx, 'price': 10} for idx in (2, 3)]))
                self.assertFalse(any(p[:2] == b'\xc9\x00' for p in packets))
        bot, packets = self._open_shop('sell', 'sell one', index=2, item='777', count=1)
        bot.handle_event('shop_sell_list', SimpleNamespace(items=[{'index': 2, 'price': 10}]))
        self.assertFalse(any(p[:2] == b'\xc9\x00' for p in packets))

    def test_purchase_timeout_never_retries(self):
        bot, packets = self._open_shop('buy', 'buy a Potion', item='Potion', count=1, max_total_gp=100)
        with patch('tmw_npc.shops.item_name', return_value='Potion'):
            bot.handle_event('shop_buy_list', SimpleNamespace(
                items=[SimpleNamespace(price=30, name_id=501)]))
        bot._shop.deadline = 0
        with patch.object(bot.client, 'quit_cleanly'):
            bot._check_shop_timeout()
        self.assertTrue(bot._relogin)
        self.assertIn('Unconfirmed buy', bot._recent_events[-1])
        self.assertEqual(len([p for p in packets if p[:2] == b'\xc8\x00']), 1)

    def test_purchase_requires_a_valid_model_budget_and_quantity(self):
        for invalid in ({}, {'max_total_gp': True}, {'max_total_gp': -1},
                        {'max_total_gp': '20'}, {'max_total_gp': 10, 'count': True},
                        {'max_total_gp': 5, 'index': 6}, {'max_total_gp': 10, 'item': ''}):
            args = {'item': 'Potion', 'count': 1, **invalid}
            bot, packets = self._open_shop('buy', 'buy a Potion', **args)
            self.assertIsNone(bot._shop)
            self.assertFalse(any(p[:2] == b'\x90\x00' for p in packets))
        bot, _ = self._open_shop('buy', 'Lena has some potions.', item='Potion',
                                 count=1, max_total_gp=9999)
        self.assertEqual(bot._shop.limit, bot.cfg['shop_max_purchase_gp'])

    def _planning_bot(self):
        bot = self._bot()
        bot.agent = TaskLoop(None, 30)
        bot.agent.due = 0
        client = bot.client = GameClient()
        client.player.map_name = 'town'
        packets = []
        client.map_conn = SimpleNamespace(send_packet=packets.append)
        npc_id = 110000001
        client.beings[npc_id] = SimpleNamespace(
            block_id=npc_id, name='Vincent', species=100, max_hp=0, x=4, y=0)
        return bot, client, packets, npc_id

    def _decide(self, bot, verb, **args):
        bot._tick_agent()
        job = bot._slow_jobs.get_nowait()
        res = self._text_result(key=job.key, kind='agent', reply='not public speech',
                                user_text=job.user_text, tools=job.tools,
                                generation=job.generation,
                                tool_calls=[ToolCall('one', verb, args)])
        bot._results.put(res)
        bot._drain_results()
        return job

    def test_autonomous_turns_wait_for_real_outcomes_and_reuse_prefix(self):
        bot, c, packets, npc_id = self._planning_bot()
        first = self._decide(bot, 'focus', name='Vincent', why='Learn about town.')
        with patch('tmw_npc.npc.run_tool', return_value='Walking next to Vincent') as walk:
            second = self._decide(bot, 'approach')
        self.assertEqual(second.messages[:len(first.messages)], first.messages)
        self.assertEqual(second.tools, first.tools)
        self.assertEqual(bot.agent.waiting, 'arrival')
        bot._tick_agent()
        self.assertTrue(bot._slow_jobs.empty())
        c.player.x = 3
        walk.call_args.kwargs['notify']('[Walk] Arrived at (3,0)')
        third = self._decide(bot, 'listen')
        self.assertEqual(third.messages[:len(second.messages)], second.messages)
        self.assertEqual(packets, [build_npc_click(npc_id)])
        bot.handle_event(*c._handle_packet(NpcMessage(npc_id=npc_id, message='I need five legs.')))
        bot.handle_event(*c._handle_packet(NpcClose(npc_id=npc_id)))
        bot._dispatch_dialog()
        fourth = self._decide(bot, 'finish', reason='He needs five legs.')
        self.assertIn('Vincent said: I need five legs.', str(fourth.messages))
        self.assertEqual(packets, [build_npc_click(npc_id), build_npc_close(npc_id)])
        self.assertIsNone(bot.agent.goal)
        bot.agent.due = 0
        bot._tick_agent()
        self.assertTrue(bot._slow_jobs.empty())

    def test_planner_can_listen_from_best_available_position(self):
        bot, client, packets, npc_id = self._planning_bot()
        self._decide(bot, 'focus', name='Vincent', why='Ask about town.')
        client.beings[npc_id].x = client.beings[npc_id].y = 15
        cmap = CollisionMap('town', 16, 16, [[x == y == 0 for x in range(16)]
                                             for y in range(16)])
        with patch('tmw_npc.tools.load_collision', return_value=cmap):
            self._decide(bot, 'approach')
        self.assertFalse(bot.agent.waiting)
        self.assertEqual(bot.agent.goal.failures, 0)
        self.assertFalse(packets)
        self._decide(bot, 'listen')
        self.assertEqual(packets, [build_npc_click(npc_id)])
        self.assertEqual(bot.agent.waiting, 'dialog')

    def test_planner_browses_and_remembers_shop_without_trading(self):
        bot, c, packets, npc_id = self._planning_bot()
        job = self._decide(bot, 'browse_shop', shop='Vincent', list='buy')
        self.assertIn('shared, persistent tile-based RPG', job.messages[0]['content'])
        self.assertEqual(bot.agent.waiting, 'shop')
        bot.handle_event('shop_choice', SimpleNamespace(npc_id=npc_id))
        bot.handle_event('shop_buy_list', SimpleNamespace(items=[SimpleNamespace(price=23, name_id=819)]))
        self.assertEqual(bot.agent.waiting, '')
        self.assertIn('23', bot.agent.goal.observations[-1])
        self.assertFalse(any(p[:2] in (b'\xc8\x00', b'\xc9\x00', b'\x8c\x00') for p in packets))
        with patch('tmw_npc.npc.load_collision', return_value=SimpleNamespace(title='Indoor Market')):
            self.assertIn('Map data: Indoor Market (town)', bot._place_context())
            self.assertIn('Vincent opened a shop', bot._place_context())
            c.player.map_name = 'elsewhere'
            self.assertNotIn('Vincent', bot._place_context())

    def test_cave_warp_is_neither_an_idle_goal_nor_a_dialog_target(self):
        bot, c, packets, npc_id = self._planning_bot()
        warp_id = 110001675
        npc = c.beings.pop(npc_id)
        for name in ('', 'Cave Door', f'w\x06{warp_id}'):
            warp = SimpleNamespace(block_id=warp_id, species=45, name=name,
                                   x=1, y=0, max_hp=0)
            c.beings[warp_id] = warp
            bot.agent.due = 0
            bot._tick_agent()
            self.assertIsNone(bot.agent.goal)
            self.assertTrue(bot._slow_jobs.empty())
            self.assertIn('warp', bot._start_dialog({'npc_id': warp_id}, self._text_result()))
            if name:
                self.assertNotIn(name, bot._prompt_context('Alice'))
                self.assertIn('no visible', run_tool(c, 'walk', {'name': name},
                              channel='public', sender='Alice', cfg=bot.cfg))
            self.assertFalse(packets)
        c.beings[npc_id] = npc
        self.assertEqual(bot._agent_npcs(), [npc])
        warp.species = 100
        self.assertIn(warp, bot._agent_npcs())

    def test_item_notes_respect_private_goal(self):
        bot, c, packets, npc_id = self._planning_bot()
        bot.agent.begin('Find powder', 'town', 'Alice', 'whisper')
        bot.agent.observe('Vincent said: Bring Diamond Powder.')
        with patch('tmw_npc.npc.describe_item', return_value='Client description: white powder.'):
            for sender, channel in [('Alice', 'public'), ('Bob', 'whisper')]:
                self.assertNotIn('Bring Diamond', bot._item_lore({'item': 'Diamond Powder'}, sender, channel))
            self.assertIn('Bring Diamond', bot._item_lore({'item': 'Diamond Powder'}, 'Alice', 'whisper'))

    def test_player_message_cannot_interrupt_a_planner_shop_lookup(self):
        bot, c, packets, npc_id = self._planning_bot()
        self._decide(bot, 'browse_shop', shop='Vincent', list='sell')
        with patch.object(c, 'quit_cleanly') as quit_client:
            bot._queue_text('p:Alice', 'public', 'Alice', 'cancel shop')
            self._chat_reply(bot, reply="I'm just checking prices.")
            quit_client.assert_not_called()
        self.assertIsNotNone(bot._shop)
        self.assertEqual(bot.agent.waiting, 'shop')
        self.assertFalse(any(p[:2] == b'\xc9\x00' for p in packets))

    def test_only_a_chosen_new_walk_replaces_an_exploration_path(self):
        bot, client, _, _ = self._planning_bot()
        with patch('tmw_mcp.commands.load_collision', return_value=None):
            self._decide(bot, 'walk', x=5, y=1)
            goal = bot.agent.goal
            self.assertEqual(bot.agent.waiting, 'arrival')
            bot._queue_text('w:Alice', 'whisper', 'Alice', 'Come over here!')
            self._chat_reply(bot, reply="I'll catch up later.")
            self.assertEqual(client._path_goal, (5, 1))
            self.assertEqual(bot.agent.waiting, 'arrival')
            bot._queue_text('w:Alice', 'whisper', 'Alice', 'I found a shortcut.')
            self._chat_reply(bot, 'walk', {'x': 3, 'y': 2})
        bot.agent.deadline = 0
        bot._tick_agent()
        self.assertIs(bot.agent.goal, goal)
        self.assertFalse(bot.agent.waiting)
        self.assertEqual(client._path_goal, (3, 2))
        self.assertIs(client._path_callback, bot._walk_turn.path_callback)

    def test_chat_cannot_redirect_exploration_or_write_task_notes(self):
        bot, client, sent, _ = self._planning_bot()
        bot.agent.begin('Find the library', 'town', 'Alice', 'whisper')
        goal = bot.agent.goal
        client._path_goal = (5, 1)
        bot.agent.waiting = 'arrival'
        for text in ('pause exploration', 'cancel task', 'task: walk to the shop',
                     'find out what Vincent wants', 'stop exploring', 'resume exploration',
                     'task status', 'what is your goal and why?'):
            bot._queue_text('w:Alice', 'whisper', 'Alice', text)
            job = self._chat_reply(bot, reply="I'm busy.")
            self.assertEqual(job.user_text, text)
            self.assertIs(bot.agent.goal, goal)
            self.assertFalse(bot.agent.paused or goal.updates)
            self.assertEqual(bot.agent.waiting, 'arrival')
            self.assertEqual(client._path_goal, (5, 1))
            self.assertFalse(sent)

    def test_exploration_choices_are_scoped_to_the_conversation(self):
        bot, _, _, _ = self._planning_bot()
        bot._queue_text('w:Alice', 'whisper', 'Alice', 'Any clues about the tower?')
        self._chat_reply(bot, 'exploration', {'action': 'start', 'goal': 'Look for the tower'})
        self.assertIn('Look for the tower', bot._prompt_context('Alice', 'whisper'))
        for speaker, channel in [('Bob', 'whisper'), ('Alice', 'public')]:
            context = bot._prompt_context(speaker, channel)
            self.assertNotIn('tower', context)
            self.assertIn('private investigation', context)
            other = self._text_result(sender=speaker, channel=channel)
            for args in ({'action': 'pause'}, {'action': 'cancel'}, {'action': 'resume'},
                         {'action': 'update', 'goal': 'Sell everything'}):
                result = bot._exploration_decision(args, other)
                self.assertTrue(result.startswith('Error'))
        for action in ('update', 'pause', 'resume', 'cancel'):
            bot._queue_text('w:Alice', 'whisper', 'Alice', 'How about a change of plans?')
            args = {'action': action}
            if action == 'update':
                args['goal'] = 'Check the gate first'
            self._chat_reply(bot, 'exploration', args)
            self.assertEqual(bot.agent.paused, action == 'pause')
            if action == 'cancel':
                self.assertIsNone(bot.agent.goal)
            else:
                self.assertEqual(bot.agent.goal.updates, ['Check the gate first'])

    def test_model_pause_cancels_stale_agent_menu_without_selecting_option(self):
        bot, c, packets, npc_id = self._planning_bot()
        c.player.x = 3
        self._decide(bot, 'focus', name='Vincent', why='Ask for news.')
        self._decide(bot, 'listen')
        bot.handle_event(*c._handle_packet(NpcChoice(npc_id=npc_id, choices=['Pay 100 gp'])))
        bot._dispatch_dialog()
        job = bot._jobs.get_nowait()
        bot._queue_text('p:Alice', 'public', 'Alice', 'wait')
        self.assertEqual(bot.agent.waiting, 'dialog')
        self._chat_reply(bot, 'exploration', {'action': 'pause'})
        self._dialog_reply(bot, job, ToolCall('one', 'npc_choose', {'choice': 1}))
        self.assertEqual(packets, [build_npc_click(npc_id), build_npc_menu_choice(npc_id, 255)])
        self.assertFalse(bot.agent.waiting)
        self.assertTrue(bot._jobs.empty())

    def test_idle_agent_adopts_collects_and_turns_in_quest(self):
        bot, c, packets, npc_id = self._planning_bot()
        c.player.x = 3
        def server(packet):
            bot.handle_event(*c._handle_packet(packet))

        self._decide(bot, 'focus', name='Vincent', why='Look for work.')
        self._decide(bot, 'listen')
        server(NpcMessage(npc_id=npc_id, message='Bring me five insect legs.'))
        server(NpcChoice(npc_id=npc_id, choices=['Yes.', 'Not now.']))
        bot._dispatch_dialog()
        self._dialog_reply(bot, bot._jobs.get_nowait(),
                           ToolCall('accept', 'npc_choose', {'choice': 1}))
        self.assertEqual(packets[-1], build_npc_menu_choice(npc_id, 1))
        server(NpcClose(npc_id=npc_id))
        bot._dispatch_dialog()
        self._decide(bot, 'adopt_quest', objective='Deliver five insect legs to Vincent',
                     evidence='Bring me five insect legs.', success='Vincent thanks me for them.')
        self.assertIn('Deliver five', bot.agent.goal.objective)
        server(InventoryAdd(index=3, amount=4, name_id=518))
        self._decide(bot, 'inspect_inventory')
        c.floor_items[7] = SimpleNamespace(block_id=7, name_id=518, amount=1, x=3, y=0)
        self._decide(bot, 'pickup', item_id=7)
        self.assertEqual(bot.agent.waiting, 'pickup')
        server(InventoryAdd(index=4, amount=1, name_id=501))
        self.assertEqual(bot.agent.waiting, 'pickup')
        server(InventoryAdd(index=3, amount=1, name_id=518))
        self.assertEqual(c.inventory[3].amount, 5)
        self.assertFalse(bot.agent.waiting)
        self._decide(bot, 'listen')
        self.assertEqual(packets.count(build_npc_click(npc_id)), 2)
        server(InventoryRemove(index=3, amount=5))
        server(NpcMessage(npc_id=npc_id, message='Thanks for the five insect legs!'))
        server(NpcClose(npc_id=npc_id))
        bot._dispatch_dialog()
        self._decide(bot, 'finish', reason='Thanks for the five insect legs!')
        self.assertIsNone(bot.agent.goal)
        self.assertNotIn(3, c.inventory)
        self.assertIn('Evidence: Vincent said: Thanks', bot._recent_events[-1])

    def test_quest_survives_map_change_without_replaying_walk(self):
        bot, client, _, _ = self._planning_bot()
        self._decide(bot, 'focus', name='Vincent', why='Look for work.')
        bot.agent.goal.objective = 'Fetch five insect legs'
        bot.agent.waiting = 'arrival'
        bot.cfg.update(wander_min_interval=60, wander_max_interval=60)
        client.player.map_name = 'woods'
        bot.handle_event('map_change', None)
        self.assertFalse(bot.agent.waiting)
        self.assertEqual(bot.agent.goal.map_name, 'woods')
        self.assertEqual(bot.agent.goal.objective, 'Fetch five insect legs')

    def test_superseded_decision_does_not_act_and_player_task_resumes(self):
        bot, c, packets, npc_id = self._planning_bot()
        bot._tick_agent()
        stale = bot._slow_jobs.get_nowait()
        bot._queue_text('p:Alice', 'public', 'Alice', 'task: find out what Vincent wants')
        self.assertFalse(bot.agent.goal.sender)
        self._chat_reply(bot, 'exploration', {'action': 'start', 'goal': 'Find out what Vincent needs.'})
        self.assertEqual(bot.agent.goal.text, 'Find out what Vincent needs.')
        bot._results.put(self._text_result(kind='agent', key=stale.key, generation=stale.generation,
                         tool_calls=[ToolCall('x', 'listen', {})]))
        bot._drain_results()
        self.assertFalse(packets)
        self.assertEqual(bot.agent.goal.sender, 'Alice')
        self.assertIsNotNone(bot.agent.parked)
        bot.pending.clear()
        self._decide(bot, 'buy', item='Potion', count=2)
        self.assertFalse(packets)
        self.assertEqual(bot.agent.goal.failures, 1)
        with patch.object(bot, '_send_reply', return_value=True):
            self._decide(bot, 'finish', reason='Nothing more to inspect.')
        self.assertEqual(bot.agent.goal.sender, '')

    def test_wait_wakes_on_new_npc_and_failed_steps_stop_the_loop(self):
        bot, client, _, npc_id = self._planning_bot()
        self._decide(bot, 'wait', seconds=60)
        bot._tick_agent()
        self.assertTrue(bot._slow_jobs.empty())
        del client.beings[npc_id]
        bot._tick_agent()
        self.assertFalse(bot.agent.waiting)
        for _ in range(2):
            self._decide(bot, 'focus', name='Missing NPC', why='Ask for news.')
        bot._tick_agent()
        self.assertIsNone(bot.agent.goal)
        self.assertTrue(bot._slow_jobs.empty())

    def test_restart_restores_evidence_not_pending_actions_and_compacts(self):
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, 'goal.json')
            a = TaskLoop(path, 30)
            a.begin('Ask Vincent', 'town', 'Alice', 'whisper')
            a.goal.attempted.append('Vincent')
            a.waiting = 'dialog'
            for i in range(34):
                a.observe(f'page {i}')
            restored = TaskLoop(path, 30)
            self.assertEqual(restored.goal.attempted, ['Vincent'])
            self.assertFalse(restored.job or restored.waiting)
            self.assertIn('page 33', str(restored.decision('town')))
            msgs = a.decision('town')
            self.assertEqual(len(msgs), 3)
            self.assertNotIn('page 0', str(msgs))

    def _begin_walk(self, bot, npc_id=None):
        bot.system_prompt = 'You are Npc.'
        bot.client = GameClient()
        bot.client.map_conn = SimpleNamespace(send_packet=lambda packet: None)
        bot.client.player.map_name = 'test'
        calls = [ToolCall(id='walk', name='walk', arguments={'x': 1, 'y': 0})]
        if npc_id is not None:
            bot.client.beings[npc_id] = SimpleNamespace(
                block_id=npc_id, species=154, max_hp=0, name='Sorfina', x=2, y=0)
            calls.append(ToolCall(id='npc', name='npc', arguments={'npc_id': npc_id}))
        res = self._text_result(
            reply='', user_text='Walk over and talk to Sorfina', tools=bot.tools,
            tool_calls=calls)
        with patch('tmw_mcp.commands.load_collision', return_value=None), \
                patch('tmw_mcp.maps.load_collision', return_value=None):
            bot._handle_result(res)
        bot._dispatch_walk_result()
        self.assertTrue(bot._jobs.empty())

    def test_walk_arrival_notifies_model_once_and_allows_npc_dialog(self):
        bot = self._bot()
        self._begin_walk(bot)
        npc_id = 110000001
        client = bot.client
        client.beings[npc_id] = SimpleNamespace(
            block_id=npc_id, species=154, max_hp=0, name='Sorfina', x=2, y=0)
        client.player.x = 1
        client._walk_response_received = True
        client._walk_arrival = 0
        client._advance_path()
        bot._dispatch_walk_result()
        job = bot._jobs.get_nowait()
        self.assertEqual(job.kind, 'walk_result')
        self.assertEqual(job.messages[-1]['role'], 'user')
        self.assertIn('You arrived at (1,0).', job.messages[-1]['content'])
        self.assertIn('Walk over and talk to Sorfina', job.messages[-1]['content'])
        self.assertIn('Do not repeat the walk', job.messages[0]['content'])
        self.assertIn('call `npc`', job.messages[0]['content'])
        self.assertNotIn('Sorfina', job.messages[0]['content'])
        self.assertEqual([t['function']['name'] for t in job.tools], ['npc'])
        bot._dispatch_walk_result()
        self.assertTrue(bot._jobs.empty())
        bot._handle_result(self._text_result(
            kind=job.kind, walk_id=job.walk_id, tools=job.tools,
            user_text=job.user_text, reply='', tool_calls=[
                ToolCall(id='npc', name='npc', arguments={'npc_id': npc_id})]))
        self.assertEqual(bot._dialog.npc_id, npc_id)

    def test_walk_failure_notifies_model_without_action_tools(self):
        bot = self._bot()
        self._begin_walk(bot)
        bot.client._walk_sent_at = 0
        bot.client._advance_path()
        bot._dispatch_walk_result()
        job = bot._jobs.get_nowait()
        self.assertIn('You could not reach (1,0).', job.messages[-1]['content'])
        self.assertIsNone(job.tools)

    def _begin_route(self, allow=None, extra_calls=()):
        if not EXIT_TOOLS <= {s['name'] for s in TOOL_SPECS}:
            self.skipTest('requires tmw-mcp with exit tools')
        bot = self._bot(max_tool_calls=3)
        bot.system_prompt = bot.persona_prompt
        bot.cfg['tool_allow'] = allow
        bot.tools = build_tool_specs(allow)
        bot._generation = 5
        client = bot.client = GameClient()
        client.map_conn = SimpleNamespace(send_packet=lambda packet: None)
        client.player.map_name = 'cove'
        # Two disconnected floors on one map, each with its own exit.
        cmap = CollisionMap('cove', 7, 1, [[True] * 3 + [False] + [True] * 3],
                            [(2, 0, 1, 1), (6, 0, 1, 1)])
        cmap.warp_destinations = [
            SimpleNamespace(name='To Second Floor', map_id='cove', arrival=(4, 0)),
            SimpleNamespace(name='To First Floor', map_id='town', arrival=(0, 0)),
        ]
        for module in ('tmw_mcp.maps', 'tmw_mcp.commands', 'tmw_npc.npc'):
            mock = patch(module + '.load_collision', return_value=cmap)
            mock.start()
            self.addCleanup(mock.stop)
        bot._handle_result(self._text_result(
            user_text='Walk down two floors and go to (1, 0)', reply='',
            tools=bot.tools, generation=bot._generation,
            tool_calls=[ToolCall('go', 'go_to_exit', {'x': 2, 'y': 0}), *extra_calls]))
        self.assertEqual(client._path_goal, (2, 0))
        return bot

    def _land(self, bot, map_name='cove', x=4, packets=()):
        client = bot.client
        bot.handle_event(*client._handle_packet(ChangeMap(map_name, x, 0)))
        bot._dispatch_walk_result()
        self.assertTrue(bot._jobs.empty())
        for packet in packets:
            bot.handle_event(*client._handle_packet(packet))
        with patch('tmw_npc.npc.time.monotonic', return_value=bot._walk_turn.deadline):
            bot._dispatch_walk_result()

    def _route_reply(self, bot, job, *calls, **kwargs):
        bot._handle_result(self._text_result(
            kind=job.kind, walk_id=job.walk_id, user_text=job.user_text,
            tools=job.tools, generation=job.generation, reply='',
            tool_calls=list(calls), **kwargs))

    @unittest.skipUnless(EXIT_TOOLS <= {s['name'] for s in TOOL_SPECS},
                         'requires tmw-mcp with exit tools')
    def test_walk_can_inspect_exits_before_moving(self):
        bot = self._bot()
        with patch('tmw_mcp.commands.load_collision', return_value=CollisionMap(
                'cove', 52, 51, [[True] * 52 for _ in range(51)], [(51, 50, 1, 1)])):
            bot._handle_result(self._text_result(
                reply='', user_text='Walk to the first floor',
                tool_calls=[ToolCall('exits', 'reachable_exits', {})]))
        job = bot._jobs.get_nowait()
        self.assertEqual(job.rounds, 1)
        self.assertIn('(51, 50)', job.messages[-2]['content'])

    def test_route_waits_between_steps_until_model_cancels_the_path(self):
        bot = self._begin_route(extra_calls=[
            ToolCall('again', 'walk', {'x': 1, 'y': 0}),
            ToolCall('exits', 'reachable_exits', {}),
        ])
        self.assertTrue(bot._jobs.empty())
        bot._queue_text('w:Alice', 'whisper', 'Alice', 'stop')
        self.assertEqual(bot.client._path_goal, (2, 0))
        self._chat_reply(bot, 'cancel_action', {'action': 'walk'})
        self.assertIsNone(bot._walk_turn)
        self.assertIsNone(bot.client._path_goal)

    def test_route_waits_for_server_then_uses_exits_at_each_landing(self):
        bot = self._begin_route()
        client = bot.client
        client._walk_response_received = True
        client._walk_arrival = 0
        client._advance_path()
        bot._dispatch_walk_result()
        self.assertTrue(bot._jobs.empty())
        self._land(bot)
        first = bot._jobs.get_nowait()
        self.assertEqual(first.generation, 5)
        view = first.messages[-1]['content']
        self.assertIn('Walk down two floors', view)
        self.assertIn('To Second Floor (2, 0) led to cove at (4, 0)', view)
        self.assertIn('(6, 0): 2 steps', view)
        self.assertNotIn('(2, 0): 2 steps', view)
        self.assertEqual({t['function']['name'] for t in first.tools},
                         {'go_to_exit', 'walk', 'npc'})
        self._route_reply(bot, first, ToolCall('exit', 'go_to_exit', {'x': 6, 'y': 0}))
        self.assertEqual(client._path_goal, (6, 0))
        self._land(bot, 'town', 0)
        second = bot._jobs.get_nowait()
        self.assertIn('To Second Floor', second.messages[-1]['content'])
        self.assertIn('To First Floor', second.messages[-1]['content'])
        self.assertIn('town at (0, 0)', second.messages[-1]['content'])
        self.assertEqual(second.user_text, first.user_text)
        self._route_reply(bot, second, ToolCall('walk', 'walk', {'x': 1, 'y': 0}))
        self.assertEqual(client._path_goal, (1, 0))
        client._walk_response_received = True
        client._walk_arrival = 0
        client._advance_path()
        bot._dispatch_walk_result()
        final = bot._jobs.get_nowait()
        self.assertEqual([t['function']['name'] for t in final.tools], ['npc'])

    def test_route_ends_on_unconfirmed_warp_or_repeated_landing(self):
        bot = self._begin_route()
        bot.client._walk_response_received = True
        bot.client._walk_arrival = 0
        bot.client._advance_path()
        bot._dispatch_walk_result()
        with patch('tmw_npc.npc.time.monotonic', return_value=bot._walk_turn.deadline):
            bot._dispatch_walk_result()
        job = bot._jobs.get_nowait()
        self.assertIsNone(job.tools)
        self.assertIn('No warp confirmed', job.messages[-1]['content'])
        bot = self._begin_route()
        self._land(bot)
        self._route_reply(bot, bot._jobs.get_nowait(), ToolCall('go', 'go_to_exit', {'x': 6, 'y': 0}))
        self._land(bot)
        self.assertTrue(bot._jobs.empty())
        self.assertIsNone(bot._walk_turn)
        self.assertIsNone(bot.client._path_goal)

    def test_route_rejects_stale_unoffered_or_batched_steps(self):
        step = ToolCall('exit', 'go_to_exit', {'x': 6, 'y': 0})
        for case in ('stale', 'disabled', 'multiple', 'timeout'):
            with self.subTest(case=case):
                bot = self._begin_route(['go_to_exit'] if case == 'disabled' else None)
                self._land(bot)
                job = bot._jobs.get_nowait()
                if case == 'disabled':
                    self.assertIsNone(job.tools)
                if case == 'stale':
                    bot._queue_text('w:Alice', 'whisper', 'Alice', 'stop')
                    self._chat_reply(bot, 'cancel_action', {'action': 'walk'})
                with patch.object(bot.client, 'whisper') as whisper:
                    if case == 'timeout':
                        self._route_reply(bot, job, error='timeout')
                        self.assertIn('cove at (4, 0)', whisper.call_args.args[1])
                    else:
                        self._route_reply(bot, job, *([step, step] if case == 'multiple' else [step]))
                self.assertIsNone(bot._walk_turn)
                self.assertIsNone(bot.client._path_goal)

    def test_route_stops_at_warp_limit(self):
        bot = self._begin_route()
        with patch('tmw_npc.npc.MAX_ROUTE_WARPS', 1), patch.object(bot.client, 'whisper') as whisper:
            self._land(bot)
        self.assertTrue(bot._jobs.empty())
        self.assertIsNone(bot._walk_turn)
        self.assertIn('cove at (4, 0)', whisper.call_args.args[1])

    def test_route_resolves_new_npcs_before_deciding_where_to_go(self):
        bot = self._begin_route()
        npc_id = 110000001
        bot._walk_turn.request.user_text = 'Go downstairs and talk to Doug'
        with patch.object(bot.client, 'request_name') as request:
            self._land(bot, packets=[BeingSpawn(npc_id, species=100, x=5),
                                     BeingNameResponse(npc_id, 'Doug')])
        request.assert_called_once_with(npc_id)
        job = bot._jobs.get_nowait()
        self.assertIn('Doug (#110000001) at (5, 0)', job.messages[-1]['content'])
        self._route_reply(bot, job, ToolCall('talk', 'npc', {'npc_id': npc_id}))
        self.assertEqual(bot._dialog.npc_id, npc_id)
        self.assertIsNone(bot._walk_turn)

    def test_batched_npc_click_waits_for_arrival_without_retry(self):
        bot = self._bot()
        npc_id = 110000001
        self._begin_walk(bot, npc_id)
        self.assertIsNone(bot._dialog)
        client = bot.client
        packets = []
        client.map_conn.send_packet = packets.append
        client.player.x = 1
        client._walk_response_received = True
        client._walk_arrival = 0
        client._advance_path()
        bot._dispatch_walk_result()
        bot._dispatch_walk_result()
        self.assertEqual(packets, [build_npc_click(npc_id)])
        self.assertEqual(bot._dialog.npc_id, npc_id)
        self.assertTrue(bot._jobs.empty())

    def test_failed_walk_does_not_send_deferred_click(self):
        bot = self._bot()
        self._begin_walk(bot, 110000001)
        packets = []
        bot.client.map_conn.send_packet = packets.append
        bot.client._walk_sent_at = 0
        bot.client._advance_path()
        bot._dispatch_walk_result()
        job = bot._jobs.get_nowait()
        self.assertIn('queued NPC interaction did not run', job.messages[-1]['content'])
        self.assertIsNone(job.tools)
        self.assertEqual(packets, [])
        self.assertIsNone(bot._dialog)

    def test_server_dialog_takes_over_requested_walk(self):
        bot = self._bot()
        self._begin_walk(bot)
        client = bot.client
        packets = []
        client.map_conn.send_packet = packets.append
        npc_id = 110000001
        # Some dialog text does not carry an NPC ID; the Next packet does.
        bot.handle_event(*client._handle_packet(NpcMessage(
            message='You should get dressed now.')))
        bot.handle_event(*client._handle_packet(NpcNext(npc_id=npc_id)))
        self.assertIsNone(bot._walk_turn)
        self.assertIsNone(client._path_goal)
        self.assertTrue(client.npc_dialog_open)
        bot._dispatch_dialog()
        self.assertTrue(bot._jobs.empty())
        bot.handle_event(*client._handle_packet(NpcClose(npc_id=npc_id)))
        bot._dispatch_dialog()
        bot._dispatch_walk_result()
        self.assertEqual(packets, [build_npc_next(npc_id), build_npc_close(npc_id)])
        self.assertTrue(bot._jobs.empty())
        self.assertIsNone(bot._dialog)
        self.assertIn('You should get dressed now.', bot._prompt_context('Alice'))

    def test_server_dialog_does_not_run_without_requested_walk(self):
        bot = self._bot()
        bot.client = GameClient()
        bot.handle_event(*bot.client._handle_packet(NpcNext(npc_id=110000001)))
        bot._dispatch_dialog()
        self.assertIsNone(bot._dialog)
        self.assertTrue(bot._jobs.empty())

    def test_replaced_walk_invalidates_queued_continuation(self):
        bot = self._bot()
        self._begin_walk(bot)
        bot.client._cancel_path()
        bot._dispatch_walk_result()
        old = bot._jobs.get_nowait()
        self.assertIn('interrupted', old.messages[-1]['content'])
        self._begin_walk(bot)
        bot._handle_result(self._text_result(
            kind=old.kind, walk_id=old.walk_id, reply='Stale reply'))
        self.assertFalse(bot._walk_turn.dispatched)

    def _click_guide(self):
        bot = self._bot()
        client = bot.client = GameClient()
        packets = []
        client.map_conn = SimpleNamespace(send_packet=packets.append)
        npc_id = 110000001
        client.beings[npc_id] = SimpleNamespace(
            block_id=npc_id, name='Guide', species=100, max_hp=0, x=1, y=0)
        bot._handle_result(self._text_result(
            reply='', user_text='Ask about the cave', tools=bot.tools,
            tool_calls=[ToolCall(id='open', name='npc',
                                 arguments={'npc_id': npc_id})]))
        self.assertEqual(packets, [build_npc_click(npc_id)])
        return bot, packets, npc_id

    def _open_menu(self):
        bot, packets, npc_id = self._click_guide()
        client = bot.client
        bot.handle_event(*client._handle_packet(NpcMessage(
            npc_id=npc_id, message='Where would you like to go?')))
        bot.handle_event(*client._handle_packet(NpcChoice(
            npc_id=npc_id, choices=['Cave', 'Town'])))
        return bot, packets, npc_id

    def test_clicked_npc_can_answer_only_in_public_chat(self):
        bot, packets, npc_id = self._click_guide()
        line = b'Guide : Hello, Npc!\0'
        packet = struct.pack('<HHI', 0x8d, 8 + len(line), npc_id) + line
        bot.handle_event(*bot.client._handle_packet(parse_packet(0x8d, packet)))
        bot._dialog.deadline = 0
        with patch.object(bot.client, 'quit_cleanly') as quit_game:
            bot._dispatch_dialog()
            quit_game.assert_not_called()
        self.assertEqual(packets, [build_npc_click(npc_id)])
        self.assertFalse(bot._relogin or bot.client.npc_dialog_open or bot._dialog)
        self.assertIn('Guide said: Hello, Npc!', bot._recent_events)
        self.assertFalse(bot.pending)

    def test_server_narration_can_complete_a_click_without_a_dialog_window(self):
        for line in ('Guide quickly releases a ring of smoke towards the sky!',
                     'Guide releases smoke. He looks suspicious.',
                     'Guide : You made it!'):
            with self.subTest(line=line):
                bot, packets, npc_id = self._click_guide()
                body = line.encode() + b'\0'
                packet = struct.pack('<HH', 0x8e, 4 + len(body)) + body
                bot.handle_event(*bot.client._handle_packet(parse_packet(0x8e, packet)))
                self.assertIn(line, bot._prompt_context('Alice'))
                self.assertFalse(bot.pending)
                bot._dialog.deadline = 0
                with patch.object(bot.client, 'quit_cleanly') as quit_game:
                    bot._dispatch_dialog()
                    quit_game.assert_not_called()
                self.assertFalse(bot._dialog or bot._relogin or bot.client.npc_dialog_open)
                self.assertEqual(packets, [build_npc_click(npc_id)])

    def test_unrelated_notices_and_own_echo_cannot_end_a_dialog(self):
        bot, _, _ = self._click_guide()
        for line in ('Npc : Guide waves!', 'Server : Something happened.',
                     'Guided tours are open.', 'You gained experience.'):
            bot.handle_event('chat', ChatMessage(0, line))
        bot.handle_event('chat', ChatMessage(123, 'Guide waves!'))
        bot._dialog.deadline = 0
        with patch.object(bot.client, 'quit_cleanly') as quit_game:
            bot._dispatch_dialog()
            quit_game.assert_called_once_with()

    def test_server_notice_still_allows_a_later_menu(self):
        bot, packets, npc_id = self._click_guide()
        bot.handle_event('chat', ChatMessage(0, 'Guide offers a challenge.'))
        bot._dispatch_dialog()
        self.assertTrue(bot.client.npc_dialog_open)
        bot.handle_event(*bot.client._handle_packet(NpcChoice(
            npc_id=npc_id, choices=['Ready', 'Wait'])))
        bot._dispatch_dialog()
        job = bot._jobs.get_nowait()
        self.assertIn('1. Ready', job.messages[-1]['content'])
        self.assertEqual(packets, [build_npc_click(npc_id)])

    def test_npc_shout_after_close_is_an_observation_and_leaves_chat_free(self):
        bot, _, npc_id = self._open_menu()
        bot._dispatch_dialog()
        self._dialog_reply(bot, bot._jobs.get_nowait(), ToolCall('m', 'npc_choose', {'choice': 1}))
        bot.handle_event(*bot.client._handle_packet(NpcClose(npc_id=npc_id)))
        bot._dispatch_dialog()
        bot.handle_event('chat', ChatMessage(npc_id, 'Guide : Run Npc, run!'))
        self.assertFalse(bot.pending)
        self.assertIn('Guide said: Run Npc, run!', bot._recent_events)
        bot.handle_event('chat', ChatMessage(123, 'Alice : Npc, follow me!'))
        self.assertEqual(list(bot.pending), ['p:Alice'])
        self.assertFalse(bot.client._follow_target_name)

    def test_npc_chat_does_not_hide_dialog_or_unrelated_timeout(self):
        for speaker, real_message in ((123, False), (110000001, True)):
            with self.subTest(speaker=speaker):
                bot, packets, npc_id = self._click_guide()
                bot.handle_event('chat', SimpleNamespace(block_id=speaker, message='Guide : Hi'))
                if real_message:
                    bot.handle_event(*bot.client._handle_packet(NpcMessage(
                        npc_id=npc_id, message='More to come')))
                bot._dialog.deadline = 0
                with patch.object(bot.client, 'quit_cleanly') as quit_game:
                    bot._dispatch_dialog()
                    quit_game.assert_called_once_with()
                self.assertEqual(packets, [build_npc_click(npc_id)])

    def test_planner_resumes_after_public_npc_reply(self):
        bot, client, packets, npc_id = self._planning_bot()
        self._decide(bot, 'focus', name='Vincent', why='Ask for work')
        self._decide(bot, 'listen')
        bot.handle_event('chat', SimpleNamespace(block_id=npc_id, message='Vincent : A song!'))
        bot._dialog.deadline = 0
        with patch.object(client, 'quit_cleanly') as quit_game:
            bot._dispatch_dialog()
            quit_game.assert_not_called()
        self.assertFalse(bot.agent.waiting)
        self.assertIn('Vincent said: A song!', bot.agent.goal.observations)
        self.assertEqual(bot.agent.goal.failures, 0)
        self.assertEqual(packets, [build_npc_click(npc_id)])

    def test_prompt_highlights_heavy_late_slot_and_floor_stack(self):
        bot = self._bot()
        bot.client.player.weight, bot.client.player.max_weight = 16842, 23400
        bot.client.inventory = {i: SimpleNamespace(name_id=1, amount=1, equipped=0)
                                for i in range(2, 16)}
        bot.client.inventory[27] = SimpleNamespace(name_id=727, amount=2, equipped=0)
        bot.client.floor_items[2] = SimpleNamespace(block_id=2, name_id=727, amount=1)
        weights = {727: 8000, 1: 1}.get
        with patch('tmw_npc.npc.item_name', side_effect=lambda i: 'Iten' if i == 727 else 'Arrow'), \
                patch('tmw_npc.npc.item_weight', side_effect=weights), \
                patch('tmw_mcp.items.item_weight', side_effect=weights):
            context = bot._prompt_context('Alice')
        self.assertIn('16842/23400 (72.0%, 6558 free)', context)
        self.assertIn('[27] Iten x2 (weight 8000 each, 16000 total)', context)
        self.assertIn('weight 8000 each, 8000 total; too heavy to pick up', context)

    def test_inventory_timeline_records_confirmed_delta_only(self):
        bot, _, _ = self._open_menu()
        with patch('tmw_npc.npc.item_name', return_value='Cotton Cloth'):
            for amount, failure in ((5, 0), (2, 0), (3, 1)):
                packet = InventoryAdd(index=2, name_id=999, amount=amount,
                                      pickup_fail=failure)
                bot.handle_event(*bot.client._handle_packet(packet))
            context = bot._prompt_context('Alice')
        self.assertIn('You received 2 x Cotton Cloth.', context)
        self.assertNotIn('You received 7 x Cotton Cloth.', context)
        self.assertNotIn('You received 3 x Cotton Cloth.', context)
        self.assertEqual(bot.client.inventory[2].amount, 7)

    def _dialog_reply(self, bot, job, *calls):
        bot._results.put(self._text_result(
            key=job.key, kind='dialog', reply='', tool_calls=list(calls)))
        bot._drain_results()

    def test_npc_range_notice_only_accepts_server_feedback(self):
        bot, _, npc_id = self._open_menu()
        bot.system_prompt = 'You are Npc.'
        bot._dialog.action = ''
        bot.client.npc_waiting_choice = False
        notice = 'Guide : ##BPlease move closer.'
        bot.handle_event('chat', SimpleNamespace(block_id=123, message=notice))
        self.assertTrue(bot._jobs.empty())
        bot.handle_event('chat', SimpleNamespace(block_id=0, message=notice))
        job = bot._jobs.get_nowait()
        self.assertEqual(job.kind, 'npc_range')
        self.assertIn('You were too far from Guide', job.messages[-1]['content'])
        self.assertNotIn('Ask about the cave', job.messages[0]['content'])
        self.assertIn('Ask about the cave', job.messages[-1]['content'])
        self.assertEqual([tool['function']['name'] for tool in job.tools], ['walk'])
        self.assertFalse(bot.client.npc_dialog_open)
        self.assertFalse(bot._relogin)
        bot.handle_event('chat', SimpleNamespace(block_id=0, message=notice))
        self.assertTrue(bot._jobs.empty())

    def test_npc_range_dialog_after_arrival_closes_without_retrying_walk(self):
        bot, packets, npc_id = self._open_menu()
        bot.system_prompt = 'You are Npc.'
        bot._dialog.request.kind = 'walk_result'
        bot.client.npc_waiting_choice = False
        bot.handle_event(*bot.client._handle_packet(NpcMessage(
            npc_id=npc_id, message='You cannot reach that far.')))
        bot.handle_event(*bot.client._handle_packet(NpcClose(npc_id=npc_id)))
        self.assertTrue(bot._jobs.empty())
        bot._dispatch_dialog()
        job = bot._jobs.get_nowait()
        self.assertEqual(packets[-1], build_npc_close(npc_id))
        self.assertIn('You cannot reach that far.', job.messages[-1]['content'])
        self.assertIsNone(job.tools)

    def test_dialog_follows_choice_then_closes_and_ignores_stale_result(self):
        bot, packets, npc_id = self._open_menu()
        bot._dispatch_dialog()
        choice = bot._jobs.get_nowait()
        self.assertIn('Avatar sex at login: unknown',
                      choice.messages[0]['content'])
        self.assertIn('Ask about the cave', choice.messages[-1]['content'])
        self.assertIn('1. Cave', choice.messages[-1]['content'])
        self.assertIn('`npc_choose` with arguments {"choice": 1}',
                      choice.messages[0]['content'])
        self.assertIn('valid choice numbers are: 1, 2',
                      choice.messages[0]['content'])
        self.assertEqual([t['function']['name'] for t in choice.tools],
                         ['npc_choose'])
        tool = ToolCall(id='choice', name='npc_choose', arguments={'choice': 1})
        with self.assertLogs('tmw_npc', 'INFO') as logs:
            self._dialog_reply(bot, choice, tool)
        self.assertIn(f"NPC dialog #{npc_id} ('Guide'): selected option 1: 'Cave'",
                      '\n'.join(logs.output))
        self.assertEqual(packets[-1], build_npc_menu_choice(npc_id, 1))
        bot.handle_event(*bot.client._handle_packet(NpcClose(npc_id=npc_id)))
        bot._dispatch_dialog()
        self.assertTrue(bot._jobs.empty())
        bot._handle_result(self._text_result(
            key=choice.key, kind='dialog', tool_calls=[tool]))
        self.assertEqual(len(packets), 3)
        self.assertEqual(packets[-1], build_npc_close(npc_id))
        self.assertIsNone(bot._dialog)
        self.assertFalse(bot.client.npc_dialog_open)
        context = bot._prompt_context('Bob')
        self.assertIn('Guide said: Where would you like to go?', context)
        self.assertIn('Guide offered: 1. Cave | 2. Town', context)
        self.assertIn('With Guide, you selected option 1: Cave', context)
        self.assertIn('You closed the dialog with Guide.', context)

    def test_dialog_retries_invalid_choice_then_cancels_after_three(self):
        with patch('tmw_npc.npc.time.monotonic', return_value=0) as clock:
            bot, packets, npc_id = self._open_menu()
            for attempt in range(3):
                clock.return_value = attempt * 3
                bot._dispatch_dialog()
                job = bot._jobs.get_nowait()
                if attempt:
                    self.assertIn('Choose a displayed option',
                                  job.messages[-1]['content'])
                    self.assertIn('valid choice numbers are: 1, 2',
                                  job.messages[0]['content'])
                self._dialog_reply(bot, job, ToolCall(
                    id='bad', name='npc_choose', arguments={'choice': 99}))
                bot._dispatch_dialog()
                self.assertTrue(bot._jobs.empty())
                if attempt < 2:
                    self.assertEqual(packets, [build_npc_click(npc_id)])
            self.assertEqual(packets, [build_npc_click(npc_id),
                                       build_npc_menu_choice(npc_id, 255)])
            self.assertIsNone(bot._dialog)
            self.assertFalse(bot.client.npc_dialog_open)

    def test_dialog_times_out_if_server_does_not_send_next_step(self):
        with patch('tmw_npc.npc.time.monotonic', return_value=0) as clock:
            bot, packets, npc_id = self._open_menu()
            bot._dispatch_dialog()
            job = bot._jobs.get_nowait()
            self._dialog_reply(bot, job, ToolCall(
                id='choose', name='npc_choose', arguments={'choice': 2}))
            with patch.object(bot.client, 'quit_cleanly') as quit_game:
                clock.return_value = 9
                bot._dispatch_dialog()
                quit_game.assert_not_called()
                clock.return_value = 10
                bot._dispatch_dialog()
                quit_game.assert_called_once_with()
            self.assertIsNone(bot._dialog)
            self.assertTrue(bot._relogin)
            self.assertEqual(packets[-1], build_npc_menu_choice(npc_id, 2))

    def test_saved_quiz_hints_reach_each_input_after_reconnecting(self):
        bot, client, packets, npc_id = self._planning_bot()
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'memory.json')
            memory = Memory(path)
            memory.remember('First the guard, then the tailor, then the builder.', about='Vincent')
            memory.remember('A player suggests 1. Arin 2. Fran 3. Nico.', about="Vincent's quiz")
            memory.remember('Private detail', about='Bob')
            bot.memory = Memory(path)
        self.assertFalse(bot.histories)
        bot._queue_text('w:Alice', 'whisper', 'Alice', 'How about the skill quiz?')
        request = self._chat_reply(bot, 'npc', {'npc_id': npc_id}, reply='')
        context = request.messages[-1]['content']
        self.assertIn('1. Arin 2. Fran 3. Nico', context)
        self.assertNotIn('Private detail', context)
        self.assertEqual(packets, [build_npc_click(npc_id)])

        def receive(packet):
            bot.handle_event(*client._handle_packet(packet))
            bot._dispatch_dialog()

        receive(NpcChoice(npc_id=npc_id, choices=['Start', 'Leave']))
        menu = bot._jobs.get_nowait()
        self.assertIn('First the guard', menu.messages[-1]['content'])
        self._dialog_reply(bot, menu, ToolCall('menu', 'npc_choose', {'choice': 1}))
        answers = [('guard', 'Arin'), ('tailor', 'Fran'), ('builder', 'Nico')]
        for number, (role, answer) in enumerate(answers, 1):
            receive(NpcMessage(npc_id=npc_id, message=f'Who is the {role}?'))
            receive(NpcNext(npc_id=npc_id))
            self.assertEqual(packets[-1], build_npc_next(npc_id))
            receive(parse_packet(0x1d4, struct.pack('<HI', 0x1d4, npc_id)))
            job = bot._jobs.get_nowait()
            self.assertEqual([t['function']['name'] for t in job.tools], ['npc_input_str'])
            prompt = job.messages[-1]['content']
            self.assertIn(f'Who is the {role}?', prompt)
            self.assertIn(f'Text prompt {number}', prompt)
            self.assertIn('1. Arin 2. Fran 3. Nico', prompt)
            self.assertNotIn('Private detail', prompt)
            self.assertEqual(packets[-1], build_npc_next(npc_id))
            self._dialog_reply(bot, job, ToolCall('input', 'npc_input_str', {'text': answer}))
            payload = answer.encode() + b'\0'
            self.assertEqual(packets[-1], struct.pack('<HHI', 0x1d5, 8 + len(payload), npc_id)
                             + payload)
        for _ in range(13):
            receive(NpcNext(npc_id=npc_id))
        receive(NpcMessage(npc_id=npc_id, message='[You learned Skill Focus]'))
        receive(NpcClose(npc_id=npc_id))
        self.assertEqual(packets[-1], build_npc_close(npc_id))
        self.assertIn('You learned Skill Focus', bot._prompt_context('Alice'))
        self.assertFalse(bot._dialog or bot._relogin or bot._llm_pending)
        self.assertTrue(bot._jobs.empty())

    def test_text_retry_keeps_question_number_and_only_sends_the_model_choice(self):
        bot, packets, npc_id = self._click_guide()
        bot.memory = Memory('')
        bot.memory.remember('A player suggested Rose.', about='Guide')
        request = parse_packet(0x1d4, struct.pack('<HI', 0x1d4, npc_id))
        bot.handle_event(*bot.client._handle_packet(request))
        bot._dispatch_dialog()
        first = bot._jobs.get_nowait()
        self._dialog_reply(bot, first, ToolCall('invalid', 'npc_input_str', {'text': 'a\0b'}))
        self.assertEqual(packets, [build_npc_click(npc_id)])
        bot._dialog.deadline = 0
        bot._dispatch_dialog()
        retry = bot._jobs.get_nowait()
        for job in (first, retry):
            self.assertIn('Text prompt 1', job.messages[-1]['content'])
            self.assertIn('Rose', job.messages[-1]['content'])
        self._dialog_reply(bot, retry, ToolCall('text', 'npc_input_str', {'text': 'Lily'}))
        self.assertEqual(len(packets), 2)
        self.assertEqual(packets[-1][8:], b'Lily\0')
        self.assertNotIn('Lily', bot._prompt_context('Bob'))

    def test_long_dialog_pages_do_not_use_up_menu_decisions(self):
        bot, packets, npc_id = self._click_guide()
        with patch.object(bot.client, 'quit_cleanly') as quit_game:
            for _ in range(40):
                bot.handle_event(*bot.client._handle_packet(NpcNext(npc_id=npc_id)))
                bot._dispatch_dialog()
            quit_game.assert_not_called()
        self.assertEqual(packets[1:], [build_npc_next(npc_id)] * 40)
        self.assertTrue(bot._jobs.empty())
        bot.handle_event(*bot.client._handle_packet(NpcChoice(
            npc_id=npc_id, choices=['Ready', 'Wait'])))
        bot._dispatch_dialog()
        self._dialog_reply(bot, bot._jobs.get_nowait(), ToolCall('c', 'npc_choose', {'choice': 1}))
        self.assertEqual(packets[-1], build_npc_menu_choice(npc_id, 1))
        self.assertFalse(bot._relogin)

    @patch('tmw_npc.npc.DIALOG_MAX_STEPS', 1)
    def test_last_decision_can_finish_pages_and_close_or_cancel_another_menu(self):
        for closing in (True, False):
            with self.subTest(closing=closing):
                bot, packets, npc_id = self._open_menu()
                bot._dispatch_dialog()
                self._dialog_reply(bot, bot._jobs.get_nowait(),
                                   ToolCall('c', 'npc_choose', {'choice': 1}))
                bot.handle_event(*bot.client._handle_packet(NpcNext(npc_id=npc_id)))
                with patch.object(bot.client, 'quit_cleanly') as quit_game:
                    bot._dispatch_dialog()
                    end = (NpcClose(npc_id=npc_id) if closing else
                           NpcChoice(npc_id=npc_id, choices=['Another round']))
                    bot.handle_event(*bot.client._handle_packet(end))
                    bot._dispatch_dialog()
                    quit_game.assert_not_called()
                self.assertEqual(packets[2:], [
                    build_npc_next(npc_id),
                    build_npc_close(npc_id) if closing else build_npc_menu_choice(npc_id, 255)])
                self.assertTrue(bot._jobs.empty())
                self.assertIsNone(bot._dialog)

    @patch('tmw_npc.npc.DIALOG_MAX_PAGES', 2)
    def test_endless_next_pages_are_bounded(self):
        bot, packets, npc_id = self._click_guide()
        with patch.object(bot.client, 'quit_cleanly') as quit_game:
            for _ in range(3):
                bot.handle_event(*bot.client._handle_packet(NpcNext(npc_id=npc_id)))
                bot._dispatch_dialog()
            quit_game.assert_called_once_with()
        self.assertIsNone(bot._dialog)
        self.assertEqual(packets[1:], [build_npc_next(npc_id)] * 2)

    def test_every_call_gets_a_tool_message(self):
        bot = self._bot()
        assistant_msg = {'role': 'assistant', 'content': '',
                         'tool_calls': [{'id': 'c1'}, {'id': 'c2'},
                                        {'id': 'c3'}]}
        res = LlmResult(
            key='w:Alice', channel='whisper', sender='Alice',
            user_text='hi', reply='', message=assistant_msg,
            tools=bot.tools,
            messages=[{'role': 'user', 'content': 'Alice: hi'}],
            tool_calls=[
                ToolCall(id='c1', name='state', arguments={}),
                ToolCall(id='c2', name='say', arguments={},
                         arguments_ok=False),
                ToolCall(id='c3', name='emote',
                         arguments={'name': 'happy'}),
            ])
        with patch('tmw_npc.npc.run_tool',
                   return_value='state text') as rt:
            bot._handle_result(res)

        # Only the first call ran; the second had bad arguments and the
        # third exceeded max_tool_calls.
        rt.assert_called_once()
        job = bot._jobs.get_nowait()
        self.assertEqual(job.rounds, 1)
        tail = job.messages[-5:-1]
        self.assertIs(tail[0], assistant_msg)
        self.assertEqual(tail[1:], [
            {'role': 'tool', 'tool_call_id': 'c1',
             'content': 'state text'},
            {'role': 'tool', 'tool_call_id': 'c2',
             'content': 'Error: invalid arguments'},
            {'role': 'tool', 'tool_call_id': 'c3',
             'content': 'Error: skipped, too many tool calls in one '
                        'turn'},
        ])

    def test_pseudo_tool_text_is_retried_once(self):
        bot = self._bot()
        with self.assertLogs('tmw_npc', 'WARNING'):
            bot._handle_result(self._text_result())
        job = bot._jobs.get_nowait()
        self.assertEqual(job.retries, 1)
        self.assertEqual(bot.client.calls, [])
        self.assertEqual(bot.histories, {})

    def test_prose_can_never_execute_a_tool_even_after_retry(self):
        for text in ('emote(speech) say You were born.', 'walk(5, 6)', 'pickup: Boots',
                     '<tool_call><function=sit></function></tool_call>'):
            with self.subTest(text=text):
                bot = self._bot()
                bot._handle_result(self._text_result(reply=text, retries=1))
                self.assertFalse(bot.client.calls)
                self.assertTrue(bot._jobs.empty())
        bot = self._bot()
        text = 'Sit down? I prefer standing.'
        bot._handle_result(self._text_result(reply=text))
        self.assertEqual(bot.client.calls, [('whisper', 'Alice', text)])

    def test_all_failed_calls_log_raw_and_retry_via_feedback(self):
        bot = self._bot()
        res = self._text_result(
            reply='', tools=build_tool_specs(['say']),
            tool_calls=[ToolCall(id='c1', name='say', arguments={})])
        with self.assertLogs('tmw_npc', 'WARNING') as cm:
            bot._handle_result(res)
        self.assertTrue(any('raw assistant' in line.lower()
                            for line in cm.output))
        # The error goes back to the model for one more turn.
        job = bot._jobs.get_nowait()
        self.assertEqual(job.rounds, 1)
        self.assertEqual(job.messages[-2],
                         {'role': 'tool', 'tool_call_id': 'c1',
                          'content': 'Error: empty message'})

    def test_prompt_context_lists_nearby(self):
        bot = self._bot()
        bot.client._hunt_type = 'Maggot'
        bot.client.beings = {
            1: SimpleNamespace(block_id=42, name='Rill', x=51, y=50,
                               species=7, max_hp=0),
        }
        bot.client.floor_items = {
            2: SimpleNamespace(block_id=501, name_id=999, amount=2,
                               x=52, y=50),
        }
        bot.client.inventory = {
            3: SimpleNamespace(name_id=999, amount=1, equipped=True),
        }
        with patch('tmw_npc.npc.item_name', return_value='Bat Wing'):
            ctx = bot._prompt_context('Alice')
        self.assertIn('Rill (#42) at (51, 50)', ctx)
        self.assertIn('Bat Wing x2 (#501)', ctx)
        self.assertIn('[3] Bat Wing x1 (worn)', ctx)
        self.assertIn('map test at (50, 50)', ctx)
        self.assertIn('HP 50/100; base level 2; base XP 40/100; hunting Maggot', ctx)

    def test_ambient_chat_in_context(self):
        bot = self._bot()
        bot.handle_event('chat', SimpleNamespace(
            block_id=5, message='Rill- : nice weather'))
        bot.handle_event('chat', SimpleNamespace(
            block_id=bot.client.account_id, message='Inferious : own echo'))
        ctx = bot._prompt_context('Alice')
        self.assertIn('Rill-: nice weather', ctx)
        self.assertNotIn('own echo', ctx)
        self.assertNotIn('nice weather', bot._prompt_context('Rill-'))

    def test_ambient_echo_retries_without_ambient_context(self):
        bot = self._bot()
        bot.handle_event('chat', SimpleNamespace(
            block_id=5, message='Rill- : nice weather'))
        messages = [{'role': 'system', 'content': bot._prompt_context('Alice')}]
        bot._handle_result(self._text_result(
            reply='Rill-: nice weather', messages=messages))
        job = bot._jobs.get_nowait()
        self.assertEqual(job.retries, 1)
        self.assertNotIn('nice weather', job.messages[0]['content'])
        self.assertEqual(bot.client.calls, [])

    def test_empty_reply_retries_once(self):
        bot = self._bot()
        bot._handle_result(self._text_result(reply=''))
        job = bot._jobs.get_nowait()
        self.assertEqual(job.retries, 1)
        # A second empty turn is dropped for real.
        bot._handle_result(self._text_result(reply='', retries=1))
        self.assertTrue(bot._jobs.empty())

    @patch('tmw_npc.llm.urllib.request.urlopen')
    def test_blank_final_text_retries_only_the_explanation(self, urlopen):
        bot = self._bot()
        llm = ChatClient('https://example.com', 'test', 'token')
        bot._handle_result(self._text_result(
            reply='', rounds=1, tool_calls=[ToolCall('check', 'inventory', {})]))
        final = bot._jobs.get_nowait()
        urlopen.side_effect = [
            io.BytesIO(json.dumps(completion_data({'content': None})).encode()),
            io.BytesIO(json.dumps(completion_data({'content': 'My bag is empty.'})).encode()),
        ]
        bot._results.put(bot._run_job(llm, final))
        bot._drain_results()
        retry = bot._jobs.get_nowait()
        self.assertEqual(retry.retries, 1)
        self.assertIsNone(retry.tools)
        self.assertEqual(retry.messages, final.messages)
        bot._results.put(bot._run_job(llm, retry))
        bot._drain_results()
        self.assertEqual(bot.client.calls, [('whisper', 'Alice', 'My bag is empty.')])
        self.assertTrue(bot._jobs.empty())

    def test_llm_errors_trip_circuit_breaker(self):
        bot = self._bot()
        for _ in range(3):
            bot._handle_result(self._text_result(reply='',
                                                 error='HTTP 503 from LLM endpoint'))
        self.assertTrue(bot._offline)
        self.assertIsNone(bot.client)
        self.assertEqual(bot._jobs.qsize(), 0)

    def _timeout_probe(self):
        bot = self._bot()
        job = LlmJob('w:Alice', 'whisper', 'Alice', 'walk to Doug', [], tools=bot.tools)
        llm = ChatClient('https://example.com', 'test', 'token')
        with patch('tmw_npc.llm.urllib.request.urlopen', side_effect=TimeoutError()):
            for _ in range(4):
                bot._handle_result(bot._run_job(llm, job))
        self.assertFalse(bot._offline)
        self.assertEqual(bot.client.calls, [('whisper', 'Alice', 'I took too long to answer that.')])
        probe = bot._jobs.get_nowait()
        self.assertEqual(probe.kind, 'probe')
        self.assertEqual(probe.messages, [{'role': 'user', 'content': 'ping'}])
        self.assertIsNone(probe.tools)
        self.assertTrue(bot._jobs.empty())
        return bot

    def test_slow_requests_check_endpoint_before_logging_out(self):
        bot = self._timeout_probe()
        client = bot.client
        bot._handle_result(self._text_result(kind='probe', reply='pong'))
        self.assertIs(bot.client, client)
        self.assertFalse(bot._offline or bot._relogin)
        self.assertEqual(bot._llm_errors, 0)
        self.assertEqual(len(client.calls), 1)
        bot = self._timeout_probe()
        bot._handle_result(self._text_result(kind='probe', reply='', error='timeout', timed_out=True))
        self.assertTrue(bot._offline)
        self.assertIsNone(bot.client)
        self.assertTrue(bot._jobs.empty())

    def test_fresh_success_supersedes_failed_timeout_probe(self):
        bot = self._timeout_probe()
        bot._handle_result(self._text_result(reply='Hello'))
        bot._handle_result(self._text_result(kind='probe', reply='', error='timeout'))
        self.assertFalse(bot._offline or bot._relogin)
        self.assertEqual(bot._llm_errors, 0)

    def test_probe_result_relogs_in(self):
        bot = self._bot()
        bot._offline = True
        bot.client = None
        bot._handle_result(self._text_result(
            reply='pong', kind='probe', error=''))
        self.assertFalse(bot._offline)
        self.assertTrue(bot._relogin)
        # A failed probe stays offline.
        bot._relogin = False
        bot._offline = True
        bot._handle_result(self._text_result(
            reply='', kind='probe', error='timeout'))
        self.assertTrue(bot._offline)
        self.assertFalse(bot._relogin)

    def test_chime_dispatch_and_speech(self):
        bot = self._bot()
        bot.llm_slow = object()
        bot.system_prompt = 'You are Npc.'
        bot.tools = None
        bot.handle_event('chat', SimpleNamespace(
            block_id=5, message='Rill- : anyone selling apples?'))
        bot.handle_event('chat', SimpleNamespace(
            block_id=6, message='Npc : Inferious hi'))
        bot._dispatch_chime()
        job = bot._slow_jobs.get_nowait()
        self.assertEqual(job.kind, 'chime')
        # The mention line is not part of the chatter prompt.
        self.assertEqual(job.messages[-1]['content'].split('\n\n')[-1],
                         'Rill-: anyone selling apples?')
        # Even when the timer is due, silence must not replay old lines.
        bot._chime_at = 0.0
        bot._dispatch_chime()
        self.assertTrue(bot._slow_jobs.empty())
        bot.handle_event('chat', SimpleNamespace(
            block_id=5, message='Rill- : found some!'))
        bot._chime_at = 0.0
        bot._dispatch_chime()
        latest = bot._slow_jobs.get_nowait().messages[-1]['content']
        self.assertEqual(latest.split('\n\n')[-1],
                         'Rill-: found some!')
        # A chime reply is plain public speech, no sender prefix.
        res = self._text_result(reply='I have apples!',
                                kind='chime', channel='public')
        res.sender = ''
        bot._handle_result(res)
        self.assertEqual(bot.client.calls, [('say', 'I have apples!')])

    def test_chime_nothing_stays_silent(self):
        bot = self._bot()
        res = self._text_result(reply='NOTHING', kind='chime')
        bot._handle_result(res)
        self.assertEqual(bot.client.calls, [])

    def test_background_respawn_is_not_advertised_or_executed(self):
        bot = self._bot()
        self.assertNotIn('respawn', {t['function']['name']
                                     for t in bot._background_tools()})
        with patch('tmw_npc.npc.run_tool') as run:
            bot._handle_result(self._text_result(
                kind='afterthought', reply='NOTHING',
                tool_calls=[ToolCall(id='c1', name='respawn', arguments={})]))
        run.assert_not_called()

    def test_item_use_requires_offered_structured_call_on_direct_turn(self):
        bot = self._bot()
        use = ToolCall(id='c', name='use', arguments={'index': 2})
        with patch('tmw_npc.npc.run_tool') as run:
            for kind, tools in (('reply', []), ('chime', bot.tools),
                                ('afterthought', bot.tools)):
                bot._handle_result(self._text_result(kind=kind, tools=tools,
                                   reply='', tool_calls=[use]))
            bot._handle_result(self._text_result(
                retries=1, reply='<tool_call><function=use><parameter=index>2</parameter>'))
        run.assert_not_called()

    def test_confirmed_item_use_enters_timeline(self):
        bot = self._bot()
        packet = SimpleNamespace(ok=1, block_id=bot.client.account_id, name_id=999, amount=0)
        with patch('tmw_npc.npc.item_name', return_value='Potion'):
            bot.handle_event('item_use_result', packet)
        self.assertEqual(list(bot._recent_events), ['Used Potion; 0 left in that stack.'])

    def test_new_message_supersedes_inflight_reflection(self):
        bot = self._bot()
        bot._queue_text('p:Bob', 'public', 'Bob', 'hello')
        bot._handle_result(self._text_result(kind='afterthought', reply='Old news'))
        self.assertFalse(bot.client.calls)
        bot._handle_result(self._text_result(kind='afterthought', reply='NOTHING',
                           generation=bot._generation,
                           tool_calls=[ToolCall(id='1', name='emote', arguments={'name': 'happy'})]))
        self.assertFalse(bot.client.calls)

    def test_public_reply_budget_matches_prompt_and_wire_message(self):
        bot = self._bot()
        now = 0
        bot.rate = RateLimiter(min_interval=5, clock=lambda: now)
        bot.cfg['max_reply_chars'] = 24
        bot.cfg['address_in_public'] = True
        self.assertIn('at most 17 UTF-8 bytes', bot._prompt_context('Alice'))
        self.assertIn('at most 24 UTF-8 bytes',
                      bot._prompt_context('Alice', 'whisper'))
        with self.assertLogs('tmw_npc', 'INFO') as logs:
            bot._handle_result(self._text_result(
                channel='public', key='p:Alice', reply='Caf\u00e9 first, then the other exits.'))
        bot._dispatch_continuations()
        self.assertEqual(bot.client.calls, [('say', 'Alice: Caf\u00e9 first, then')])
        self.assertTrue(any('17-byte body budget' in line for line in logs.output))
        self.assertNotIn('other exits', str(bot.histories))
        now = 5
        bot._dispatch_continuations()
        self.assertEqual(bot.client.calls[-1], ('say', 'Alice: the other exits.'))
        self.assertIn('the other exits.', bot.histories['p:Alice'][-1]['content'])
        self.assertFalse(bot._continuations)

    def test_explicit_multiline_reply_needs_no_more_model_turns(self):
        bot = self._bot()
        bot.rate = RateLimiter(min_interval=0)
        bot.llm_slow = object()
        bot._handle_result(self._text_result(reply='Part one.\n\nPart two.\nPart three.'))
        bot._queue_text('p:Bob', 'public', 'Bob', 'hi')
        bot._dispatch_continuations()
        bot._dispatch_continuations()
        bot._dispatch_continuations()
        self.assertEqual(bot.client.calls, [
            ('whisper', 'Alice', 'Part one.'), ('whisper', 'Alice', 'Part two.'),
            ('whisper', 'Alice', 'Part three.')])
        self.assertTrue(bot._jobs.empty() and bot._slow_jobs.empty())
        self.assertFalse(bot._afterthoughts)

    def test_follow_up_observations_use_the_same_queue_as_direct_replies(self):
        bot = self._bot()
        bot.rate = RateLimiter(min_interval=0)
        observation = ('Useful observation for memory: on 002-2 (Sandstorm Desert Indoors) '
                       'at (30,27), these NPCs are now observed live: Ontas #110000390 '
                       '(26,27), Sara #110000386 (28,31), Rynoh #110000389 (24,27), '
                       'Drabur #110000388 (20,22) and the innkeeper.')
        bot._handle_result(self._text_result(kind='afterthought', reply=observation))
        self.assertEqual(len(bot.client.calls), 1)
        self.assertNotIn('innkeeper', str(bot.histories))
        bot._dispatch_continuations()
        self.assertEqual(len(bot.client.calls), 2)
        lines = []
        for action, sender, line in bot.client.calls:
            self.assertEqual((action, sender), ('whisper', 'Alice'))
            self.assertLessEqual(len(line.encode()), 200)
            lines.append(line)
        self.assertEqual(' '.join(lines), observation)
        self.assertEqual(bot.histories['w:Alice'][-1]['content'], '\n'.join(lines))
        self.assertFalse(bot._continuations)

    def test_only_ambient_chatter_is_limited_to_one_line(self):
        for kind in ('afterthought', 'npc_range', 'chime'):
            with self.subTest(kind=kind):
                bot = self._bot()
                bot.rate = RateLimiter(min_interval=0)
                bot.cfg.update(max_reply_chars=12, address_in_public=False)
                bot._handle_result(self._text_result(
                    kind=kind, channel='public', key='p:Alice', reply='The gate\nis closed.'))
                bot._dispatch_continuations()
                expected = ['The gate...'] if kind == 'chime' else ['The gate', 'is closed.']
                self.assertEqual(bot.client.calls, [('say', line) for line in expected])
                self.assertFalse(bot._continuations)

    def test_superseded_or_unsafe_reply_has_no_pending_parts(self):
        bot = self._bot()
        bot.rate = RateLimiter(min_interval=0)
        bot._handle_result(self._text_result(reply='One\nTwo'))
        bot._queue_text('w:Alice', 'whisper', 'Alice', 'changed my mind')
        bot._dispatch_continuations()
        bot.password = 'secret'
        for reply in ('First\nsecret', 'First\n@command', 'First\n/trade'):
            bot._handle_result(self._text_result(reply=reply))
            bot._dispatch_continuations()
        self.assertEqual(bot.client.calls, [('whisper', 'Alice', 'One')])
        self.assertFalse(bot._continuations)

    def test_expired_reply_and_failed_send_discard_the_tail(self):
        for expired in (False, True):
            with self.subTest(expired=expired):
                bot = self._bot()
                bot.rate = RateLimiter(min_interval=0)
                bot._handle_result(self._text_result(reply='One\nTwo\nThree'))
                if expired:
                    bot.cfg['max_queue_seconds'] = -1
                with patch.object(bot.client, 'whisper', side_effect=ConnectionError) as send:
                    bot._dispatch_continuations()
                    self.assertEqual(send.call_count, 0 if expired else 1)
                self.assertFalse(bot._continuations)
                self.assertEqual(bot.histories['w:Alice'][-1]['content'], 'One')

    def test_combat_summary_posts_only_after_interval_and_cannot_stop_hunt(self):
        bot = self._bot()
        bot.client._auto_attack_target = 7
        bot.client._hunt_type = 'Bat'
        bot.client.beings[7] = SimpleNamespace(
            species=1002, max_hp=50, name='Bat')
        with patch('tmw_npc.npc.time.monotonic', return_value=0):
            bot._reset_combat_summary()
            bot.handle_event('being_visible', SimpleNamespace(block_id=7))
            bot.handle_event('action', SimpleNamespace(
                src_id=100, dst_id=7, damage=10))
            bot.handle_event('action', SimpleNamespace(
                src_id=101, dst_id=7, damage=5))
            del bot.client.beings[7]
            bot.handle_event('being_remove', SimpleNamespace(block_id=7, reason=1))
            bot._dispatch_combat_summary()
            self.assertTrue(bot._jobs.empty())
        with patch('tmw_npc.npc.time.monotonic', return_value=60):
            bot._dispatch_combat_summary()
            self.assertIn('dealt 10 damage, took 0 damage',
                          bot._recent_events[-1])
            self.assertIn('Bat x1', bot._prompt_context('Alice'))
            self.assertEqual(bot.client.calls, [])
            self.assertEqual(bot.client._hunt_type, 'Bat')
            bot._dispatch_combat_summary()
            self.assertTrue(bot._jobs.empty())

    def test_hit_waits_for_both_workers_then_dispatches_before_minute(self):
        bot = self._bot()
        for slow in (False, True):
            bot._enqueue_job(LlmJob(key='test', channel='public',
                                    sender='Alice', user_text='', messages=[]),
                             slow=slow)
        # Workers have taken the jobs, so queue emptiness is not enough.
        bot._jobs.get_nowait()
        bot._slow_jobs.get_nowait()
        for damage in (3, 5):
            bot.handle_event('action', SimpleNamespace(
                src_id=7, dst_id=100, damage=damage))
            bot._dispatch_combat_summary()
            self.assertTrue(bot._jobs.empty())
        for remaining in (1, 0):
            bot._results.put(self._text_result(reply='Hello'))
            bot._drain_results()
            bot._dispatch_combat_summary()
            self.assertTrue(bot._jobs.empty())
            self.assertEqual(len(bot._recent_events), 0 if remaining else 1)
        self.assertIn('took 8 damage', bot._recent_events[-1])
        bot.handle_event('action', SimpleNamespace(
            src_id=7, dst_id=100, damage=2))
        bot._dispatch_combat_summary()
        self.assertTrue(bot._jobs.empty())
        self.assertIn('took 2 damage', bot._recent_events[-1])

    def test_likely_finishing_blow_dispatches_before_minute(self):
        bot = self._bot()
        bot.client.beings[7] = SimpleNamespace(
            species=1002, max_hp=50, name='Bat')
        bot.handle_event('being_visible', SimpleNamespace(block_id=7))
        bot.handle_event('action', SimpleNamespace(
            src_id=100, dst_id=7, damage=10))
        bot._dispatch_combat_summary()
        self.assertTrue(bot._jobs.empty())
        del bot.client.beings[7]
        bot.handle_event('being_remove', SimpleNamespace(block_id=7, reason=1))
        bot._dispatch_combat_summary()
        self.assertIn('Your likely finishing blows: Bat x1',
                      bot._recent_events[-1])

    def test_summary_counts_monster_removed_in_same_packet_batch(self):
        bot = self._bot()
        with patch('tmw_npc.npc.monster_name', return_value='Bat'):
            bot.handle_event('being_visible', SimpleNamespace(
                block_id=7, species=1002, max_hp=50))
        bot.handle_event('being_remove', SimpleNamespace(block_id=7, reason=1))
        bot._combat_at = 0
        bot._dispatch_combat_summary()
        self.assertIn('Bat x1', bot._recent_events[-1])
        self.assertTrue(bot._jobs.empty())

    def test_chime_cannot_start_combat_even_with_call(self):
        bot = self._bot()
        bot._handle_result(self._text_result(
            kind='chime', reply='',
            tool_calls=[ToolCall(id='c1', name='hunt',
                                 arguments={'monster_name': 'Bat'})]))
        self.assertEqual(bot.client._hunt_type, '')
        self.assertEqual(bot.client.calls, [])

    def test_silent_action_turn_gets_followup(self):
        # A lone sit call leaves the question unanswered; the results
        # go back so the model can still say something.
        bot = self._bot()
        res = self._text_result(
            reply='',
            tool_calls=[ToolCall(id='c1', name='sit', arguments={})])
        bot._handle_result(res)
        job = bot._jobs.get_nowait()
        self.assertEqual(job.rounds, 1)
        self.assertIsNone(job.tools)
        self.assertEqual(job.messages[-1],
                         {'role': 'tool', 'tool_call_id': 'c1',
                          'content': 'Sitting down'})
        self.assertEqual(bot.client.calls, [('sit',)])

    def test_failed_action_suppresses_unverified_content(self):
        bot = self._bot()
        res = self._text_result(reply='The exit leads to Moravia.',
                                tool_calls=[ToolCall(
                                    id='c1', name='go_to_exit',
                                    arguments={'x': 50, 'y': 54})])
        with patch('tmw_npc.npc.run_tool', return_value='Error: not an exit'):
            bot._handle_result(res)
        job = bot._jobs.get_nowait()
        self.assertNotIn('Moravia', str(job.messages))
        self.assertEqual(job.messages[-2]['content'], 'Error: not an exit')
        self.assertEqual(bot.client.calls, [])

    def test_exit_query_waits_for_results_before_speaking(self):
        bot = self._bot()
        res = self._text_result(reply='There is a portal to Moravia.',
                                tool_calls=[ToolCall(
                                    id='c1', name='reachable_exits', arguments={})])
        with patch('tmw_npc.npc.run_tool', return_value='(54, 60): 15 steps'):
            bot._handle_result(res)
        job = bot._jobs.get_nowait()
        self.assertEqual(job.messages[-2]['content'], '(54, 60): 15 steps')
        self.assertNotIn('Moravia', str(job.messages))
        self.assertEqual(bot.client.calls, [])
        bot._handle_result(self._text_result(
            rounds=job.rounds, reply='The closest exit is at (54, 60).'))
        self.assertEqual(bot.client.calls,
                         [('whisper', 'Alice', 'The closest exit is at (54, 60).')])

    def test_last_lookup_gets_a_text_only_answer_with_both_results(self):
        bot = self._bot()
        bot.cfg['debounce_seconds'] = 0
        bot._queue_text('w:Alice', 'whisper', 'Alice', 'Can you get to the dock?')
        bot._dispatch_pending()
        llm = ChatClient('https://example.com', 'test', 'token')

        def finish(job, content='', *calls):
            message = {'role': 'assistant', 'content': content}
            if calls:
                message['tool_calls'] = calls
            response = parse_completion(completion_data(message))
            with patch.object(llm, 'complete', return_value=response):
                bot._results.put(bot._run_job(llm, job))
            bot._drain_results()

        with patch('tmw_npc.npc.run_tool', side_effect=[
                'Error: the pier is blocked', 'A ferry is visible at (12, 27).']) as run:
            finish(bot._jobs.get_nowait(), '', tool_call('walk', {'x': 1, 'y': 2}, 'walk'))
            lookup = bot._jobs.get_nowait()
            self.assertTrue(lookup.tools)
            finish(lookup, 'I reached the dock!', tool_call('map', {}, 'map'))
            self.assertFalse(bot.client.calls)
            final = bot._jobs.get_nowait()
            self.assertIsNone(final.tools)
            self.assertEqual(final.rounds, 2)
            self.assertEqual([msg['content'] for msg in final.messages if msg['role'] == 'tool'],
                             ['Error: the pier is blocked', 'A ferry is visible at (12, 27).'])
            self.assertNotIn('I reached the dock!', str(final.messages))
            reply = 'The pier is blocked, but I can see a ferry.'
            finish(final, reply)
            self.assertEqual(run.call_count, 2)
        self.assertEqual(bot.client.calls, [('whisper', 'Alice', reply)])
        self.assertEqual([m['role'] for m in bot.histories['w:Alice']], ['user', 'assistant'])
        self.assertFalse(bot._replying or bot._llm_pending)
        self.assertTrue(bot._jobs.empty())

    def test_final_explanation_cannot_call_tools_or_start_another_round(self):
        bot = self._bot()
        bot._handle_result(self._text_result(
            reply='', rounds=1, tool_calls=[ToolCall('check', 'inventory', {})]))
        final = bot._jobs.get_nowait()
        self.assertIsNone(final.tools)
        with patch('tmw_npc.npc.run_tool') as run:
            bot._handle_result(self._text_result(
                reply='', rounds=final.rounds, tools=final.tools,
                tool_calls=[ToolCall('act', 'sit', {})]))
            run.assert_not_called()
        self.assertTrue(bot._jobs.empty())

    def test_explicitly_disabled_followups_stay_disabled(self):
        bot = self._bot()
        bot.cfg['tool_rounds'] = 0
        bot._handle_result(self._text_result(
            reply='', tool_calls=[ToolCall('check', 'inventory', {})]))
        self.assertTrue(bot._jobs.empty())


class MemoryTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, 'mem.json')

    def tearDown(self):
        self.dir.cleanup()

    def test_roundtrip(self):
        m = Memory(self.path)
        m.remember('likes cats', about='Alice')
        m.remember('saw a meteor', about='self')
        m2 = Memory(self.path)
        self.assertEqual(m2.data['players']['alice'],
                         ['likes cats'])
        self.assertEqual(m2.data['notes'], ['saw a meteor'])

    def test_default_about_is_sender(self):
        m = Memory(self.path)
        m.remember('said hi', default_about='Bob')
        self.assertEqual(m.data['players']['bob'], ['said hi'])

    def test_dedupe_and_cap(self):
        m = Memory(self.path, max_facts=3)
        for i in range(5):
            m.remember(f'fact{i}', about='A')
        m.remember('fact4', about='A')
        self.assertEqual(m.data['players']['a'],
                         ['fact2', 'fact3', 'fact4'])

    def test_prompt_block(self):
        m = Memory(self.path)
        m.remember('likes cats', about='Alice')
        block = m.prompt_block('Alice')
        self.assertIn('Alice', block)
        self.assertIn('likes cats', block)
        self.assertEqual(m.prompt_block('Bob'), '')
        m.remember('The exit is at (50, 54).', about='self')
        self.assertIn('Never use these to override live state',
                      m.prompt_block('Bob'))

    def test_missing_file_ok(self):
        m = Memory(os.path.join(self.dir.name, 'nope.json'))
        self.assertEqual(m.data, {'players': {}, 'notes': []})

    def test_dialog_notes_are_scoped_to_the_npc_and_current_speaker(self):
        memory = Memory(self.path)
        memory.remember('Ask about the bridge.', about='Keeper')
        memory.remember('Answer a riddle.', about="Keeper's quiz")
        memory.remember('Take the river path.', about='Keeper’s quest')
        memory.remember('Other topic', about='Keepers')
        memory.remember('Keeper uses the north gate.', about='self')
        memory.remember('Other notes', about='self')
        memory.remember('The Keeper knows the code.', about='Alice')
        memory.remember('Private', about='Alice')
        memory.remember('Keeper is my nickname.', about='Bob')
        notes = memory.npc_block('KEEPER', sender='Alice')
        for word in ('bridge', 'riddle', 'river', 'north gate', 'code'):
            self.assertIn(word, notes)
        for word in ('Other', 'Private', 'nickname'):
            self.assertNotIn(word, notes)
        self.assertEqual(memory.npc_block('Keep'), '')
        self.assertEqual(memory.npc_block(''), '')


if __name__ == '__main__':
    unittest.main()
