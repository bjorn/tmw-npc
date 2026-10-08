"""Unit tests for tool specs, dispatch, llm parsing, and memory."""

import json
import os
import queue
import sys
import tempfile
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tmw_npc.chatlogic import build_mention_pattern
from tmw_npc.llm import LlmError, ToolCall, parse_completion
from tmw_npc.memory import Memory
from tmw_npc.npc import LlmResult, NpcBot
from tmw_npc.tools import (
    DEFAULT_TOOL_ALLOW,
    EMOTES,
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
        self.player = SimpleNamespace(x=50, y=50, map_name='test')
        self.beings = {}
        self.floor_items = {}
        self.inventory = {}
        self.map_conn = SimpleNamespace(send_packet=lambda *a: None)

    def nearby_beings(self, radius=20):
        return list(self.beings.values())

    def nearby_items(self, radius=20):
        return list(self.floor_items.values())

    def queue_pickup(self, item_id):
        self.calls.append(('pickup', item_id))

    def quit_cleanly(self):
        self.calls.append(('quit',))

    def say(self, message):
        self.calls.append(('say', message))

    def whisper(self, target, message):
        self.calls.append(('whisper', target, message))

    def emote(self, emote_id):
        self.calls.append(('emote', emote_id))

    def walk_path(self, x, y, callback=None):
        self.calls.append(('walk', x, y))

    def sit(self):
        self.calls.append(('sit',))


CFG = {'address_in_public': True, 'walk_clamp_radius': 10,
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
        self.assertEqual(names, DEFAULT_TOOL_ALLOW)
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

    def test_unknown_tool_skipped(self):
        specs = build_tool_specs(['say', 'nonsense'])
        self.assertEqual([s['function']['name'] for s in specs],
                         ['say'])

    def test_follow_not_exposed(self):
        # follow needs tmw-mcp's auto-behavior tick, which this bot's
        # game loop does not run.
        self.assertNotIn('follow', [s['function']['name']
                                    for s in build_tool_specs(None)])


class RunToolTest(unittest.TestCase):
    def setUp(self):
        self.client = StubClient()

    def test_say_public_prefixes_sender(self):
        result = run_tool(self.client, 'say', {'message': 'hi'},
                          channel='public', sender='Alice', cfg=CFG)
        self.assertEqual(result, 'Said: Alice: hi')
        self.assertEqual(self.client.calls, [('say', 'Alice: hi')])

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

    def test_walk_clamped(self):
        run_tool(self.client, 'walk', {'x': 999, 'y': -999},
                 channel='public', sender='A', cfg=CFG)
        self.assertEqual(self.client.calls, [('walk', 60, 40)])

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
        bot.cfg = {
            'max_tool_calls': max_tool_calls,
            'tool_rounds': 1,
            'max_reply_chars': 200,
            'history_length': 8,
            'address_in_public': True,
            'reply_to_mentions': True,
            'afterthought_delay': 20.0,
            'reply_retries': 1,
            'llm_fail_threshold': 3,
            'llm_probe_interval': 300.0,
            'chime_interval': 120.0,
        }
        bot.char_name = 'Npc'
        bot.memory = None
        bot.password = None
        bot.client = StubClient()
        bot.llm_slow = None
        bot.histories = {}
        bot._ambient = deque(maxlen=8)
        bot.mention = build_mention_pattern('Npc')
        bot.ignored = {'npc'}
        bot.pending = {}
        bot._llm_errors = 0
        bot._offline = False
        bot._relogin = False
        bot._next_probe = 0.0
        bot._ambient_total = 0
        bot._ambient_seen = 0
        bot._chime_at = 0.0
        bot._afterthoughts = {}
        bot._jobs = queue.Queue()
        bot._slow_jobs = queue.Queue()
        return bot

    def _text_result(self, reply='emote(speech) say Born in 1981.',
                     **kw):
        base = dict(
            key='w:Alice', channel='whisper', sender='Alice',
            user_text='when was I born?', reply=reply,
            message={'role': 'assistant', 'content': reply},
            messages=[{'role': 'user', 'content': 'Alice: born?'}],
        )
        base.update(kw)
        return LlmResult(**base)

    def test_every_call_gets_a_tool_message(self):
        bot = self._bot()
        assistant_msg = {'role': 'assistant', 'content': '',
                         'tool_calls': [{'id': 'c1'}, {'id': 'c2'},
                                        {'id': 'c3'}]}
        res = LlmResult(
            key='w:Alice', channel='whisper', sender='Alice',
            user_text='hi', reply='', message=assistant_msg,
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
        tail = job.messages[-4:]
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

    def test_pseudo_tool_text_salvaged_after_retry(self):
        bot = self._bot()
        res = self._text_result(retries=1)
        bot._handle_result(res)
        self.assertEqual(bot.client.calls,
                         [('emote', 12),
                          ('whisper', 'Alice', 'Born in 1981.')])
        self.assertTrue(bot._jobs.empty())
        self.assertEqual(bot.histories['w:Alice'][-1],
                         {'role': 'assistant',
                          'content': 'Born in 1981.'})

    def test_all_failed_calls_log_raw_and_retry_via_feedback(self):
        bot = self._bot()
        res = self._text_result(
            reply='',
            tool_calls=[ToolCall(id='c1', name='say', arguments={})])
        with self.assertLogs('tmw_npc', 'WARNING') as cm:
            bot._handle_result(res)
        self.assertTrue(any('raw assistant' in line.lower()
                            for line in cm.output))
        # The error goes back to the model for one more turn.
        job = bot._jobs.get_nowait()
        self.assertEqual(job.rounds, 1)
        self.assertEqual(job.messages[-1],
                         {'role': 'tool', 'tool_call_id': 'c1',
                          'content': 'Error: empty message'})

    def test_prompt_context_lists_nearby(self):
        bot = self._bot()
        bot.client.beings = {
            1: SimpleNamespace(block_id=42, name='Rill', x=51, y=50),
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
        self.assertIn('Rill (#42)', ctx)
        self.assertIn('Bat Wing x2 (#501)', ctx)
        self.assertIn('[3] Bat Wing x1 (worn)', ctx)

    def test_ambient_chat_in_context(self):
        bot = self._bot()
        bot.handle_event('chat', SimpleNamespace(
            block_id=5, message='Rill- : nice weather'))
        bot.handle_event('chat', SimpleNamespace(
            block_id=0, message='Inferious : own echo'))
        ctx = bot._prompt_context('Alice')
        self.assertIn('Rill-: nice weather', ctx)
        self.assertNotIn('own echo', ctx)

    def test_empty_reply_retries_once(self):
        bot = self._bot()
        bot._handle_result(self._text_result(reply=''))
        job = bot._jobs.get_nowait()
        self.assertEqual(job.retries, 1)
        # A second empty turn is dropped for real.
        bot._handle_result(self._text_result(reply='', retries=1))
        self.assertTrue(bot._jobs.empty())

    def test_llm_errors_trip_circuit_breaker(self):
        bot = self._bot()
        for _ in range(3):
            bot._handle_result(self._text_result(reply='',
                                                 error='timeout'))
        self.assertTrue(bot._offline)
        self.assertIsNone(bot.client)
        self.assertEqual(bot._jobs.qsize(), 0)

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
        self.assertEqual(job.messages[-1]['content'],
                         'Rill-: anyone selling apples?')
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
        self.assertEqual(job.messages[-1],
                         {'role': 'tool', 'tool_call_id': 'c1',
                          'content': 'Sitting down'})
        self.assertEqual(bot.client.calls, [('sit',)])

    def test_failed_calls_with_content_do_not_retry(self):
        # A turn that can speak through content is not silent; a
        # follow-up would send a second line.
        bot = self._bot()
        res = self._text_result(
            reply='hi there',
            tool_calls=[ToolCall(id='c1', name='say', arguments={})])
        with self.assertLogs('tmw_npc', 'WARNING'):
            bot._handle_result(res)
        self.assertTrue(bot._jobs.empty())
        self.assertEqual(bot.client.calls,
                         [('whisper', 'Alice', 'hi there')])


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

    def test_missing_file_ok(self):
        m = Memory(os.path.join(self.dir.name, 'nope.json'))
        self.assertEqual(m.data, {'players': {}, 'notes': []})


if __name__ == '__main__':
    unittest.main()
