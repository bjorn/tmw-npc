"""Unit tests for tool specs, dispatch, llm parsing, and memory."""

import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tmw_npc.llm import LlmError, parse_completion
from tmw_npc.memory import Memory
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


CFG = {'address_in_public': True, 'walk_clamp_radius': 10}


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
