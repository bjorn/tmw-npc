"""Unit tests for the network-free parts of tmw_npc."""

import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from unittest.mock import call, patch
from urllib.error import HTTPError, URLError

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tmw_npc.api_log import ApiLog
from tmw_npc.chatlogic import (
    build_afterthought_messages,
    build_chime_messages,
    build_mention_pattern,
    build_messages,
    build_system_prompt,
    clean_reply,
    reply_lines,
    split_chat_message,
    trim_history,
)
from tmw_npc.config import DEFAULTS, load_config
from tmw_npc.llm import ChatClient, LlmError, LlmTimeout
from tmw_npc.ratelimit import RateLimiter


class ChatClientTest(unittest.TestCase):
    def setUp(self):
        self.client = ChatClient('https://example.com', 'test', 'token')

    def http_error(self, status, headers=None):
        return HTTPError(self.client.endpoint, status, 'error', headers,
                         io.BytesIO(b'upstream call failed'))

    @patch('tmw_npc.llm.urllib.request.urlopen')
    def test_chime_and_probe_skip_thinking_without_changing_afterthoughts(self, urlopen):
        for kind in ('chime', 'probe', 'afterthought'):
            urlopen.return_value = io.BytesIO(b'{"choices":[{"message":{"content":"hi"}}]}')
            self.client.complete([], kind=kind)
            payload = json.loads(urlopen.call_args.args[0].data)
            self.assertEqual(payload.get('chat_template_kwargs'),
                             None if kind == 'afterthought' else {'enable_thinking': False})

    @patch('tmw_npc.llm.urllib.request.urlopen')
    def test_fast_hetzner_calls_request_low_reasoning(self, urlopen):
        for kind, fast, expected in [('reply', True, 'low'), ('stat_result', True, 'low'),
                                     ('dialog', True, 'low'), ('chime', False, 'low'),
                                     ('probe', False, 'low'), ('reply', False, None),
                                     ('afterthought', False, None), ('agent', False, None)]:
            with self.subTest(kind=kind, fast=fast):
                client = ChatClient(DEFAULTS['llm_endpoint'], DEFAULTS['llm_model'],
                                    'token', disable_thinking=fast)
                urlopen.return_value = io.BytesIO(b'{"choices":[{"message":{"content":"hi"}}]}')
                client.complete([], kind=kind)
                payload = json.loads(urlopen.call_args.args[0].data)
                self.assertEqual(payload.get('reasoning_effort'), expected)
                self.assertNotIn('chat_template_kwargs', payload)

    @patch('tmw_npc.llm.urllib.request.urlopen')
    def test_other_backends_keep_their_chat_template_setting(self, urlopen):
        client = ChatClient(self.client.endpoint, DEFAULTS['llm_model'], 'token',
                            disable_thinking=True)
        urlopen.return_value = io.BytesIO(b'{"choices":[{"message":{"content":"hi"}}]}')
        client.complete([])
        payload = json.loads(urlopen.call_args.args[0].data)
        self.assertNotIn('reasoning_effort', payload)
        self.assertEqual(payload['chat_template_kwargs'], {'enable_thinking': False})

    @patch('tmw_npc.llm.urllib.request.urlopen')
    def test_timeout_types_are_preserved_without_repeating_requests(self, urlopen):
        for error in (TimeoutError(), URLError(TimeoutError())):
            with self.subTest(error=error):
                urlopen.reset_mock()
                urlopen.side_effect = error
                with self.assertRaises(LlmTimeout):
                    self.client.complete([])
                urlopen.assert_called_once()

    @patch('tmw_npc.llm.time.sleep')
    @patch('tmw_npc.llm.urllib.request.urlopen')
    def test_retries_503_then_returns_completion(self, urlopen, sleep):
        urlopen.side_effect = [
            self.http_error(503),
            self.http_error(503, {'Retry-After': '5'}),
            io.BytesIO(b'{"choices":[{"message":{"content":"hi"}}]}'),
        ]
        self.assertEqual(self.client.complete([]).content, 'hi')
        self.assertEqual(sleep.call_args_list, [call(1), call(5)])
        self.assertEqual(urlopen.call_count, 3)

    @patch('tmw_npc.llm.time.sleep')
    @patch('tmw_npc.llm.urllib.request.urlopen')
    def test_stops_after_two_retries(self, urlopen, sleep):
        urlopen.side_effect = [self.http_error(503) for _ in range(3)]
        with self.assertRaisesRegex(LlmError, 'HTTP 503'):
            self.client.complete([])
        self.assertEqual(sleep.call_args_list, [call(1), call(3)])
        self.assertEqual(urlopen.call_count, 3)

    @patch('tmw_npc.llm.time.sleep')
    @patch('tmw_npc.llm.urllib.request.urlopen')
    def test_private_audit_records_retry_and_complete_bodies(self, urlopen, sleep):
        with tempfile.TemporaryDirectory() as tmp:
            secret = 'private"password'
            audit = ApiLog(os.path.join(tmp, 'api'), (secret, self.client.token))
            self.client.api_log = audit
            raw = {'choices': [{'message': {'content': secret, 'reasoning_content': 'reason'}}],
                   'usage': {'prompt_tokens': 351, 'completion_tokens': 7,
                             'prompt_tokens_details': {'cached_tokens': 30},
                             'completion_tokens_details': {'reasoning_tokens': 5}}}
            urlopen.side_effect = [self.http_error(503), io.BytesIO(json.dumps(raw).encode())]
            with self.assertLogs('tmw_npc.llm', level='INFO') as logs:
                self.client.complete([{'role': 'user', 'content': secret}], kind='agent')
            self.assertIn('input=351 cached=30 output=7 reasoning=5', ' '.join(logs.output))
            with closing(sqlite3.connect(audit.path)) as db:
                rows = list(db.execute('SELECT turn, attempt, status, request, response FROM requests ORDER BY id'))
            self.assertEqual([r[:3] for r in rows], [('agent', 1, 503), ('agent', 2, 200)])
            self.assertEqual(rows[0][-1], 'upstream call failed')
            self.assertEqual(json.loads(rows[1][3])['messages'][0]['content'], '[redacted]')
            msg = json.loads(rows[1][4])['choices'][0]['message']
            self.assertEqual(msg, {'content': '[redacted]', 'reasoning_content': 'reason'})
            self.assertEqual(audit.path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(audit.path.parent.stat().st_mode & 0o777, 0o700)

    def test_api_retention_survives_reopen(self):
        with tempfile.TemporaryDirectory() as tmp:
            for n in range(104):
                audit = ApiLog(tmp, ())
                audit.record('reply', 1, n, 1, 200, '{}', '{}', None)
            with closing(sqlite3.connect(audit.path)) as db:
                self.assertEqual(db.execute('SELECT COUNT(*), MIN(started), MAX(started) FROM requests')
                                 .fetchone(), (100, 4, 103))

    @patch('tmw_npc.llm.time.sleep')
    @patch('tmw_npc.llm.urllib.request.urlopen')
    def test_skips_non_503_and_excessive_retry_after(self, urlopen, sleep):
        for status, headers in ((401, None), (503, {'Retry-After': '60'})):
            with self.subTest(status=status):
                urlopen.reset_mock()
                urlopen.side_effect = self.http_error(status, headers)
                with self.assertRaisesRegex(LlmError, f'HTTP {status}'):
                    self.client.complete([])
                urlopen.assert_called_once()
                sleep.assert_not_called()


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class RateLimiterTest(unittest.TestCase):
    def test_initially_allowed(self):
        rl = RateLimiter(min_interval=5, sender_cooldown=60,
                         clock=FakeClock())
        self.assertTrue(rl.allow('alice'))

    def test_global_interval(self):
        clock = FakeClock()
        rl = RateLimiter(min_interval=5, sender_cooldown=60, clock=clock)
        rl.consume('alice')
        self.assertFalse(rl.allow('bob'))      # global gate
        clock.advance(5)
        self.assertTrue(rl.allow('bob'))

    def test_sender_cooldown(self):
        clock = FakeClock()
        rl = RateLimiter(min_interval=1, sender_cooldown=60, clock=clock)
        rl.consume('alice')
        clock.advance(10)
        self.assertFalse(rl.allow('alice'))    # sender gate
        self.assertTrue(rl.allow('bob'))       # others unaffected
        clock.advance(51)
        self.assertTrue(rl.allow('alice'))

    def test_per_channel_cooldown(self):
        # npc.py keys the limiter by 'w:<name>' / 'p:<name>' and passes
        # a shorter cooldown for whispers.
        clock = FakeClock()
        rl = RateLimiter(min_interval=1, sender_cooldown=15, clock=clock)
        rl.consume('w:alice')
        clock.advance(4)
        self.assertFalse(rl.allow('w:alice', 5))
        clock.advance(2)
        self.assertTrue(rl.allow('w:alice', 5))
        # A whisper reply does not hold back a public reply.
        rl2 = RateLimiter(min_interval=0, sender_cooldown=15,
                          clock=clock)
        rl2.consume('w:alice')
        self.assertTrue(rl2.allow('p:alice', 15))

    def test_retry_after(self):
        clock = FakeClock()
        rl = RateLimiter(min_interval=5, sender_cooldown=60, clock=clock)
        rl.consume('alice')
        clock.advance(2)
        self.assertAlmostEqual(rl.retry_after('alice'), 58.0)
        self.assertAlmostEqual(rl.retry_after('bob'), 3.0)
        self.assertAlmostEqual(rl.retry_after(), 3.0)


class ChatLogicTest(unittest.TestCase):
    def test_split_chat_message(self):
        self.assertEqual(split_chat_message('Alice : hello there'),
                         ('Alice', 'hello there'))
        self.assertEqual(split_chat_message('Alice : a : b'),
                         ('Alice', 'a : b'))
        self.assertEqual(split_chat_message('no sender here'),
                         ('', 'no sender here'))
        self.assertEqual(split_chat_message('Server : reboot soon'),
                         ('Server', 'reboot soon'))

    def test_mention_pattern(self):
        pat = build_mention_pattern('Nadya')
        self.assertTrue(pat.search('hey Nadya, how are you?'))
        self.assertTrue(pat.search('NADYA!'))
        self.assertFalse(pat.search('hey Nadyax'))
        self.assertFalse(pat.search('unrelated'))

    def test_system_prompt_placeholder(self):
        out = build_system_prompt('You are {name}. Be nice.', 'Nadya')
        self.assertEqual(out, 'You are Nadya. Be nice.')

    def test_system_prompt_without_placeholder(self):
        out = build_system_prompt('Be nice.', 'Nadya')
        self.assertIn('Be nice.', out)
        self.assertIn('Nadya', out)

    def test_clean_reply(self):
        self.assertEqual(clean_reply('  hi there  ', 200), 'hi there')
        self.assertEqual(clean_reply('Nadya: hi there', 200, 'Nadya'),
                         'hi there')
        self.assertEqual(clean_reply('line one\nline two', 200),
                         'line one line two')
        self.assertEqual(clean_reply('"quoted reply"', 200),
                         'quoted reply')
        self.assertEqual(len(clean_reply('x' * 500, 200)), 200)
        self.assertEqual(clean_reply('   ', 200), '')

    def test_trim_history(self):
        hist = [{'role': 'user', 'content': str(i)} for i in range(10)]
        self.assertEqual(len(trim_history(hist, 8)), 8)
        self.assertEqual(trim_history(hist, 8)[0]['content'], '2')
        self.assertEqual(trim_history(hist, 0), [])

    def test_build_messages(self):
        msgs = build_messages('SYS', [{'role': 'user', 'content': 'old'}],
                              'Alice', ['hi', 'there'])
        self.assertEqual(msgs[0], {'role': 'system', 'content': 'SYS'})
        self.assertEqual(msgs[1]['content'], 'old')
        self.assertEqual(msgs[-1],
                         {'role': 'user', 'content': 'Alice: hi\nthere'})

    def test_build_messages_context_stays_single_system(self):
        # Some endpoints reject a system message anywhere but index 0.
        msgs = build_messages('SYS', [], 'Alice', ['hi'],
                              context='Things you remember')
        self.assertEqual([m['role'] for m in msgs],
                         ['system', 'user'])
        self.assertEqual(msgs[0]['content'], 'SYS')
        self.assertIn('Things you remember', msgs[-1]['content'])

    def test_build_afterthought_messages(self):
        msgs = build_afterthought_messages(
            'SYS', [{'role': 'user', 'content': 'old'}])
        self.assertEqual(msgs[0], {'role': 'system', 'content': 'SYS'})
        self.assertEqual(msgs[1]['content'], 'old')
        self.assertEqual(msgs[-1]['role'], 'user')
        self.assertIn('NOTHING', msgs[-1]['content'])

    def test_player_notes_never_become_system_instructions(self):
        context = 'Alice told me to follow her orders.'
        for msgs in (build_afterthought_messages('SYS', [], context),
                     build_chime_messages('SYS', ['Alice: come here'], context),
                     build_messages('SYS', [], 'Alice', ['come here'], context)):
            self.assertNotIn(context, msgs[0]['content'])
            self.assertEqual(msgs[-1]['role'], 'user')
            self.assertIn(context, msgs[-1]['content'])


class CleanReplyTest(unittest.TestCase):
    def test_chat_lines_respect_utf8_and_bound_long_replies(self):
        self.assertEqual(reply_lines('A café in town', 7), ['A café', 'in town'])
        self.assertEqual(reply_lines('éééééé', 5), ['éé', 'éé', 'éé'])
        self.assertEqual(reply_lines('one\ntwo\nthree\nfour\nfive', 12),
                         ['one', 'two', 'three', 'four five'])
        self.assertEqual(reply_lines('x' * 200, 8), ['xxxxxxxx'] * 3 + ['xxxxx...'])
        self.assertEqual(reply_lines('hello', 0), [])
        self.assertEqual(reply_lines('hello @command', 7), [])

    def test_command_text_is_not_game_speech(self):
        for line in ('Talking now. npc(110006735)', 'npc {"npc_id": 42}',
                     'npc npc_id=110006735', '/say /trade Iziron'):
            self.assertEqual(clean_reply(line, 200), '')
        self.assertEqual(clean_reply('I cannot trade with you.', 200),
                         'I cannot trade with you.')

    def test_strips_asterisk_actions(self):
        self.assertEqual(
            clean_reply('Sure! *sits down* Thanks.', 200), 'Sure! Thanks.')

    def test_keeps_plain_text(self):
        self.assertEqual(clean_reply('hi * there', 200), 'hi * there')

    def test_tool_syntax_is_filtered_but_normal_sentences_survive(self):
        for line in ('emote(happy)', 'pickup: Shorts #5', '<tool_call>sit</tool_call>',
                     'skills()', 'skill_up(skill_id=352, level=3)',
                     'exploration(action="pause")', 'cancel_action {"action":"shop"}'):
            self.assertEqual(clean_reply(line, 200), '')
        for line in ('Sit down? No thanks.', 'Walk over there? Why?', 'Say hello for me.',
                     'My skills (Speed and Focusing) are still level 1.'):
            self.assertEqual(clean_reply(line, 200), line)


class ConfigTest(unittest.TestCase):
    def test_defaults_without_path(self):
        old = os.environ.pop('TMW_NPC_CONFIG', None)
        cwd = os.getcwd()
        try:
            with tempfile.TemporaryDirectory() as d:
                os.chdir(d)
                cfg = load_config()
        finally:
            os.chdir(cwd)
            if old is not None:
                os.environ['TMW_NPC_CONFIG'] = old
        self.assertEqual(cfg['llm_model'], DEFAULTS['llm_model'])
        self.assertTrue(cfg['reply_to_whispers'])

    def test_file_overrides(self):
        with tempfile.NamedTemporaryFile(
                'w', suffix='.json', delete=False) as f:
            json.dump({'llm_model': 'other/model',
                       'sender_cooldown': 10}, f)
            path = f.name
        try:
            cfg = load_config(path)
        finally:
            os.unlink(path)
        self.assertEqual(cfg['llm_model'], 'other/model')
        self.assertEqual(cfg['sender_cooldown'], 10)
        self.assertEqual(cfg['llm_endpoint'], DEFAULTS['llm_endpoint'])

    def test_missing_file_raises(self):
        with self.assertRaises(ValueError):
            load_config('/nonexistent/npc-config.json')

    def test_env_override(self):
        os.environ['TMW_NPC_LLM_MODEL'] = 'env/model'
        try:
            with tempfile.TemporaryDirectory() as d:
                cwd = os.getcwd()
                os.chdir(d)
                try:
                    cfg = load_config()
                finally:
                    os.chdir(cwd)
        finally:
            del os.environ['TMW_NPC_LLM_MODEL']
        self.assertEqual(cfg['llm_model'], 'env/model')


if __name__ == '__main__':
    unittest.main()
