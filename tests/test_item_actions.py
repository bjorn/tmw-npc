"""Replay timed conversations with a fake clock and no game or model connection."""

import struct
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tmw_mcp.game import Being, GameClient
from tmw_mcp.packets import (BeingRemove, ChangeMap, ChatMessage, InventoryItem, InventoryRemove,
                             ItemDropped, ItemUseResult, build_drop_item, parse_packet)
from tmw_npc.config import DEFAULTS
from tmw_npc.llm import Completion, ToolCall
from tmw_npc.npc import LlmResult, NpcBot
from tmw_npc.ratelimit import RateLimiter


def use(index):
    return ToolCall(f'use-{index}', 'use', {'index': index})


def drop(count=2):
    return ToolCall('drop', 'drop', {'item': 'Xmas Cake', 'count': count})


def hunt():
    return ToolCall('hunt', 'hunt', {'monster_name': 'Hungry Fluffy'})


class ItemTurnTest(unittest.TestCase):
    def setUp(self):
        self.now = 10.0
        self.sent = []
        self.chat = []
        self.names = {508: 'Xmas Cake', 567: 'Iron Potion', 568: 'Concentration Potion'}
        for target, func in [('tmw_npc.npc.time.monotonic', lambda: self.now),
                             ('tmw_npc.npc.item_name', self.names.get),
                             ('tmw_npc.tools.item_name', self.names.get)]:
            p = patch(target, side_effect=func)
            p.start()
            self.addCleanup(p.stop)
        cfg = dict(DEFAULTS, char_name='Inferious', memory_file='', agent_enabled=False,
                   api_debug_log=False, afterthought=False, wander=False)
        with patch('tmw_npc.npc.llm_token', return_value='test-token'), \
                patch('tmw_npc.npc.password_for_safety_check', return_value=''):
            self.bot = NpcBot(cfg)
        self.bot.rate = RateLimiter(cfg['min_reply_interval'], clock=lambda: self.now)
        self.client = self.bot.client = GameClient()
        self.client.account_id = 123
        self.client.player.hp = self.client.player.max_hp = 500
        self.client.map_conn = SimpleNamespace(send_packet=self.sent.append)
        self.client.say = self.chat.append
        for slot, item, amount in [(22, 567, 5), (53, 508, 6), (54, 568, 4)]:
            self.client.inventory[slot] = InventoryItem(index=slot, name_id=item, amount=amount)

    def queue(self, text):
        self.bot.handle_event('chat', ChatMessage(block_id=10, message=f'Alice : Inferious, {text}'))

    def choose(self, *calls, **options):
        args = dict(key='p:Alice', channel='public', sender='Alice', user_text='Ready?',
                    reply='Premature claim.', tool_calls=list(calls), tools=self.bot.tools,
                    generation=self.bot._generation)
        self.bot._handle_result(LlmResult(**dict(args, **options)))

    def receive(self, packet):
        self.bot.handle_event(*self.client._handle_packet(packet))

    def tick(self, elapsed=0.2):
        self.now += elapsed
        self.bot._advance_items()

    def test_two_potions_then_drop_then_hunt_need_only_one_decision(self):
        self.choose(ToolCall('iron', 'use', {'name': 'Iron Potion'}), use(54), drop(), hunt())
        self.assertEqual(self.sent, [struct.pack('<HHI', 0xa7, 22, 0)])
        self.assertFalse(self.chat or self.client._hunt_type)
        self.receive(ItemUseResult(22, 567, 123, 4, 1))
        self.tick(0.05)
        self.assertEqual(len(self.sent), 1)
        self.tick()
        self.assertEqual(self.sent[-1], struct.pack('<HHI', 0xa7, 54, 0))
        self.receive(ItemUseResult(54, 568, 123, 3, 1))
        self.tick()
        self.assertEqual(self.sent[-1], build_drop_item(53, 2))
        self.receive(ItemDropped(2, 508, 2, 1, 0))
        self.receive(InventoryRemove(53, 2))
        self.assertFalse(self.client._hunt_type)
        self.tick()
        self.assertEqual(len(self.sent), 3)
        self.assertEqual(self.client._hunt_type, 'Hungry Fluffy')
        self.assertIsNone(self.bot._item_turn)
        self.assertEqual(len(self.chat), 1)
        self.assertIn('Used Iron Potion. Used Concentration Potion. Dropped 2 x Xmas Cake.', self.chat[0])
        self.assertNotIn('Premature', str(self.bot.histories))
        self.assertTrue(self.bot._jobs.empty())

    def test_only_matching_receipts_advance_and_timeout_never_resends(self):
        self.choose(drop(), use(22), hunt())
        self.receive(InventoryRemove(55, 2))
        self.tick()
        self.assertEqual(self.sent, [build_drop_item(53, 2)])
        self.receive(InventoryRemove(53, 2))
        self.tick()
        self.receive(ItemUseResult(22, 567, 999, 4, 1))
        self.receive(ItemUseResult(22, 568, 123, 4, 1))
        self.receive(ItemUseResult(54, 568, 123, 3, 1))
        self.tick()
        self.assertFalse(self.chat)
        self.tick(5)
        self.tick(5)
        self.assertEqual(len(self.sent), 2)
        self.assertFalse(self.client._hunt_type)
        self.assertIn('Dropped 2 x Xmas Cake. I could not confirm', self.chat[0])

    def test_rejection_or_changed_state_stops_unsent_steps(self):
        self.choose(use(22), drop(), hunt())
        self.receive(ItemUseResult(22, 567, 123, 4, 1))
        self.client.inventory[53].name_id = 567
        self.tick()
        self.assertIn('inventory changed', self.chat[-1])
        self.assertEqual(len(self.sent), 1)
        self.assertFalse(self.client._hunt_type)
        self.choose(use(22), use(54), hunt())
        failure = parse_packet(0x00a8, struct.pack('<HHHB', 0x00a8, 22, 4, 0))
        if isinstance(failure, ItemUseResult):  # Older clients omit rejections.
            self.receive(failure)
            self.assertIn('could not use', self.chat[-1])
        self.tick(6)
        self.assertEqual(len(self.sent), 2)
        self.assertFalse(self.client._hunt_type)

    def test_warp_or_new_input_between_steps_cancels_the_rest(self):
        self.choose(use(22), drop(), hunt())
        self.receive(ItemUseResult(22, 567, 123, 4, 1))
        self.receive(ChangeMap('other', 3, 4))
        self.tick()
        self.assertIsNone(self.bot._item_turn)
        self.choose(use(22), drop(), hunt())
        self.receive(ItemUseResult(22, 567, 123, 3, 1))
        self.queue('wait a moment')
        self.tick()
        self.assertFalse(self.client._hunt_type)
        self.assertIsNone(self.bot._item_turn)
        self.assertNotIn(build_drop_item(53, 2), self.sent)

    def test_correction_waits_for_outstanding_receipt_and_cancels_unsent_actions(self):
        self.choose(use(22), drop(), hunt())
        self.queue('wait, the event is over')
        self.tick(3)
        self.bot._dispatch_pending()
        self.assertTrue(self.bot._jobs.empty())
        self.receive(ItemUseResult(22, 567, 123, 4, 1))
        self.tick()
        self.assertIsNone(self.bot._item_turn)
        self.assertEqual(len(self.sent), 1)
        self.tick(2)
        self.bot._dispatch_pending()
        job = self.bot._jobs.get_nowait()
        self.assertIn('[22] Iron Potion x4', job.messages[-1]['content'])
        self.assertIn('the event is over', job.user_text)
        self.assertFalse(self.client._hunt_type)

    def test_spending_one_then_dropping_the_rest_uses_the_confirmed_quantity(self):
        self.choose(use(53), drop('all'))
        self.receive(ItemUseResult(53, 508, 123, 5, 1))
        self.tick()
        self.assertEqual(self.sent[-1], build_drop_item(53, 5))
        self.receive(InventoryRemove(53, 5))
        self.assertIn('Used Xmas Cake. Dropped 5 x Xmas Cake.', self.chat[0])

    def test_invalid_last_step_prevents_the_entire_batch(self):
        self.client.beings[12] = Being(block_id=12, name='Player', species=1)
        for last in (use(88), use(True), drop(20), drop(False),
                     ToolCall('attack', 'attack', {'target_id': 12}),
                     ToolCall('other', 'hunt', {'monster_name': 123}),
                     ToolCall('walk', 'walk', {'x': 'no'}),
                     ToolCall('walk', 'walk', {'name': 'Absent'}),
                     ToolCall('walk', 'walk', {'x': 900, 'y': 900}),
                     ToolCall('bad', 'drop', {}, arguments_ok=False)):
            with self.subTest(last=last):
                self.choose(use(22), last)
                self.assertIsNone(self.bot._item_turn)
        self.choose(use(22), drop(), ToolCall('extra', 'drop', drop().arguments))
        self.choose(use(22), ToolCall('use-22', 'use', {'index': 54}))
        self.choose(use(22), use(54), drop(), tools=[t for t in self.bot.tools
                                                    if t['function']['name'] == 'use'])
        self.choose(use(22), drop(), kind='afterthought')
        self.choose(use(22), drop(), generation=-1)
        self.client.inventory[22].amount = 1
        self.choose(use(22), ToolCall('extra', 'use', {'index': 22}))
        self.bot.cfg['max_tool_calls'] = 1
        self.choose(use(22), drop())
        self.assertFalse(self.sent)

    def test_same_sender_can_get_a_second_decision_after_three_seconds(self):
        self.queue('Ready?')
        self.tick(0.5)
        self.bot._dispatch_pending()
        job = self.bot._jobs.get_nowait()
        with patch.object(self.bot.llm, 'complete', return_value=Completion('Yes.')):
            self.bot._results.put(self.bot._run_job(self.bot.llm, job))
        self.bot._drain_results()
        self.queue('The hunt has started')
        self.tick(2.9)
        self.bot._dispatch_pending()
        self.assertTrue(self.bot._jobs.empty())
        self.tick(0.1)
        self.bot._dispatch_pending()
        self.assertIn('hunt has started', self.bot._jobs.get_nowait().user_text)

    def test_incompatible_actions_return_to_the_model_without_partial_execution(self):
        self.queue('Ready?')
        self.tick(0.6)
        self.bot._dispatch_pending()
        job = self.bot._jobs.get_nowait()
        calls = [drop(), ToolCall('skill', 'skill_up', {'skill_id': 3, 'level': 2})]
        decision = Completion('Already done!', calls, {'role': 'assistant', 'content': 'Already done!'})
        with patch.object(self.bot.llm, 'complete', return_value=decision):
            self.bot._results.put(self.bot._run_job(self.bot.llm, job))
        self.bot._drain_results()
        self.assertFalse(self.sent or self.chat)
        followup = self.bot._jobs.get_nowait()
        results = [m for m in followup.messages if m['role'] == 'tool']
        self.assertEqual([m['tool_call_id'] for m in results], ['drop', 'skill'])
        self.assertTrue(all('no action sent' in m['content'] for m in results))
        with patch.object(self.bot.llm, 'complete', return_value=Completion('', [drop(), hunt()])):
            self.bot._results.put(self.bot._run_job(self.bot.llm, followup))
        self.bot._drain_results()
        self.assertEqual(self.sent, [build_drop_item(53, 2)])
        self.assertFalse(self.chat or self.client._hunt_type)
        self.receive(InventoryRemove(53, 2))
        self.tick()
        self.assertEqual(self.client._hunt_type, 'Hungry Fluffy')
        self.assertEqual(len(self.chat), 1)

    def test_live_inventory_includes_light_supplies_and_suggestions_can_be_declined(self):
        self.names[1] = 'Heavy Boots'
        for slot in range(2, 18):
            self.client.inventory[slot] = InventoryItem(index=slot, name_id=1, item_type=5, amount=1)
        self.queue('drop 2 Xmas Cakes and use Iron Potion')
        self.bot._dispatch_pending()
        self.assertTrue(self.bot._jobs.empty())
        self.now += 0.6
        with patch('tmw_npc.npc.item_weight', side_effect=lambda i: 500 if i == 1 else 1):
            self.bot._dispatch_pending()
        job = self.bot._jobs.get_nowait()
        prompt = job.messages[-1]['content']
        self.assertIn('[53] Xmas Cake x6 usable', prompt)
        self.assertIn('[22] Iron Potion x5 usable', prompt)
        self.assertIn('[54] Concentration Potion x4 usable', prompt)
        self.assertFalse(self.sent)
        with patch.object(self.bot.llm, 'complete', return_value=Completion('I want to save those.')):
            self.bot._results.put(self.bot._run_job(self.bot.llm, job))
        self.bot._drain_results()
        self.assertFalse(self.sent)
        self.assertIn('I want to save those.', self.chat[0])

    def test_correction_while_deciding_preserves_context_and_supersedes_actions(self):
        self.queue('are we ready to drop a cake?')
        self.tick(0.6)
        self.bot._dispatch_pending()
        job = self.bot._jobs.get_nowait()
        self.queue('wait, use potions first')
        self.tick(3)
        self.bot._dispatch_pending()
        self.assertTrue(self.bot._jobs.empty())
        with patch.object(self.bot.llm, 'complete', return_value=Completion('', [drop()])):
            self.bot._results.put(self.bot._run_job(self.bot.llm, job))
        self.bot._drain_results()
        self.bot._dispatch_pending()
        next_job = self.bot._jobs.get_nowait()
        self.assertIn('drop a cake?', next_job.user_text)
        self.assertIn('wait, use potions first', next_job.user_text)
        self.assertFalse(self.sent)

    def test_inventory_and_location_must_still_match_the_observation(self):
        for change in ('slot', 'amount', 'warp', 'death'):
            with self.subTest(change=change):
                self.queue('Ready?')
                self.tick(4)
                self.bot._dispatch_pending()
                job = self.bot._jobs.get_nowait()
                before = self.client.inventory[22]
                if change == 'slot':
                    self.client.inventory[22] = InventoryItem(index=22, name_id=568, amount=5)
                elif change == 'amount':
                    self.client.inventory[22].amount += 1
                elif change == 'warp':
                    self.receive(ChangeMap('other', 3, 4))
                else:
                    self.receive(BeingRemove(block_id=123, reason=1))
                self.sent.clear()
                with patch.object(self.bot.llm, 'complete', return_value=Completion('', [drop(), use(22)])):
                    self.bot._results.put(self.bot._run_job(self.bot.llm, job))
                self.bot._drain_results()
                self.assertIsNone(self.bot._item_turn)
                self.assertFalse(self.sent)
                self.client.inventory[22] = before

    def test_npc_countdown_updates_are_timed_observations_only(self):
        self.receive(ChatMessage(110000032, 'Host : Inferious, you have 3 minutes.'))
        self.tick(60)
        self.receive(ChatMessage(110000033, 'Other : 20 seconds to go!'))
        self.assertIn('Latest NPC announcement (60s ago', self.bot._prompt_context('Alice'))
        self.receive(ChatMessage(110000032, 'Host : You have 2 minutes left.'))
        self.tick(4)
        self.assertIn('Latest NPC announcement (4s ago, game data): Host said: You have 2 minutes left.',
                      self.bot._prompt_context('Alice'))
        self.assertFalse(self.sent or self.bot.pending)
        self.receive(ChangeMap('other', 1, 0))
        self.receive(ChatMessage(110000032, 'Host : Hurry!'))
        self.assertNotIn('Latest NPC announcement', self.bot._prompt_context('Alice'))
        self.assertFalse(self.bot.pending)

    def test_drop_then_attack_rechecks_target_before_sending(self):
        self.client.beings[1234] = Being(block_id=1234, species=1089, max_hp=10)
        self.choose(drop(), ToolCall('target', 'attack', {'target_id': 1234}))
        self.receive(InventoryRemove(53, 2))
        del self.client.beings[1234]
        self.tick()
        self.assertEqual(self.sent, [build_drop_item(53, 2)])
        self.assertIn('not a visible monster', self.chat[0])

    def test_drop_then_walk_waits_for_inventory_removal(self):
        with patch('tmw_mcp.maps.load_collision', return_value=None):
            self.choose(drop(), ToolCall('move', 'walk', {'x': 2, 'y': 3}))
            self.assertEqual(self.sent, [build_drop_item(53, 2)])
            self.receive(InventoryRemove(53, 2))
            self.tick()
        self.assertEqual(self.client._path_goal, (2, 3))
        self.assertIsNotNone(self.bot._walk_turn)
        self.assertIsNone(self.bot._item_turn)
