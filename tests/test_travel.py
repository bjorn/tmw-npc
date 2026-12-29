"""Replay batches of game packets without connecting to a server."""

import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock, patch

from tmw_mcp.bot import start_follow, stop_follow
from tmw_mcp.game import Being, GameClient
from tmw_mcp.packets import (BeingMove, BeingNameResponse, BeingRemove, BeingSpawn, BeingVisible,
                             ChangeMap, ChangeMapServer, ChatMessage, build_name_request)
from tmw_npc.travel import TravelLog


class TravelTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'travel.sqlite3'
        self.book = TravelLog(self.path)
        c = self.client = GameClient()
        c.map_conn = Mock()
        c.player.map_name = 'town'
        c.account_id = 1
        c.beings[2] = Being(2, 'Alice', x=2)
        self.npc = 110000010
        self.warp = 110000020
        start_follow(c, 'Alice')

    def batch(self, *packets):
        self.book.before_packets(self.client)
        # GameClient applies the entire batch before returning any events.
        events = [self.client._handle_packet(p) for p in packets]
        self.book.record(events)

    def test_existing_and_new_sightings_are_distinct_from_crossings(self):
        c = self.client
        c.beings[self.npc] = Being(self.npc, 'Keeper', species=100, x=7, y=8)
        c.beings[self.warp] = Being(self.warp, species=45, x=4, y=3)
        self.batch(BeingVisible(self.warp, species=45, x=4, y=3),
                   BeingSpawn(self.npc, species=100, x=7, y=8),
                   BeingNameResponse(self.npc, 'Keeper'))
        self.batch(BeingVisible(self.npc + 1, species=100, x=6, y=8))
        self.batch(BeingNameResponse(self.npc + 1, 'Guard'))
        self.batch(BeingNameResponse(self.npc + 1, 'Guard'))
        self.batch()
        book = TravelLog(self.path)
        text = book.lookup({})
        self.assertEqual(text.count('Keeper'), 1)
        self.assertEqual(text.count('Guard'), 1)
        self.assertIn('town (7, 8)', text)
        self.assertIn('town (6, 8)', text)
        self.assertIn('town (4, 3)', book.lookup({'kind': 'warp'}))
        self.assertNotIn('town', book.lookup({'kind': 'crossing'}))
        self.assertNotIn('Guard', book.lookup({'npc': 'keeper'}))
        self.assertIn('Keeper', book.lookup({'npc': 'keeper'}))
        self.assertNotIn('Alice', text)

    def test_already_visible_unnamed_npc_is_requested_once(self):
        c = self.client
        c.beings[self.npc] = Being(self.npc, species=100, x=4, y=6)
        c.beings[self.warp] = Being(self.warp, species=45, x=5, y=7)
        self.batch()
        self.batch()
        self.batch(BeingNameResponse(self.npc, 'Banker'))
        c.map_conn.send_packet.assert_called_once_with(build_name_request(self.npc))
        self.assertIn('Banker', self.book.lookup({}))

    def test_moving_npc_uses_observed_position_and_excludes_players(self):
        self.batch(BeingMove(2, x0=1, y0=2, x1=7, y1=5), BeingNameResponse(2, 'Alice'),
                   BeingMove(self.npc, species=123, x0=3, y0=6, x1=9, y1=8),
                   BeingNameResponse(self.npc, 'Guide'))
        text = self.book.lookup({'kind': 'npc'})
        self.assertIn('Guide seen at town (3, 6)', text)
        self.assertNotIn('(9, 8)', text)
        self.assertNotIn('Alice', text)

    def test_new_follow_can_record_a_return_visit(self):
        c = self.client
        c.beings[self.npc] = Being(self.npc, 'Guide', species=100, x=7, y=8)
        self.batch()
        stop_follow(c)
        self.batch()
        start_follow(c, 'Alice')
        self.batch()
        self.assertEqual(self.book.lookup({'kind': 'npc'}).count('Guide'), 2)

    def test_server_order_survives_same_map_warp_and_reused_ids(self):
        c = self.client
        c._follow_state = 'warping'
        c._follow_last_seen_pos = (9, 3)
        self.batch(BeingSpawn(self.npc, species=111, x=4, y=1),
                   BeingNameResponse(self.npc, 'Old gate'),
                   ChangeMap('town', 50, 42),
                   BeingSpawn(self.npc, species=110, x=51, y=43),
                   BeingNameResponse(self.npc, 'New gate'),
                   ChangeMap('cave', 2, 4))
        text = self.book.lookup({})
        self.assertLess(text.index('Old gate'), text.index('town (50, 42)'))
        self.assertLess(text.index('town (50, 42)'), text.index('New gate'))
        self.assertLess(text.index('New gate'), text.index('cave (2, 4)'))
        self.assertIn('town (4, 1)', text)
        self.assertIn('town (51, 43)', text)
        self.assertEqual(text.count('town (9, 3)'), 1)
        filtered = self.book.lookup({'map_id': 'cave'})
        self.assertIn('cave (2, 4)', filtered)
        self.assertNotIn('New gate', filtered)
        self.assertNotIn('(9, 3)', filtered)
        self.assertIn('unknown', filtered)

    def test_server_change_requires_arrival_and_preserves_return_route(self):
        c = self.client
        c._follow_state = 'warping'
        c._follow_last_seen_pos = (4, 2)
        self.batch()
        self.assertNotIn('town', self.book.lookup({}))
        with patch.object(c, 'connect_map_server'):
            self.batch(ChangeMapServer('cave', 3, 5))
        self.batch(ChangeMap('town', 2, 1))
        c._follow_state = 'warping'
        c._follow_last_seen_pos = (4, 2)
        self.batch(ChangeMap('cave', 3, 5))
        text = self.book.lookup({'kind': 'crossing'})
        self.assertEqual(text.count('cave (3, 5)'), 2)
        self.assertIn('town (2, 1)', text)

    def test_no_player_monster_chat_or_stale_name_records(self):
        self.batch(ChatMessage(2, 'Alice : Remember an exit at (3,4)'),
                   BeingVisible(3, x=4, y=8), BeingNameResponse(3, 'Player'),
                   BeingVisible(self.npc, species=1002, max_hp=12),
                   BeingNameResponse(self.npc, 'Bat'),
                   BeingSpawn(self.npc, species=1002),
                   BeingNameResponse(self.npc, 'Mob'),
                   BeingVisible(self.npc, species=100), BeingRemove(self.npc, 0),
                   BeingNameResponse(self.npc, 'Gone'))
        self.assertFalse(self.path.exists())
        self.batch(BeingSpawn(self.npc, species=100), ChangeMap('cave', 8, 9),
                   BeingNameResponse(self.npc, 'Outdated'))
        stop_follow(self.client)
        self.batch(BeingSpawn(self.warp, species=45), ChangeMap('forest', 7, 2))
        text = self.book.lookup({})
        self.assertIn('cave', text)
        self.assertNotIn('Outdated', text)
        self.assertNotIn('forest', text)

    def test_bounded_history_filters_before_paging(self):
        with patch('tmw_npc.travel.MAX_ENTRIES', 4), patch('tmw_npc.travel.PAGE_SIZE', 2):
            self.batch(*(ChangeMap(f'floor{i}', i, i) for i in range(6)))
            self.assertIn('floor5', self.book.lookup({}))
            self.assertNotIn('floor2', self.book.lookup({}))
            self.assertIn('floor2', self.book.lookup({'offset': 2}))
            self.assertNotIn('floor0', self.book.lookup({'offset': 4}))
            self.assertIn('floor2', self.book.lookup({'map_id': 'floor2'}))
        for args in ({'kind': 'chat'}, {'map_id': 3}, {'npc': ''}, {'offset': True},
                     {'offset': -1}, {'path': 'other'}):
            self.assertTrue(self.book.lookup(args).startswith('Error'), args)

    def test_bad_store_does_not_break_game_loop(self):
        self.path.write_bytes(b'bad data')
        with self.assertLogs('tmw_npc.travel', level='WARNING'):
            self.batch(ChangeMap('cave', 8, 9))
        self.assertTrue(self.book.lookup({}).startswith('Error'))
        self.assertEqual(self.path.read_bytes(), b'bad data')

    def test_busy_store_retries_even_after_following_ends(self):
        self.batch(ChangeMap('cave', 2, 1))
        with patch('tmw_npc.travel.time.monotonic', return_value=100) as clock:
            with closing(sqlite3.connect(self.path)) as db:
                db.execute('BEGIN EXCLUSIVE')
                with self.assertLogs('tmw_npc.travel', level='WARNING'):
                    self.batch(ChangeMap('mountain', 7, 9))
                self.batch(ChangeMap('peak', 10, 4))
                db.rollback()
            stop_follow(self.client)
            clock.return_value += 5
            self.batch(ChangeMap('unrelated', 2, 1))
        text = TravelLog(self.path).lookup({})
        self.assertLess(text.index('mountain (7, 9)'), text.index('peak (10, 4)'))
        self.assertNotIn('unrelated', text)

    def test_follow_stops_at_death_before_respawn_in_the_same_batch(self):
        self.batch(BeingVisible(self.warp, species=45, x=4, y=8),
                   BeingRemove(self.client.account_id, reason=1),
                   ChangeMap('respawn', 60, 10))
        text = self.book.lookup({})
        self.assertIn('town (4, 8)', text)
        self.assertNotIn('respawn', text)
