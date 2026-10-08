#!/usr/bin/env python3
"""LLM-backed NPC bot for The Mana World.

Logs in as a configured character, idles in place with occasional
ambient wandering, and answers whispers plus public chat lines that
mention the character name. Replies come from an OpenAI-compatible
chat completions endpoint (the Hetzner inference API by default).

Usage:
    tmw-npc [--config npc-config.json] [--verbose]
"""

import argparse
import logging
import queue
import random
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field

from tmw_mcp.credentials import load_credentials, password_for_safety_check
from tmw_mcp.game import GameClient

from .chatlogic import (
    BUILTIN_IGNORED_SENDERS,
    build_afterthought_messages,
    build_chime_messages,
    build_mention_pattern,
    build_messages,
    build_system_prompt,
    clean_reply,
    parse_pseudo_actions,
    split_chat_message,
    trim_history,
)
from .config import load_config, llm_token, resolve_system_prompt
from .llm import ChatClient, Completion, LlmError
from .memory import Memory
from .ratelimit import RateLimiter
from tmw_mcp.items import item_name

try:
    from .tools import (
        QUERY_TOOLS,
        TOOL_MEMORY_NOTE,
        TOOL_USAGE_NOTE,
        build_tool_specs,
        run_tool,
    )
    _TOOLS_AVAILABLE = True
except ImportError:
    # tmw-mcp < 0.1.4 has no commands module; fall back to text replies.
    _TOOLS_AVAILABLE = False

log = logging.getLogger('tmw_npc')


@dataclass
class PendingReply:
    """Buffered incoming lines for one conversation, awaiting dispatch."""
    key: str            # 'w:Name' for whispers, 'p:Name' for public chat
    channel: str        # 'whisper' or 'public'
    sender: str
    texts: list[str] = field(default_factory=list)
    first_seen: float = 0.0


@dataclass
class LlmJob:
    """One dispatched conversation turn for the worker thread."""
    key: str
    channel: str
    sender: str
    user_text: str      # combined lines, for the history
    messages: list      # full payload for the completions API
    kind: str = 'reply'  # 'reply' (fast) or 'afterthought' (thinking)
    tools: list | None = None
    rounds: int = 0     # observation-tool follow-ups so far
    retries: int = 0    # re-asks after a garbled text reply


@dataclass
class LlmResult:
    """Worker output, consumed on the game thread."""
    key: str
    channel: str
    sender: str
    user_text: str
    reply: str          # content; empty on failure or pure tool calls
    kind: str = 'reply'
    tool_calls: list = field(default_factory=list)
    message: dict = field(default_factory=dict)  # raw assistant msg
    messages: list = field(default_factory=list)  # job context
    tools: list | None = None
    rounds: int = 0
    retries: int = 0
    error: str = ''


class NpcBot:
    """Ties the GameClient event stream to the LLM worker."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.char_name = cfg['char_name']
        self.system_prompt = build_system_prompt(
            resolve_system_prompt(cfg), self.char_name)
        self.system_prompt += (
            f' Chat lines are limited to {cfg["max_reply_chars"]} '
            'characters; anything longer is cut off mid-sentence.')
        self.memory = None
        if cfg.get('memory_file'):
            self.memory = Memory(cfg['memory_file'],
                                 cfg.get('memory_max_facts', 24))
        self.tools = None
        if cfg.get('use_tools') and not _TOOLS_AVAILABLE:
            log.warning('use_tools needs tmw-mcp with commands.py '
                        '(git master or >= 0.1.4); disabling tools')
        if cfg.get('use_tools') and _TOOLS_AVAILABLE:
            self.tools = build_tool_specs(
                cfg.get('tool_allow'), with_memory=self.memory is not None)
            self.system_prompt += '\n\n' + TOOL_USAGE_NOTE
            if self.memory is not None:
                self.system_prompt += ' ' + TOOL_MEMORY_NOTE
        self.mention = build_mention_pattern(self.char_name)
        self.ignored = {s.lower() for s in cfg.get('ignore_senders') or []}
        self.ignored |= BUILTIN_IGNORED_SENDERS
        self.ignored.add(self.char_name.lower())

        self.rate = RateLimiter(
            min_interval=cfg['min_reply_interval'],
            sender_cooldown=cfg['sender_cooldown'])
        self.llm = ChatClient(
            endpoint=cfg['llm_endpoint'],
            model=cfg['llm_model'],
            token=llm_token(cfg),
            timeout=cfg['llm_timeout'],
            disable_thinking=cfg['llm_disable_thinking'])
        # The afterthought pass thinks slowly on its own thread so a
        # 30-60s pondering never delays the next quick reply.
        self.llm_slow = None
        if cfg['afterthought']:
            self.llm_slow = ChatClient(
                endpoint=cfg['llm_endpoint'],
                model=cfg['llm_model'],
                token=llm_token(cfg),
                timeout=cfg['afterthought_timeout'],
                disable_thinking=False)

        self.password = password_for_safety_check(cfg['credentials_file'])

        # All of the below is owned by the game thread except
        # _jobs/_slow_jobs/_results which are thread-safe queues.
        self.pending: dict[str, PendingReply] = {}
        self.histories: dict[str, list] = {}
        # Recent public chat lines for ambient awareness, whether or
        # not they mention us. Owned by the game thread.
        self._ambient = (deque(maxlen=cfg['ambient_lines'])
                         if cfg['ambient_lines'] else None)
        self._afterthoughts: dict[str, float] = {}  # key -> due time
        # Offline circuit breaker: N consecutive LLM errors logs the
        # character out; a periodic probe job brings it back online.
        self._llm_errors = 0
        self._offline = False
        self._relogin = False
        self._next_probe = 0.0
        # Ambient chime-in bookkeeping.
        self._ambient_total = 0
        self._ambient_seen = 0
        self._chime_at = time.monotonic() + cfg['chime_interval']
        self._jobs: queue.Queue = queue.Queue()
        self._slow_jobs: queue.Queue = queue.Queue()
        self._results: queue.Queue = queue.Queue()
        self._worker_stop = threading.Event()
        self._worker = threading.Thread(
            target=self._llm_worker, name='tmw-npc-llm', daemon=True)
        self._slow_worker = threading.Thread(
            target=self._slow_llm_worker, name='tmw-npc-llm-slow',
            daemon=True)

        self.client: GameClient | None = None
        self.home: tuple[int, int] | None = None
        self.next_wander_at = 0.0

    # ------------------------------------------------------------------
    # Incoming events (game thread)
    # ------------------------------------------------------------------

    def _sender_ignored(self, sender: str) -> bool:
        # '#' senders are chat channels, not players.
        return (not sender or sender.startswith('#') or
                sender.lower() in self.ignored)

    def _queue_text(self, key: str, channel: str, sender: str,
                    text: str) -> None:
        """Buffer a line for later dispatch, merging with pending text."""
        if self._sender_ignored(sender) or not text:
            return
        # New input supersedes any reflection still pending.
        self._afterthoughts.pop(key, None)
        p = self.pending.get(key)
        if p is None:
            p = PendingReply(key=key, channel=channel, sender=sender,
                             first_seen=time.monotonic())
            self.pending[key] = p
        p.texts.append(text)
        log.info('Queued %s from %s: %s', channel, sender, text)

    def handle_event(self, etype: str, data) -> None:
        """Route one GameClient event into pending replies or actions."""
        client = self.client
        if etype == 'whisper' and self.cfg['reply_to_whispers']:
            self._queue_text(f'w:{data.sender}', 'whisper',
                             data.sender, data.message)
        elif etype == 'chat':
            if data.block_id == 0:
                return  # our own echo
            sender, text = split_chat_message(data.message)
            if (self._ambient is not None
                    and not self._sender_ignored(sender)):
                self._ambient.append(f'{sender}: {text[:100]}')
                self._ambient_total += 1
            if self.cfg['reply_to_mentions'] and \
                    self.mention.search(text):
                self._queue_text(f'p:{sender}', 'public', sender, text)
        elif etype == 'being_remove':
            # reason 1 means the being died; stand back up if it was us.
            if (data.reason == 1 and client and
                    data.block_id == client.account_id):
                log.info('We died; respawning')
                client.respawn()

    # ------------------------------------------------------------------
    # LLM dispatch (game thread) and worker (its own thread)
    # ------------------------------------------------------------------

    def _dispatch_pending(self) -> None:
        """Move debounced pending messages into the LLM job queue."""
        now = time.monotonic()
        debounce = self.cfg['debounce_seconds']
        max_wait = self.cfg['max_queue_seconds']
        for key, p in list(self.pending.items()):
            if now - p.first_seen > max_wait:
                log.info('Dropping stale message from %s (queued %.0fs)',
                         p.sender, now - p.first_seen)
                del self.pending[key]
                continue
            if now - p.first_seen < debounce:
                continue
            # Per-channel cooldown: p.key is already 'w:<name>' or
            # 'p:<name>', so whisper and public buckets are separate.
            cooldown = (self.cfg['whisper_cooldown']
                        if p.channel == 'whisper'
                        else self.cfg['sender_cooldown'])
            if not self.rate.allow(key, cooldown):
                continue
            del self.pending[key]
            self.rate.consume(key)
            history = self.histories.get(key, [])
            user_text = '\n'.join(p.texts)
            messages = build_messages(
                self.system_prompt, history, p.sender, p.texts,
                context=self._prompt_context(p.sender))
            log.info('Asking LLM for %s reply to %s', p.channel, p.sender)
            self._jobs.put(LlmJob(key=key, channel=p.channel,
                                  sender=p.sender, user_text=user_text,
                                  messages=messages, tools=self.tools))

    def _run_job(self, llm: ChatClient, job: LlmJob) -> LlmResult:
        """Run one completion off-thread and package the result."""
        comp = Completion(content='')
        err = ''
        try:
            comp = llm.complete(job.messages, tools=job.tools)
        except LlmError as e:
            log.warning('LLM %s error for %s: %s', job.kind, job.sender, e)
            err = str(e)
        except Exception as e:
            log.error('Unexpected LLM error: %s', e, exc_info=True)
            err = str(e)
        return LlmResult(
            key=job.key, channel=job.channel, sender=job.sender,
            user_text=job.user_text, reply=comp.content, kind=job.kind,
            tool_calls=comp.tool_calls, message=comp.message,
            messages=job.messages, tools=job.tools, rounds=job.rounds,
            retries=job.retries, error=err)

    def _llm_worker(self) -> None:
        """Serial worker: one HTTP request at a time off the game thread."""
        while not self._worker_stop.is_set():
            try:
                job = self._jobs.get(timeout=0.5)
            except queue.Empty:
                continue
            self._results.put(self._run_job(self.llm, job))

    def _slow_llm_worker(self) -> None:
        """Afterthought worker: thinking-enabled calls off the fast path."""
        while not self._worker_stop.is_set():
            try:
                job = self._slow_jobs.get(timeout=0.5)
            except queue.Empty:
                continue
            self._results.put(self._run_job(self.llm_slow, job))

    def _dispatch_afterthoughts(self) -> None:
        """Queue due reflection passes on the slow worker."""
        if self.llm_slow is None:
            return
        now = time.monotonic()
        for key, due in list(self._afterthoughts.items()):
            if now < due:
                continue
            del self._afterthoughts[key]
            history = self.histories.get(key)
            if not history:
                continue
            prefix, sender = key.split(':', 1)
            channel = 'whisper' if prefix == 'w' else 'public'
            messages = build_afterthought_messages(
                self.system_prompt, history,
                context=self._prompt_context(sender),
                use_tools=self.tools is not None)
            log.info('Pondering a follow-up for %s', sender)
            self._slow_jobs.put(LlmJob(
                key=key, channel=channel, sender=sender,
                user_text='', messages=messages, kind='afterthought',
                tools=self.tools))

    def _send_reply(self, channel: str, sender: str, reply: str) -> bool:
        """Emit one line into the game. Returns True on success."""
        client = self.client
        try:
            if channel == 'whisper':
                client.whisper(sender, reply)
            elif self.cfg['address_in_public'] and sender:
                client.say(f'{sender}: {reply}')
            else:
                client.say(reply)
        except (ConnectionError, OSError) as e:
            log.error('Failed to send reply: %s', e)
            return False
        if channel == 'public' and self._ambient is not None:
            # Keep our own lines in the room record so the model
            # knows what it said.
            line = f'{sender}: {reply}' if sender else reply
            self._ambient.append(f'{self.char_name} : {line[:100]}')
            self._ambient_total += 1
        return True

    def _prompt_context(self, sender: str) -> str:
        """Extra context folded into the system message: what the
        character can see right now, plus remembered facts."""
        parts = []
        client = self.client
        if client is not None:
            beings = [b for b in client.nearby_beings(15) if b.name]
            items = client.nearby_items(15)
            nearby = []
            if beings:
                nearby.append('People and creatures nearby: ' +
                              ', '.join(f'{b.name} (#{b.block_id})'
                                        for b in beings[:12]))
            if items:
                nearby.append('Items on the ground: ' +
                              ', '.join(f'{item_name(i.name_id)} '
                                        f'x{i.amount} (#{i.block_id})'
                                        for i in items[:12]))
            if client.inventory:
                nearby.append('You carry: ' +
                              ', '.join(
                                  f'[{idx}] {item_name(i.name_id)} '
                                  f'x{i.amount}'
                                  + (' (worn)' if i.equipped else '')
                                  for idx, i in sorted(
                                      client.inventory.items())[:12]))
            if self._ambient:
                nearby.append('Recent chat: ' +
                              ' | '.join(self._ambient))
            if nearby:
                parts.append('\n'.join(nearby))
        if self.memory is not None:
            block = self.memory.prompt_block(sender)
            if block:
                parts.append(block)
        return '\n\n'.join(parts)

    def _dispatch_chime(self) -> None:
        """Occasionally let the model weigh in on ambient chatter."""
        if (self.llm_slow is None or not self._ambient
                or self.cfg['chime_interval'] <= 0):
            return
        if time.monotonic() < self._chime_at:
            return
        # New lines since the last pass, minus ones that mentioned us
        # (those already get a reply turn).
        fresh = [line for line
                 in list(self._ambient)[
                     self._ambient_seen - self._ambient_total:]
                 if not self.mention.search(line)]
        self._chime_at = (time.monotonic()
                          + self.cfg['chime_interval'])
        self._ambient_seen = self._ambient_total
        if not fresh:
            return
        self._slow_jobs.put(LlmJob(
            key='chime', channel='public', sender='', user_text='',
            kind='chime',
            messages=build_chime_messages(
                self.system_prompt, fresh,
                context=self._prompt_context('')),
            tools=self.tools))

    def _drain_results(self) -> None:
        """Send finished replies and update conversation history."""
        while True:
            try:
                res = self._results.get_nowait()
            except queue.Empty:
                break
            try:
                self._handle_result(res)
            except Exception as e:
                log.error('Result handling error: %s', e, exc_info=True)

    def _go_offline(self) -> None:
        """Log out of the game until the LLM endpoint recovers."""
        log.warning('LLM endpoint failing (%d consecutive errors); '
                    'logging off', self._llm_errors)
        self._offline = True
        self._next_probe = (time.monotonic()
                            + self.cfg['llm_probe_interval'])
        self.pending.clear()
        self._afterthoughts.clear()
        self.histories.clear()
        if self._ambient is not None:
            self._ambient.clear()
        client, self.client = self.client, None
        if client is not None:
            try:
                client.quit_cleanly()
            except Exception:
                try:
                    client.disconnect()
                except Exception:
                    pass

    def _retry_job(self, res: LlmResult, why: str) -> None:
        """Requeue a reply job once, keeping its messages and tools."""
        log.warning('%s. Raw message: %r', why, res.message)
        q = (self._slow_jobs
             if res.kind in ('afterthought', 'chime') else self._jobs)
        q.put(LlmJob(key=res.key, channel=res.channel,
                     sender=res.sender, user_text=res.user_text,
                     messages=res.messages, kind=res.kind,
                     tools=res.tools, rounds=res.rounds,
                     retries=res.retries + 1))

    def _handle_result(self, res: LlmResult) -> None:
        """Execute tool calls, speak reply content, update history."""
        if res.kind != 'probe' and (
                self.client is None
                or self.client.map_conn is None):
            return
        if res.kind == 'probe':
            if res.error:
                log.info('LLM probe failed, staying offline')
            else:
                log.info('LLM endpoint answered, relogging in')
                self._offline = False
                self._relogin = True
                self._llm_errors = 0
            return
        client = self.client
        if client is None or client.map_conn is None:
            return
        if res.error:
            self._llm_errors += 1
            if (self._llm_errors >= self.cfg['llm_fail_threshold']
                    and not self._offline):
                self._go_offline()
        else:
            self._llm_errors = 0
        if self._offline:
            return

        spoken: list[str] = []
        feedback: list[dict] = []

        remember = None
        if self.memory is not None:
            remember = lambda fact, about: self.memory.remember(
                fact, about, default_about=res.sender)
        if res.tool_calls:
            results: dict[str, str] = {}
            saw_query = False
            for i, tc in enumerate(res.tool_calls):
                if i >= self.cfg['max_tool_calls']:
                    results[tc.id] = ('Error: skipped, too many tool '
                                      'calls in one turn')
                    continue
                if not tc.arguments_ok:
                    log.warning('Bad arguments in tool call %s', tc.name)
                    results[tc.id] = 'Error: invalid arguments'
                    continue
                result = run_tool(self.client, tc.name, tc.arguments,
                                  channel=res.channel,
                                  sender=res.sender, cfg=self.cfg,
                                  remember=remember)
                log.info('Tool %s(%s): %s', tc.name, tc.arguments,
                         result)
                results[tc.id] = result
                if result.startswith(('Error', 'BLOCKED')):
                    continue
                if tc.name == 'say':
                    spoken.append(str(tc.arguments.get('message', '')))
                elif tc.name in QUERY_TOOLS:
                    saw_query = True
            all_failed = (results and all(
                r.startswith(('Error', 'BLOCKED'))
                for r in results.values()))
            if all_failed:
                log.warning('All tool calls failed; raw assistant '
                            'message: %r', res.message)
            # Query results and silent reply turns go back to the
            # model for one more turn: silent means no speech and no
            # content at all, whether the calls errored or worked (a
            # lone sit call answers nothing). A turn with content is
            # not silent: the text path below will speak it.
            # The API wants a tool message for every call in the
            # assistant message, so all results are included.
            silent = not spoken and not res.reply.strip()
            if ((saw_query or (silent and res.kind == 'reply'))
                    and res.message
                    and res.rounds < self.cfg['tool_rounds']):
                feedback = [{'role': 'tool', 'tool_call_id': tid,
                             'content': r} for tid, r in results.items()]
                self._jobs.put(LlmJob(
                    key=res.key, channel=res.channel, sender=res.sender,
                    user_text=res.user_text,
                    messages=res.messages + [res.message] + feedback,
                    kind=res.kind, tools=res.tools,
                    rounds=res.rounds + 1))

        if not spoken:
            # Models occasionally write intended actions as text
            # ('emote: happy', 'pickup: Bat Wing #3') instead of real
            # tool calls. Re-ask once; if it fails again, speak the
            # prose and execute the verbs it wrote.
            parts = parse_pseudo_actions(res.reply)
            if (parts is not None
                    and res.retries < self.cfg['reply_retries']):
                self._retry_job(res, f'Pseudo tool calls in {res.kind} '
                                'reply, retrying')
                return
            if parts is None:
                reply = clean_reply(res.reply,
                                    self.cfg['max_reply_chars'],
                                    char_name=self.char_name)
                if reply and res.kind in ('afterthought', 'chime'):
                    if reply.lstrip('*.\'" ').upper().startswith(
                            'NOTHING'):
                        log.info('%s for %s: nothing to add',
                                 res.kind, res.key)
                        reply = ''
                if reply:
                    if self.password and self.password in reply:
                        log.warning('Blocked reply leaking credentials')
                    elif self._send_reply(res.channel, res.sender,
                                          reply):
                        spoken.append(reply)
            else:
                for seg, val in parts:
                    if seg == 'text':
                        line = clean_reply(
                            val, self.cfg['max_reply_chars'],
                            char_name=self.char_name)
                        if line and not (
                                self.password
                                and self.password in line):
                            if self._send_reply(res.channel,
                                                res.sender, line):
                                spoken.append(line)
                    elif _TOOLS_AVAILABLE:
                        result = run_tool(
                            self.client, seg, val,
                            channel=res.channel, sender=res.sender,
                            cfg=self.cfg, remember=remember)
                        log.info('Salvaged %s(%s): %s',
                                 seg, val, result)
                        if seg == 'say' and not result.startswith(
                                ('Error', 'BLOCKED')):
                            spoken.append(str(val.get('message',
                                                      '')))

        if not spoken and not res.tool_calls:
            if (not res.reply.strip() and not res.error
                    and res.retries < self.cfg['reply_retries']):
                self._retry_job(res, f'Empty {res.kind} reply, retrying')
            return
        summary = ' '.join(spoken)
        if not summary:
            summary = ' '.join(f'[{tc.name}]' for tc in res.tool_calls)
        log.info('Replied to %s via %s%s: %s', res.sender,
                 res.channel,
                 ' (afterthought)' if res.kind == 'afterthought'
                 else '', summary)
        history = self.histories.setdefault(res.key, [])
        if res.kind == 'reply' and res.rounds == 0 and res.retries == 0:
            history.append({'role': 'user', 'content':
                            f'{res.sender}: {res.user_text}'})
        # Only actual speech enters the history: '[say]'-style action
        # markers get imitated by the model on later turns.
        if spoken:
            history.append({'role': 'assistant',
                            'content': ' '.join(spoken)})
        self.histories[res.key] = trim_history(
            history, self.cfg['history_length'])
        if res.kind == 'reply' and self.llm_slow is not None:
            self._afterthoughts[res.key] = (
                time.monotonic() + self.cfg['afterthought_delay'])

    # ------------------------------------------------------------------
    # Ambient wandering (game thread)
    # ------------------------------------------------------------------

    def _schedule_wander(self) -> None:
        self.next_wander_at = time.monotonic() + random.uniform(
            self.cfg['wander_min_interval'],
            self.cfg['wander_max_interval'])

    def _maybe_wander(self) -> None:
        """Take a short random walk near the login position."""
        if not self.cfg['wander'] or self.home is None:
            return
        client = self.client
        if time.monotonic() < self.next_wander_at:
            return
        self._schedule_wander()
        if client._path_goal is not None or client._walk_dest is not None:
            return  # already moving

        from tmw_mcp.maps import load_collision
        hx, hy = self.home
        radius = self.cfg['wander_radius']
        cmap = load_collision(client.player.map_name)
        for _ in range(8):
            tx = hx + random.randint(-radius, radius)
            ty = hy + random.randint(-radius, radius)
            if tx == client.player.x and ty == client.player.y:
                continue
            if cmap is not None and (cmap.is_warp(tx, ty) or
                                     not cmap.is_walkable(tx, ty)):
                continue
            log.info('Wandering from (%d,%d) to (%d,%d)',
                     client.player.x, client.player.y, tx, ty)
            client.walk_path(tx, ty)
            return

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def _connect(self, creds: dict) -> bool:
        """(Re)connect and run the full login. Returns True on success."""
        self.client = GameClient(creds['server'], creds['port'])
        ok = self.client.full_login(
            creds['username'], creds['password'],
            self.char_name, world=creds.get('world', ''))
        if ok:
            self.home = (self.client.player.x, self.client.player.y)
            # Fresh session: drop buffered input and conversation state.
            self.pending.clear()
            self.histories.clear()
            self._afterthoughts.clear()
            self._schedule_wander()
            log.info('Logged in as %s on %s (%d,%d)',
                     self.client.player.char_name,
                     self.client.player.map_name,
                     self.client.player.x, self.client.player.y)
        return ok

    def run(self, creds: dict) -> None:
        """Run forever, reconnecting with backoff after drops."""
        self._worker.start()
        if self.llm_slow is not None:
            self._slow_worker.start()
        delay = self.cfg['reconnect_delay']
        while True:
            try:
                connected = self._connect(creds)
            except Exception as e:
                log.warning('Connect failed: %s', e)
                connected = False
            if not connected:
                log.warning('Retrying login in %.0fs', delay)
                try:
                    self.client.disconnect()
                except Exception:
                    pass
                time.sleep(delay)
                delay = min(delay * 2, self.cfg['reconnect_max_delay'])
                continue
            delay = self.cfg['reconnect_delay']
            try:
                self._game_loop()
            except (ConnectionError, OSError) as e:
                log.warning('Connection lost: %s', e)
            finally:
                try:
                    self.client.disconnect()
                except Exception:
                    pass
            log.info('Reconnecting in %.0fs', delay)
            time.sleep(delay)
            delay = min(delay * 2, self.cfg['reconnect_max_delay'])

    def _game_loop(self) -> None:
        client = self.client
        while True:
            if self._relogin:
                return
            if self._offline:
                # Probe the endpoint on an interval; a good answer
                # sets _relogin and we hand back to run()'s
                # reconnect path.
                if time.monotonic() >= self._next_probe:
                    self._next_probe = (time.monotonic()
                                        + self.cfg['llm_probe_interval'])
                    self._jobs.put(LlmJob(
                        key='probe', channel='', sender='',
                        user_text='', kind='probe',
                        messages=[{'role': 'user', 'content': 'ping'}],
                        tools=None))
                self._drain_results()
                time.sleep(0.2)
                continue
            for event in client.process_packets(timeout=0.2):
                try:
                    self.handle_event(event[0], event[1])
                except Exception as e:
                    log.error('Event handler error: %s', e, exc_info=True)

            self._dispatch_pending()
            self._dispatch_afterthoughts()
            self._dispatch_chime()
            self._drain_results()
            self._maybe_wander()
            client._advance_path()
            client.send_ping()


def main() -> int:
    parser = argparse.ArgumentParser(
        description='LLM-backed NPC bot for The Mana World')
    parser.add_argument('--config', default=None,
                        help='Path to npc-config.json '
                             '(or set TMW_NPC_CONFIG)')
    parser.add_argument('--verbose', '-v', action='store_true')
    args = parser.parse_args()

    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s %(levelname)s %(name)s: %(message)s',
        datefmt='%H:%M:%S')

    try:
        cfg = load_config(args.config)
    except ValueError as e:
        log.error('%s', e)
        return 1

    creds = load_credentials(cfg['credentials_file'])
    if not cfg.get('char_name'):
        cfg['char_name'] = creds.get('char_name', '')
    if not cfg['char_name']:
        log.error('No character name: set char_name in the config, '
                  'TMW_NPC_CHAR_NAME, or char_name in %s',
                  cfg['credentials_file'])
        return 1
    if not creds.get('username') or not creds.get('password'):
        log.error('No credentials: set TMW_USERNAME/TMW_PASSWORD or '
                  'provide %s', cfg['credentials_file'])
        return 1

    try:
        bot = NpcBot(cfg)
    except ValueError as e:
        log.error('%s', e)
        return 1

    try:
        bot.run(creds)
    except KeyboardInterrupt:
        log.info('Interrupted')
    finally:
        bot._worker_stop.set()
        if bot.client is not None:
            bot.client.quit_cleanly()
    return 0


if __name__ == '__main__':
    sys.exit(main())
