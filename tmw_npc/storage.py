"""One NPC storage window, with at most one outstanding transfer."""

from dataclasses import dataclass, field

from tmw_mcp.items import item_name

from .shops import matches_item, plan_slots


STORAGE_TOOLS = {'storage', 'deposit', 'withdraw', 'close_storage'}
CLOSED = ('Error: item storage is closed. Use npc on a nearby chest or talk to a '
          'banker and choose item storage, not the GP deposit or withdrawal menu. '
          'If none is visible, look for a route or ask for directions.')


def storage_spec(action):
    props = {}
    required = []
    description = 'Close open item storage when finished. The NPC may resume talking.'
    if action != 'close_storage':
        props['item'] = {'type': 'string', 'description': 'Exact name or item type ID, not slot'}
        description = 'List open item storage, optionally filtered by item.'
    if action in ('deposit', 'withdraw'):
        source = 'inventory' if action == 'deposit' else 'storage'
        props['index'] = {'type': 'integer', 'minimum': 2 if action == 'deposit' else 1,
                          'description': f'Restrict to one {source} slot. Omit for multiple slots.'}
        props['count'] = {'oneOf': [{'type': 'integer', 'minimum': 1, 'maximum': 30000},
                                    {'type': 'string', 'enum': ['all']}]}
        required = ['count']
        direction = 'into open storage' if action == 'deposit' else 'from open storage into inventory'
        description = (f'Move items {direction} only for a player request. Call once with '
                       'item and the total count or "all" across slots. Use index for a '
                       'specific slot. If given, item must match it. Never moves GP.')
    return {'name': action, 'description': description, 'parameters': {
        'type': 'object', 'properties': props, 'required': required, 'additionalProperties': False}}


@dataclass
class Transfer:
    action: str
    item_id: int
    slots: list[tuple[int, int]]
    completed: int = 0
    waiting: bool = False
    added: bool = False

    def send_next(self, client):
        if self.waiting or client.storage_status is None:
            raise ValueError('Storage is busy or closed.')
        index, count = self.slots[self.completed]
        withdraw = self.action == 'withdraw'
        item = (client.storage if withdraw else client.inventory).get(index)
        if not item or item.name_id != self.item_id:
            raise ValueError(f'Source slot {index} changed.')
        # Weapons and armor each need a separate storage slot.
        if not withdraw and getattr(item, 'item_type', None) in (4, 5):
            status = client.storage_status
            if status.capacity - status.used < len(self.slots) - self.completed:
                raise ValueError('Not enough free storage slots.')
        client.transfer_storage(index, count, withdraw=withdraw)
        self.waiting = True
        self.added = False

    def confirm(self, event, packet):
        if not self.waiting:
            return False
        index, count = self.slots[self.completed]
        if self.action == 'deposit':
            # The storage receipt alone cannot distinguish identical copies.
            # The following inventory removal identifies the source slot.
            if event == 'storage_add' and (packet.name_id, packet.amount) == (self.item_id, count):
                self.added = True
            if not self.added or event != 'inventory_remove':
                return False
        elif event != 'storage_remove':
            return False
        if (packet.index, packet.amount) != (index, count):
            return False
        self.completed += 1
        self.waiting = False
        return True

    def report(self):
        verb = 'Deposited' if self.action == 'deposit' else 'Withdrew'
        source = 'inventory' if self.action == 'deposit' else 'storage'
        name = item_name(self.item_id)
        lines = []
        if self.completed:
            count = sum(amount for _, amount in self.slots[:self.completed])
            where = (f'{source} slot {self.slots[0][0]}' if self.completed == 1
                     else f'{self.completed} {source} slots')
            lines.append(f'{verb} {count} x {name} from {where}.')
        if self.waiting:
            index, count = self.slots[self.completed]
            lines.append(f'Unconfirmed {self.action} of {count} x {name} '
                         f'from {source} slot {index}. Do not retry.')
        if self.completed + int(self.waiting) < len(self.slots):
            lines.append('Remaining transfers cancelled.')
        return ' '.join(lines)


@dataclass
class StorageSession:
    results: list[str] = field(default_factory=list)
    pending: Transfer | None = None
    closing: bool = False
    offered: set[str] = field(default_factory=set)

    def observe(self, text):
        # Avoid repeating full inventories in the prompt on repeated inspections.
        if text in self.results:
            self.results.remove(text)
        self.results.append(text)

    def inspect(self, client, selector=''):
        status = client.storage_status
        rows = [f'{i.amount} x {item_name(i.name_id)} (item ID {i.name_id}, slot {idx})'
                for idx, i in client.storage.items()
                if not selector or matches_item(selector, item_name(i.name_id), i.name_id)]
        return f'Storage {status.used}/{status.capacity}: ' + (', '.join(rows) or 'no items found')

    def request(self, client, action, args):
        if self.pending or self.closing:
            raise ValueError('Finish the current storage request first.')
        selector = args.get('item', '')
        if not isinstance(selector, str):
            raise ValueError('Use an item name or type ID string.')
        if action == 'storage' and not args.keys() - {'item'}:
            self.observe(self.inspect(client, selector))
            return
        if (action not in ('deposit', 'withdraw') or args.keys() - {'item', 'index', 'count'}
                or 'count' not in args or not (selector.strip() or 'index' in args)):
            raise ValueError('Specify an item or source slot and a positive quantity or all.')
        source = client.inventory if action == 'deposit' else client.storage
        index = args.get('index')
        if 'index' in args and type(index) is not int:
            raise ValueError('The source slot must be an integer.')
        matches = [(idx, i) for idx, i in source.items()
                   if i.amount > 0 and (index is None or idx == index)
                   and (action == 'withdraw' or not i.equipped)
                   and (not selector or matches_item(selector, item_name(i.name_id), i.name_id))]
        slots = plan_slots(matches, args['count'], 30000)
        transfer = Transfer(action, matches[0][1].name_id, slots)
        transfer.send_next(client)
        self.pending = transfer

    def finish_transfer(self):
        self.results.append(self.pending.report())
        self.pending = None
        return self.results[-1]
